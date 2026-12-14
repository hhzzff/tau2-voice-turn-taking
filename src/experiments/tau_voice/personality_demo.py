"""Replay a known booking mistake and collect four live user reactions."""

import argparse
import json
import wave
from itertools import product
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.config import DEFAULT_DUPLEX_ELEVENLABS_VOICE, DEFAULT_DUPLEX_USER_MODEL
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.data_model.voice import TranscriptionConfig
from tau2.user.acoustic_clarification import pcm_wav
from tau2.user.duplex_events import DuplexScenario, UserPersonality
from tau2.utils.llm_utils import duplex_text_route
from tau2.voice.transcription.transcribe import transcribe_scribe
from tau2.voice.utils.audio_preprocessing import convert_to_pcm16

MISTAKE = "The assistant booked Friday instead of Saturday. The time and party size are correct."
FORMAT = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE)


def collect(args, assistant, personality):
    """Inject the same notification between ticks and capture the user's output."""
    directory = (
        args.output / f"{personality.assertiveness}-{personality.emotional_volatility}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    plan = DuplexScenario(
        personality=personality,
        language="English",
        topic="Restaurant reservation",
        user_context=(
            "I asked for a table for two on Saturday at 7 p.m. "
            "I want the assistant to fix the booking and confirm the day."
        ),
        user_model=args.user_model,
        transcription_model="scribe_v1",
    )
    (directory / "scenario.json").write_text(plan.model_dump_json(indent=2))
    config = AudioNativeConfig()
    gateway = args.voice_route == "modelhub"
    user = build_dynamic_user(
        plan,
        directory,
        config,
        args.voice,
        "unused-background",
        "eleven_v3",
        gateway=gateway,
        tts_provider="elevenlabs",
    )
    state = user.get_init_state()
    frames = []
    tick = config.user_chunk_size * 2
    signal_tick = round(args.notify_at / config.tick_duration_seconds)
    for index in range(len(assistant) // tick + 200):
        if index == signal_tick:
            user.notify_anomaly(MISTAKE)
        block = assistant[index * tick : (index + 1) * tick]
        incoming = AssistantMessage(
            role="assistant",
            content="",
            is_audio=True,
            audio_format=FORMAT,
            audio_content=audio_bytes_to_string(block.ljust(tick, b"\0")),
            utterance_ids=["booking"] if block else [],
        )
        chunk, state = user.get_next_chunk(state, incoming)
        if chunk.source == "primary":
            if not frames:
                start = index * config.tick_duration_seconds
            frames.append(chunk.get_audio_bytes())
            if not state.output_streaming_queue:
                break
    else:
        raise RuntimeError("No complete correction")
    user.save_report()
    delivery = convert_to_pcm16(
        AudioData(data=b"".join(frames), format=chunk.audio_format)
    )
    (directory / "user.wav").write_bytes(
        pcm_wav(np.frombuffer(delivery.data, dtype="<i2"), delivery.format.sample_rate)
    )
    result = transcribe_scribe(
        delivery, TranscriptionConfig(model="scribe_v1", language="en", gateway=gateway)
    )
    if result.error or not result.transcript:
        raise RuntimeError(result.error or "Empty user transcript")
    row = dict(
        personality=personality.model_dump(),
        mistake=MISTAKE,
        notify_at=signal_tick * config.tick_duration_seconds,
        first_output_tick_seconds=start,
        user_model=plan.user_model,
        text_route="official",
        voice_route=args.voice_route,
        script=user.synthesis_records[0]["script_text"],
        scribe_v1=result.transcript,
        user_audio="user.wav",
        original=user.synthesis_records[0]["audio_file"],
    )
    (directory / "reaction.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2)
    )
    print(directory.name, row["script"], result.transcript, flush=True)


def main():
    """Read a mono PCM booking fixture and render all four personalities."""
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notify-at", type=float, default=5.2)
    parser.add_argument(
        "--voice-route", choices=["official", "modelhub"], default="official"
    )
    parser.add_argument("--user-model", default=DEFAULT_DUPLEX_USER_MODEL)
    parser.add_argument("--voice", default=DEFAULT_DUPLEX_ELEVENLABS_VOICE)
    args = parser.parse_args()
    with wave.open(str(args.assistant), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, PCM_SAMPLE_RATE):
            raise ValueError(f"Expected mono PCM16 at {PCM_SAMPLE_RATE} Hz")
        assistant = wav.readframes(wav.getnframes())
    if not 0 < args.notify_at < len(assistant) / (2 * PCM_SAMPLE_RATE):
        raise ValueError("Choose a notification time inside the assistant recording")
    with duplex_text_route("official"):
        for strength, volatility in product(("high", "low"), repeat=2):
            collect(
                args,
                assistant,
                UserPersonality(
                    assertiveness=strength, emotional_volatility=volatility
                ),
            )


if __name__ == "__main__":
    main()
