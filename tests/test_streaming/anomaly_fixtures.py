"""Shared streaming test providers and PCM chunks for anomaly detection."""

import json

import numpy as np

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.data_model.voice import TranscriptionResult
from tau2.user.duplex_events import DuplexScenario
from tau2.voice.audio_native.tick_result import TickResult
from tau2.voice.utils.audio_activity import is_audible_chunk


def simulator(
    output,
    *,
    events=("interruption.follow_up",),
    enabled=True,
    interval=0.2,
    tick_seconds=0.2,
):
    """Build a streaming user with controlled timing and event selection."""
    return build_dynamic_user(
        DuplexScenario(
            selected_events=list(events),
            include_proactive_opportunities=False,
            language="English",
            user_context="I asked for Saturday.",
            anomaly_detection=enabled,
            decision_interval_seconds=interval,
        ),
        output,
        AudioNativeConfig(tick_duration_seconds=tick_seconds),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )


def agent(text=None, *, uid=None, tick_seconds=0.2, value=None, truncated=False):
    """Create one delivered PCM frame with optional independent transcript."""
    if value is None:
        value = 1000 if text is not None else 0
    return AssistantMessage(
        role="assistant",
        content=text or "",
        utterance_ids=[uid] if uid else None,
        contains_speech=value != 0,
        raw_data={"was_truncated": truncated},
        is_audio=True,
        audio_content=audio_bytes_to_string(
            np.full(round(PCM_SAMPLE_RATE * tick_seconds), value, dtype="<i2").tobytes()
        ),
        audio_format=AudioFormat(
            encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE
        ),
    )


def agent_from_tick(result: TickResult) -> AssistantMessage:
    """Deliver the audio, wording and item boundaries from a PCM fixture tick."""
    frame = agent(
        result.proportional_transcript,
        tick_seconds=result.audio_sent_duration_ms / 1000,
        value=0,
    )
    playback = result.model_copy(
        update={
            "bytes_per_tick": result.audio_sent_bytes,
            "bytes_per_second": frame.audio_format.bytes_per_second,
            "silence_byte": b"\x00",
        }
    )
    frame.audio_content = audio_bytes_to_string(playback.get_played_agent_audio())
    frame.contains_speech = is_audible_chunk(frame)
    frame.utterance_ids = result.item_ids or None
    frame.raw_data = playback.model_dump()
    return frame


def providers(monkeypatch, transcripts, propose):
    """Capture requests and supply controlled recognition and model responses."""
    responses = iter(transcripts)
    prompts = []

    def generate(*, messages, **kwargs):
        prompts.append(messages[0].content)
        payload = json.loads(prompts[-1].splitlines()[-1])
        return AssistantMessage(
            role="assistant",
            content=json.dumps(propose(payload)),
            generation_time_seconds=0.75,
        )

    def transcribe(*_):
        """Use None for timeouts and empty text for a successful silent result."""
        text = next(responses)
        if text is None:
            return TranscriptionResult(error="timeout", transcript="")
        return TranscriptionResult(transcript=text)

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    monkeypatch.setattr("tau2.user.duplex_perception.transcribe_audio", transcribe)
    return prompts
