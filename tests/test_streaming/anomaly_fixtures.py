"""Shared streaming test providers and PCM chunks for anomaly detection."""

import json
from types import SimpleNamespace

import numpy as np

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.user.duplex_events import DuplexScenario


def simulator(
    output,
    *,
    events=("interruption.follow_up",),
    enabled=True,
    interval=0.2,
    tick_seconds=0.2,
    backend="user_model",
):
    """Build a streaming user with controlled timing and event selection."""
    return build_dynamic_user(
        DuplexScenario(
            selected_events=list(events),
            include_proactive_opportunities=False,
            language="English",
            user_context="I asked for Saturday.",
            decision_backend=backend,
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

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    monkeypatch.setattr(
        "tau2.user.duplex_perception.transcribe_audio",
        lambda *_: SimpleNamespace(error=None, transcript=next(responses)),
    )
    return prompts


def stub_synthesis(monkeypatch):
    """Supply one second of audible PCM for streaming overlap tests."""
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.synthesize_voice",
        lambda text, provider, config: AudioData(
            data=np.full(PCM_SAMPLE_RATE, 1100, dtype="<i2").tobytes(),
            format=config.output_audio_format,
        ),
    )
