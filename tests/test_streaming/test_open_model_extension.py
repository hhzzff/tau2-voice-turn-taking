"""Exercise the same package entry point used by independently installed models."""

import asyncio
import base64

import pytest

from experiments.tau_voice.duplex_bench import build_parser
from tau2.agent.discrete_time_audio_native_agent import (
    create_discrete_time_audio_native_agent,
)
from tau2.data_model.message import UserMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter


class LoopbackAdapter(DiscreteTimeAdapter):
    """A CPU adapter that returns the audio it received in this session."""

    is_connected = False

    def connect(self, system_prompt, tools, vad_config, modality="audio"):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def run_tick(self, user_audio, tick_number=None):
        return asyncio.run(self._async_run_tick(user_audio, tick_number))

    async def _execute_tick(self, user_audio, tick_number, result, tick_start):
        result.agent_audio_chunks.append((user_audio, None))

    async def _flush_pending_tool_results(self):
        pass


@pytest.fixture
def installed_loopback(tmp_path, monkeypatch):
    metadata = tmp_path / "loopback-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: loopback\nVersion: 1\n")
    (metadata / "entry_points.txt").write_text(
        f"[tau2.open_models]\nloopback = {__name__}:LoopbackAdapter\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


def test_installed_model_runs_and_closes_through_the_agent(installed_loopback):
    args = build_parser().parse_args(
        [
            "run",
            "--events",
            "proactive.completion",
            "--provider",
            "open_model",
            "--model",
            "loopback",
            "--tick-duration",
            "0.1",
        ]
    )
    config = AudioNativeConfig(
        provider=args.provider,
        model=args.model,
        tick_duration_seconds=args.tick_duration,
    )
    agent = create_discrete_time_audio_native_agent(
        [], "Echo", audio_native_config=config
    )
    state = agent.get_init_state()
    try:
        audio = bytes([0x80, 0x7F]) * 400
        user = UserMessage.voice(
            audio_content=base64.b64encode(audio).decode(),
            audio_format=agent.audio_format,
        )
        reply, _ = agent.get_next_chunk(state, user)
        assert reply.get_audio_bytes() == audio
    finally:
        agent.stop()
    assert not agent.adapter.is_connected


@pytest.mark.parametrize("options", [{}, {"model": " "}])
def test_open_model_requires_an_explicit_adapter_name(options):
    with pytest.raises(ValueError, match="installed open-model adapter"):
        AudioNativeConfig(provider="open_model", **options)


def test_benchmark_local_adapter_with_modelhub_user_services(
    tmp_path, monkeypatch, installed_loopback
):
    import json
    import wave

    import httpx
    import numpy as np

    monkeypatch.setenv("TERUMI_BT_AK", "fixture-gateway")
    scenario = tmp_path / "plan.json"
    scenario.write_text(
        json.dumps(
            {
                "selected_events": ["rejection.noise"],
                "topic": "Lunch",
                "user_context": "Order lunch.",
            }
        )
    )
    paths = []

    def send(client, request, **kwargs):
        assert request.url.host == "aidp.bytedance.net"
        paths.append(request.url.path)
        if request.url.path.endswith("chat/completions"):
            assert request.headers["api-key"] == "fixture-gateway"
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "d",
                    "model": "test-user",
                    "object": "chat.completion",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "speak",
                                        "text": "Hello.",
                                        "reason": "Greet.",
                                    }
                                ),
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )
        assert (
            "/text-to-speech/" in request.url.path
            and request.url.params["ak"] == "fixture-gateway"
        )
        tone = (
            (8000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
            .astype("<i2")
            .tobytes()
        )
        return httpx.Response(
            200, request=request, content=tone, headers={"content-type": "audio/pcm"}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    out = tmp_path / "run"
    args = build_parser().parse_args(
        [
            "run",
            "--scenario",
            str(scenario),
            "--provider",
            "open_model",
            "--model",
            "loopback",
            "--route",
            "modelhub",
            "--user-model",
            "test-user",
            "--no-semantic-judge",
            "--tick-duration",
            "0.1",
            "--max-seconds",
            "1",
            "--output",
            str(out),
        ]
    )
    assert args.func(args) == 1  # A one-second probe leaves the event unobserved.
    config = json.loads((out / "run_config.json").read_text())
    assert config["audio_native_config"]["model"] == "loopback"
    assert config["audio_native_config"]["byted_gateway"] is False
    assert (config["route"], config["tts_provider"], config["asr_model"]) == (
        "modelhub",
        "elevenlabs",
        "scribe_v1",
    )
    assert any(path.endswith("chat/completions") for path in paths)
    assert any("/text-to-speech/" in path for path in paths)
    ticks = json.loads((out / "ticks.json").read_text())
    assert [tick["tick_id"] for tick in ticks[1:]] == list(range(1, 11))
    with wave.open(str(out / "audio" / "both.wav"), "rb") as wav:
        assert wav.getnchannels() == 2
        stereo = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(
            -1, 2
        )
    assert (np.max(np.abs(stereo.astype(np.int32)), axis=0) > 500).all()
