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


def test_installed_model_runs_and_closes_through_the_agent(tmp_path, monkeypatch):
    metadata = tmp_path / "loopback-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: loopback\nVersion: 1\n")
    (metadata / "entry_points.txt").write_text(
        f"[tau2.open_models]\nloopback = {__name__}:LoopbackAdapter\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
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
