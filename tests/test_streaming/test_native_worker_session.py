"""Exercise the installed-agent audio seam with a real, delayed CPU worker."""

import base64
import json
import subprocess
import sys

import pytest

from tau2.agent.discrete_time_audio_native_agent import DiscreteTimeAudioNativeAgent
from tau2.data_model.audio import AudioEncoding, AudioFormat
from tau2.data_model.message import UserMessage
from tau2.voice.audio_native.native import NativeRealtimeAdapter, worker_command


def test_agent_keeps_ticking_while_native_frames_are_in_flight(tmp_path):
    source = tmp_path / "echo.py"
    source.write_text("""
import base64
import time
class Worker:
    def connect(self, config, system_prompt):
        return {"model": "cpu-echo", "sample_rate": 16000}
    def step(self, pcm):
        assert len(pcm) == 2560
        time.sleep(0.18)
        return {"sample_rate": 16000, "audio_pcm16_b64": base64.b64encode(pcm).decode()}
    def disconnect(self):
        pass
""")
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000)
    adapter = NativeRealtimeAdapter(
        tick_duration_ms=100,
        audio_format=fmt,
        native_width_ms=80,
        command=worker_command(sys.executable, source, "Worker"),
        config={},
    )
    agent = DiscreteTimeAudioNativeAgent(
        [],
        "Echo",
        adapter=adapter,
        provider="open_model",
        audio_format=fmt,
        tick_duration_ms=100,
    )
    pcm = b"\x13\x37" * 1600
    user = UserMessage.voice(
        audio_content=base64.b64encode(pcm).decode(), audio_format=fmt
    )
    try:
        state = agent.get_init_state()
        first, _ = agent.get_next_chunk(state, user)
        assert first.get_audio_bytes() == bytes(3200)
        assert first.raw_data["tick_sim_duration_ms"] == 100
        assert first.raw_data["computation_duration_seconds"] < 0.18
        for _ in range(6):
            reply, _ = agent.get_next_chunk(state, user)
            if reply.contains_speech:
                break
        assert reply.get_audio_bytes() == pcm[:2560] + bytes(640)
        assert any(
            event["type"] == "native_generation"
            for event in reply.raw_data["serializable_events"]
        )
    finally:
        adapter.disconnect()
    state = agent.get_init_state()
    try:
        first, _ = agent.get_next_chunk(state, user)
        assert first.get_audio_bytes() == bytes(3200)
    finally:
        adapter.disconnect()


def test_agent_decodes_telephony_input_to_complete_pcm_ticks(tmp_path):
    """A user leg in mu-law should still play the worker's full-band PCM."""
    source = tmp_path / "codec.py"
    source.write_text("""
import base64
class Worker:
    def connect(self, config, system_prompt):
        return {"sample_rate": 24000}
    def step(self, pcm):
        assert pcm == b'\\x7c\\x7d' * 1600
        return {"sample_rate": 24000, "audio_pcm16_b64": base64.b64encode(b'\\x12\\x34' * 2400).decode()}
    def disconnect(self):
        pass
""")
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000)
    adapter = NativeRealtimeAdapter(
        tick_duration_ms=100,
        audio_format=fmt,
        native_width_ms=100,
        command=worker_command(sys.executable, source, "Worker"),
        config={},
    )
    agent = DiscreteTimeAudioNativeAgent(
        [],
        "",
        provider="open_model",
        adapter=adapter,
        audio_format=fmt,
        tick_duration_ms=100,
    )
    user = UserMessage.voice(
        audio_content=base64.b64encode(b"\x80" * 800).decode(),
        audio_format=AudioFormat(),
    )
    state = agent.get_init_state()
    try:
        for _ in range(4):
            reply, state = agent.get_next_chunk(state, user)
            if reply.contains_speech:
                break
        assert reply.audio_format == fmt
        assert reply.get_audio_bytes() == b"\x12\x34" * 2400
    finally:
        adapter.disconnect()


def test_worker_failure_surfaces_original_error_and_releases_process(tmp_path):
    import pytest

    source = tmp_path / "failure.py"
    source.write_text("""
class Worker:
    def connect(self, config, system_prompt):
        return {"sample_rate": 16000}
    def step(self, pcm):
        raise ValueError("native decoder failed")
    def disconnect(self):
        pass
""")
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000)
    adapter = NativeRealtimeAdapter(
        tick_duration_ms=100,
        audio_format=fmt,
        native_width_ms=80,
        command=worker_command(sys.executable, source, "Worker"),
        config={},
    )
    agent = DiscreteTimeAudioNativeAgent(
        [],
        "",
        provider="open_model",
        adapter=adapter,
        audio_format=fmt,
        tick_duration_ms=100,
    )
    state = agent.get_init_state()
    with pytest.raises(RuntimeError, match="native decoder failed"):
        for _ in range(5):
            agent.get_next_chunk(state)
    assert not adapter.is_connected


@pytest.mark.parametrize("replacement", [False, True])
def test_listen_control_retires_only_unplayed_audio(tmp_path, replacement):
    source = tmp_path / "listen.py"
    source.write_text("""
import base64
class Worker:
    def connect(self, config, system_prompt):
        self.block = 0
        self.replace = config["replacement"]
        self.replaced = False
        return {"sample_rate": 16000}
    def step(self, pcm):
        self.block += 1
        audio = b'\\x12\\x34' * 16000 if self.block == 1 else b''
        cancel = pcm.startswith(b"S") and not self.replaced
        if cancel and self.replace:
            self.replaced = True
            audio = b'R!' * 3200
        return {"sample_rate": 16000, "audio_pcm16_b64": base64.b64encode(audio).decode(), "cancel_pending": cancel}
    def disconnect(self):
        pass
""")
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000)
    adapter = NativeRealtimeAdapter(
        tick_duration_ms=100,
        audio_format=fmt,
        native_width_ms=100,
        command=worker_command(sys.executable, source, "Worker"),
        config={"replacement": replacement},
    )
    agent = DiscreteTimeAudioNativeAgent(
        [],
        "",
        provider="open_model",
        adapter=adapter,
        audio_format=fmt,
        tick_duration_ms=100,
    )
    state = agent.get_init_state()
    stop = UserMessage.voice(
        audio_content=base64.b64encode(b"S!" * 1600).decode(), audio_format=fmt
    )
    try:
        for _ in range(8):
            reply, state = agent.get_next_chunk(state)
            if reply.contains_speech:
                break
        assert reply.get_audio_bytes() == b"\x12\x34" * 1600
        for _ in range(8):
            reply, state = agent.get_next_chunk(state, stop)
            if reply.raw_data["truncated_audio_bytes"]:
                break
        assert reply.raw_data["truncated_audio_bytes"] > 0
        if replacement:
            assert reply.get_audio_bytes() == b"R!" * 1600
            following, _ = agent.get_next_chunk(state, stop)
            assert following.get_audio_bytes() == b"R!" * 1600
            return
        assert reply.get_audio_bytes() == bytes(3200)
        for _ in range(4):
            reply, state = agent.get_next_chunk(state, stop)
            if any(
                e.get("cancel_pending") for e in reply.raw_data["serializable_events"]
            ):
                break
        assert any(
            e.get("cancel_pending") for e in reply.raw_data["serializable_events"]
        )
        assert not reply.raw_data["was_truncated"]
    finally:
        adapter.disconnect()


@pytest.mark.parametrize("failure", ["connect", "disconnect"])
def test_worker_releases_partial_or_connected_session_once(tmp_path, failure):
    source = tmp_path / "counted.py"
    attempts = tmp_path / "cleanup"
    source.write_text("""
from pathlib import Path
class Worker:
    def connect(self, config, system_prompt):
        self.attempts = Path(config["attempts"])
        if config["failure"] == "connect":
            raise ValueError("connect failed")
        return {"sample_rate": 16000}
    def disconnect(self):
        with self.attempts.open("a") as output:
            output.write("release\\n")
        raise ValueError("disconnect failed")
""")
    requests = [
        {
            "session_id": "test",
            "sequence": 1,
            "op": "connect",
            "config": {"attempts": str(attempts), "failure": failure},
            "system_prompt": "",
        }
    ]
    if failure == "disconnect":
        requests.append({"session_id": "test", "sequence": 2, "op": "disconnect"})

    process = subprocess.run(
        worker_command(sys.executable, source, "Worker"),
        input="".join(json.dumps(request) + "\n" for request in requests),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(process.stdout.splitlines()[-1])["error"] == (
        f"ValueError: {failure} failed"
    )
    assert attempts.read_text().splitlines() == ["release"]


def test_slow_disconnect_uses_shutdown_deadline_and_releases_session(
    tmp_path, monkeypatch
):
    from tau2 import config

    monkeypatch.setattr(config, "DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT", 0.1)
    source = tmp_path / "slow.py"
    source.write_text("""
import time
class Worker:
    def connect(self, config, system_prompt):
        time.sleep(0.2)
        return {"sample_rate": 16000}
    def disconnect(self):
        time.sleep(0.8)
""")
    adapter = NativeRealtimeAdapter(
        tick_duration_ms=100,
        audio_format=AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000),
        native_width_ms=80,
        command=worker_command(sys.executable, source, "Worker"),
        config={},
    )
    adapter.connect("", [], None)
    with pytest.raises(TimeoutError, match="disconnect"):
        adapter.disconnect()
    assert not adapter.is_connected


def test_native_frames_of_one_reply_share_an_utterance_until_silence(tmp_path):
    """Played-audio ASR needs whole phrases even for a continuous frame codec."""
    source = tmp_path / "phrase.py"
    source.write_text("""
import base64
class Worker:
    def connect(self, config, system_prompt):
        self.index = 0
        return {"sample_rate": 16000}
    def step(self, pcm):
        samples = [1800, 1850] + [4] * 12 + [1900]
        value = samples[min(self.index, len(samples)-1)]
        self.index += 1
        audio = value.to_bytes(2, "little") * 1600
        return {"sample_rate": 16000, "audio_pcm16_b64": base64.b64encode(audio).decode()}
    def disconnect(self):
        pass
""")
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000)
    adapter = NativeRealtimeAdapter(
        tick_duration_ms=100,
        audio_format=fmt,
        native_width_ms=100,
        command=worker_command(sys.executable, source, "Worker"),
        config={},
    )
    agent = DiscreteTimeAudioNativeAgent(
        [],
        "",
        adapter=adapter,
        provider="open_model",
        audio_format=fmt,
        tick_duration_ms=100,
    )
    state = agent.get_init_state()
    try:
        frames = {}
        for _ in range(20):
            reply, state = agent.get_next_chunk(state)
            value = int.from_bytes(reply.get_audio_bytes()[:2], "little")
            frames[value] = reply
            if value == 1900:
                break
        assert frames[1800].utterance_ids == frames[1850].utterance_ids
        assert frames[1800].utterance_ids
        assert frames[4].contains_speech is False
        assert not frames[4].utterance_ids
        assert frames[1900].utterance_ids != frames[1800].utterance_ids
    finally:
        agent.stop(state=state)
