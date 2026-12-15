"""Replay normalized realtime events without cloud or neural ASR dependencies."""

import base64
from types import SimpleNamespace

import pytest

pytest.importorskip("soxr")
pytest.importorskip("soundfile")
from experiments.tau_voice.local_user.config import LocalUserConfig
from experiments.tau_voice.local_user.participant import LocalStreamingUser
from experiments.tau_voice.local_user.playback_text import PlaybackText
from experiments.tau_voice.local_user.recording import Recorder, Track, now
from experiments.tau_voice.local_user.scenario import ScenarioRuntime
from experiments.tau_voice.local_user.scenarios import load_scenes
from experiments.tau_voice.local_user.target import ContinuousOpenAITarget


def test_underrun_and_truncated_native_tail():
    t = PlaybackText()
    t.append("一二三四")
    assert t.release(320, 960, True) == "一"
    t.append("五六七八")
    assert t.release(320, 0, False) == "一"
    t.done = "未来"
    assert t.final(False) == "一"
    assert t.release(640, 640, True) == "一二三四"


def test_timestamped_prefix_invariant():
    for tail in ("下雨", "晴天"):
        t = PlaybackText()
        t.append("今天", 40)
        t.append(tail, 80)
        assert not t.release(320, 960, True)
        assert t.release(640, 640, True) == "今天"
        assert t.final(False) == "今天"
        assert t.release(1280, 0, True) == "今天" + tail


def target_for(tmp_path, **kw):
    runtime = ScenarioRuntime(
        LocalUserConfig(**kw), load_scenes()[0], Recorder(tmp_path / "out"), None
    )
    runtime.agent_track = Track(now(), 16000)
    return ContinuousOpenAITarget(
        SimpleNamespace(model="test"), LocalStreamingUser(runtime), runtime.rec
    )


async def emit(target, kind, **kw):
    await target._process_event(
        dict(
            type="response.output_audio" + kind,
            item_id="a",
            response_id="r",
            content_index=0,
            **kw,
        )
    )


async def audio(target):
    await emit(target, ".delta", delta=base64.b64encode(b"\x20\x20" * 4800).decode())
    await emit(target, ".done")


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_paced_native_event_and_late_final(tmp_path, interrupted):
    target = target_for(tmp_path)
    r = target.runtime
    await r.start()
    assert r.asr is None
    await emit(target, "_transcript.delta", delta="开始", end_ms=40)
    await emit(target, "_transcript.delta", delta="尚未听到", end_ms=180)
    await audio(target)
    assert not r.observations
    target.play_frame(now())
    assert not r.observations
    target.play_frame(now())
    assert r.observations["a"]["text"] == "开始"
    if interrupted:
        item = target.buffers["a"].heard
        item.cancelled = True
        target.end_item(item, "server_vad")
    else:
        for _ in range(9):
            target.play_frame(now())
    await emit(target, "_transcript.done", transcript="开始尚未听到")
    assert r.history[-1]["content"] == ("开始" if interrupted else "开始尚未听到")
    assert r.history[-1]["interrupted"] == interrupted
    await r.close()
    await r.rec.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,with_text,asr",
    [
        ("auto", False, True),
        ("auto", True, False),
        ("asr", True, True),
        ("native", False, False),
    ],
)
async def test_select_once_per_item(tmp_path, mode, with_text, asr):
    target = target_for(tmp_path, observation_mode=mode, asr={"model_path": tmp_path})
    if with_text:
        await emit(target, "_transcript.delta", delta="一句完整的话")
    await audio(target)
    target.play_frame(now())
    r = target.runtime
    assert (r.asr_queue.qsize() > 0) == asr
    assert ("a" in r.native_items) != asr
    await r.rec.close()
