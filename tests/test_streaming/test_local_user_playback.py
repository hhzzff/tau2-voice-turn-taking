"""Replay normalized realtime events without cloud or neural ASR dependencies."""

import base64
import json
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("soxr")
pytest.importorskip("soundfile")
from experiments.tau_voice.local_user.agenda import private_answer_text
from experiments.tau_voice.local_user.config import LocalUserConfig
from experiments.tau_voice.local_user.llm import requested_private_fields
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


def target_for(tmp_path, *, scene="I01", **kw):
    runtime = ScenarioRuntime(
        LocalUserConfig(**kw),
        next(c for c in load_scenes() if c["id"] == scene),
        Recorder(tmp_path / "out"),
        None,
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
    await emit(target, "_transcript.done", transcript="迟到的文本")
    for _ in range(9):
        target.play_frame(now())
    if asr:
        assert not r.history and not r.observations
    else:
        assert r.history[-1]["content"] == "迟到的文本"
        assert r.asr_queue.empty()
    await r.close()
    await r.rec.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True])
async def test_final_only_transcript_waits_for_playback_and_is_delivered_once(
    tmp_path, late
):
    target = target_for(tmp_path)
    r = target.runtime
    try:
        await audio(target)
        if not late:
            await emit(target, "_transcript.done", transcript="车费是多少？")
        for _ in range(9):
            target.play_frame(now())
            assert not r.history and not r.observations
        target.play_frame(now())
        if late:
            assert not r.history and r.snapshot()["observed_item_id"] == "a"
        await emit(target, "_transcript.done", transcript="车费是多少？")
        assert [h["content"] for h in r.history] == ["车费是多少？"]
        assert r.asr is None
    finally:
        await r.close()
        await r.rec.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "heard,dinner,taxi,expected",
    [
        (
            "你需要告诉我饭钱总额，车费是多少？",
            "饭钱总额",
            "车费是多少",
            ["dinner_amount", "taxi_amount"],
        ),
        (
            "你需要告诉我范前总额，车费是多少？",
            "范前总额",
            "车费是多少",
            ["dinner_amount", "taxi_amount"],
        ),
        ("车费是多少？", "车费是多少", "车费是多少", ["taxi_amount"]),
        ("车费金额是多少？", "车费金额", "车费金额", ["taxi_amount"]),
        ("饭钱金额是多少？", "饭钱金额", "饭钱金额", ["dinner_amount"]),
        (
            "两笔金额各是多少？",
            "两笔金额",
            "两笔金额",
            ["dinner_amount", "taxi_amount"],
        ),
        (
            "请提供两张付款记录",
            "两张付款记录",
            "两张付款记录",
            ["dinner_amount", "taxi_amount"],
        ),
        ("金额是多少？", "金额", "金额", []),
    ],
)
async def test_p03_played_evidence_limits_amount_disclosure(
    tmp_path, heard, dinner, taxi, expected
):
    target = target_for(tmp_path, scene="P03")
    r = target.runtime

    def respond(request):
        payload = json.loads(json.loads(request.content)["messages"][-1]["content"])
        assert payload["actually_heard"] == heard
        assert payload["already_delivered"] == {}
        assert all(isinstance(v, str) for v in payload["field_meanings"].values())
        wire = {
            "asked": [
                {"field": "dinner_amount", "evidence": dinner},
                {"field": "taxi_amount", "evidence": taxi},
            ],
            "other_question": "",
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(wire)}}]}
        )

    try:
        await emit(target, "_transcript.delta", delta=heard)
        await audio(target)
        assert not r.snapshot()["current_reply_text"]
        for _ in range(10):
            target.play_frame(now())
        assert r.asr is None and r.asr_queue.empty()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            r.client = client
            for stage in r.case["scenario_runtime"]["stages"]:
                if stage["kind"] != "private_answer":
                    continue
                selected = await requested_private_fields(r, r.snapshot(), stage)
                assert selected == expected
                if expected:
                    assert not stage["other_question"]
                answer = private_answer_text(stage, selected)
                for key in ("dinner_amount", "taxi_amount"):
                    assert (stage["private_fields"][key]["answer"] in answer) == (
                        key in expected
                    )
    finally:
        await r.close()
        await r.rec.close()


@pytest.mark.asyncio
async def test_p03_interrupted_item_cannot_disclose_unplayed_dinner(tmp_path):
    target = target_for(tmp_path, scene="P03")
    r = target.runtime
    try:
        await emit(target, "_transcript.delta", delta="车费是多少？", end_ms=40)
        await emit(target, "_transcript.delta", delta="范前总额呢？", end_ms=180)
        await audio(target)
        target.play_frame(now())
        target.play_frame(now())
        target.buffers["a"].heard.cancelled = True
        target.end_item(target.buffers["a"].heard, "server_vad")
        await emit(target, "_transcript.done", transcript="车费是多少？范前总额呢？")
        assert r.snapshot()["current_reply_text"] == "车费是多少？"
        wire = {
            "asked": [{"field": "dinner_amount", "evidence": "范前总额"}],
            "other_question": "",
        }

        def respond(request):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(wire)}}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            r.client = client
            stage = next(
                s for s in r.case["scenario_runtime"]["stages"] if s["id"] == "answer1"
            )
            with pytest.raises(ValueError, match="without actual question evidence"):
                await requested_private_fields(r, r.snapshot(), stage)
    finally:
        await r.close()
        await r.rec.close()
