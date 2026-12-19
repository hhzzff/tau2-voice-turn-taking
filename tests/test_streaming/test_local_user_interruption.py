"""Exercise the continuous clock while truncation writes are backpressured."""

import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

pytest.importorskip("soundfile", reason="requires the local-user extra")
pytest.importorskip("soxr", reason="requires the local-user extra")

from experiments.tau_voice.local_user.observation import PlaybackObservation
from experiments.tau_voice.local_user.target import ContinuousOpenAITarget


def target_with_player():
    runtime = SimpleNamespace(
        playback=PlaybackObservation(),
        sent_turn=1,
        begin_agent=Mock(),
        end_agent=Mock(),
    )
    user = SimpleNamespace(runtime=runtime, observe_played=Mock())
    provider = SimpleNamespace(model="test", truncate_item=AsyncMock())
    return ContinuousOpenAITarget(provider, user, Mock())


async def queue_audio(target, item, *, index=0, completed=False, duration=200):
    rid = "r-" + item
    await target._process_event({"type": "response.created", "response": {"id": rid}})
    await target._process_event(
        {
            "type": "response.output_audio.delta",
            "item_id": item,
            "content_index": index,
            "response_id": rid,
            "delta": base64.b64encode(b"\x00\x20" * (24 * duration)).decode(),
        }
    )
    if completed:
        await target._process_event(
            {"type": "response.done", "response": {"id": rid, "status": "completed"}}
        )


@pytest.mark.asyncio
async def test_vad_stops_all_items_before_first_network_wait():
    target = target_with_player()
    await queue_audio(target, "a", completed=True)
    await queue_audio(target, "b", index=1)
    target.play_frame(1)
    target.play_frame(20_000_001)
    blocked = asyncio.Event()
    release = asyncio.Event()

    async def slow_send(*args):
        blocked.set()
        await release.wait()

    target.provider.truncate_item.side_effect = slow_send
    vad = {"type": "input_audio_buffer.speech_started", "audio_start_ms": 0}
    task = asyncio.create_task(target._process_event(vad))
    try:
        await asyncio.wait_for(blocked.wait(), 2)
        target.play_frame(40_000_001)
        assert target.user.observe_played.call_count == 2
        assert all(not b.pcm for b in target.buffers.values())
    finally:
        release.set()
        await task
    await target._process_event(vad)
    assert target.provider.truncate_item.await_args_list == [
        call("a", 0, 40),
        call("b", 1, 0),
    ]
    assert target.playback.responses["r-a"]["status"] == "completed"
    target.runtime.end_agent.assert_called_once_with(
        target.playback.items["a"], "server_vad"
    )


@pytest.mark.asyncio
async def test_late_audio_cannot_restart_playback_or_hide_a_new_response():
    target = target_with_player()
    await queue_audio(target, "a")
    target.play_frame(1)
    await target._process_event({"type": "input_audio_buffer.speech_started"})
    for item in ("a", "late"):
        await target._process_event(
            {
                "type": "response.output_audio.delta",
                "item_id": item,
                "response_id": "r-a",
                "delta": base64.b64encode(b"\x00\x20" * 4800).decode(),
            }
        )
    await queue_audio(target, "b", completed=True, duration=20)
    target.play_frame(20_000_001)
    assert [
        c.args[0].utterance_ids for c in target.user.observe_played.call_args_list
    ] == [["a"], ["b"]]
    assert not any(b.pcm for b in target.buffers.values())
    await target._process_event({"type": "input_audio_buffer.speech_started"})
    target.provider.truncate_item.assert_awaited_once_with("a", 0, 20)


@pytest.mark.asyncio
async def test_underrun_silence_does_not_advance_truncation():
    target = target_with_player()
    await queue_audio(target, "a")
    for i in range(15):
        target.play_frame(i * 20_000_000)
    played = target.playback.items["a"].played
    assert 0 < played <= 200 * 16
    assert target.user.observe_played.call_count == 15
    await target._process_event({"type": "input_audio_buffer.speech_started"})
    target.provider.truncate_item.assert_awaited_once_with("a", 0, played // 16)
    (stop,) = [
        c.kwargs
        for c in target.rec.emit.call_args_list
        if c.args[0] == "target_playback_stop"
    ]
    assert stop["played_ms"] == stop["audio_end_ms"] == played // 16
    assert stop["content_index"] == 0
