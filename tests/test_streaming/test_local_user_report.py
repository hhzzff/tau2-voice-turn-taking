"""Check that listening reports distinguish playback from provider events."""

from types import SimpleNamespace

import pytest

from experiments.tau_voice.local_user_report import heard_utterances, playback_stops


def test_unfinished_asr_remains_partial_in_listening_report():
    events = [
        {"kind": "target_first_play", "item_id": "a", "mono_ns": 1_000_000_000},
        {
            "kind": "heard_partial",
            "item_id": "a",
            "mono_ns": 2_000_000_000,
            "text": "实际已听到的开头",
        },
    ]
    rows = heard_utterances(events, {"a": "包含尚未播放的服务端完整回复"}, 0)
    assert rows[0]["text"] == "实际已听到的开头"
    assert rows[0]["asr_finalized"] is False
    assert rows[0]["at"] == 1 and rows[0]["text_available_at"] == 2
    events.append(
        {
            "kind": "heard_agent_complete",
            "item_id": "a",
            "mono_ns": 3_000_000_000,
            "text": "完整实际听到的回复",
        }
    )
    row = heard_utterances(events, {}, 0)[0]
    assert row["asr_finalized"] and row["text"] == "完整实际听到的回复"
    events[0]["at"] = 900_000_000
    assert heard_utterances(events, {}, 0)[0]["at"] == 0.9


def test_playback_receipts_must_follow_and_match_the_stop():
    def stop(item):
        return dict(
            kind="target_playback_stop",
            item_id=item,
            mono_ns=4_000_000_000,
            at=3_000_000_000,
            played_ms=40,
            discarded_bytes=640,
            content_index=0,
            audio_end_ms=40,
        )

    def receipt(item, index=0, end=40):
        return {
            "kind": "target_event",
            "event": {
                "type": "conversation.item.truncated",
                "item_id": item,
                "content_index": index,
                "audio_end_ms": end,
            },
        }

    legacy = stop("old")
    del legacy["content_index"], legacy["audio_end_ms"], legacy["at"]
    events = [
        receipt("a"),
        stop("a"),
        stop("b"),
        stop("c"),
        stop("d"),
        legacy,
        receipt("other"),
        receipt("b", index=1),
        receipt("c", end=41),
        receipt("d"),
        receipt("old"),
    ]
    rows = playback_stops(events, 1_000_000_000)
    assert [row["ack"] for row in rows] == [
        "missing",
        "mismatch",
        "mismatch",
        "confirmed",
        "unknown",
    ]
    assert rows[0]["discarded_ms"] == 20
    assert rows[0]["at"] == 2 and rows[-1]["at"] == 3


def test_overlap_uses_timestamp_track_and_ignores_quiet_or_partial_windows(tmp_path):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("soxr")
    from experiments.tau_voice.local_user.recording import Track
    from experiments.tau_voice.local_user_bench import save_tracks, voiced_overlap_ms

    runtime = SimpleNamespace(user_track=Track(0, 16000), agent_track=Track(0, 16000))
    loud = b"\x00\x80" * 160
    runtime.user_track.add(0, loud, segment="user")
    runtime.user_track.add(30_000_000, loud, segment="user")
    runtime.agent_track.add(0, b"\x64\x00" * 160, segment="agent")
    runtime.agent_track.add(30_000_000, loud, segment="reply")
    assert save_tracks(runtime, tmp_path, 640) == 10
    timed, rate = sf.read(tmp_path / "stereo-timing.flac", dtype="int16")
    listening, _ = sf.read(tmp_path / "stereo.flac", dtype="int16")
    assert rate == 16000
    assert voiced_overlap_ms(timed) == 10
    assert voiced_overlap_ms(timed[:-1]) == 0
    assert voiced_overlap_ms(listening) == 0
