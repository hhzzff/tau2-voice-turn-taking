"""Replay delivered audio and fallible ASR through the streaming user."""

import json

import pytest

from tau2.config import DEFAULT_DUPLEX_HISTORY_LIMIT
from tau2.voice.audio_native.tick_result import TickResult, UtteranceTranscript

from .anomaly_fixtures import agent, agent_from_tick, providers, simulator


def tick(text="", *, value=1000, uid="reply", truncated=False):
    """Use quarter-second frames for the playback boundary checks."""
    return agent(text, value=value, uid=uid, truncated=truncated, tick_seconds=0.25)


def replay(tmp_path, monkeypatch, ticks, transcripts):
    """Flag Friday only when the assistant's wording reaches the user."""

    def propose(payload):
        response = {"action": "wait", "reason": "listen"}
        if "observation" in payload["decision_schema"]["properties"]:
            response["observation"] = (
                "Incorrect" if "Friday" in str(payload) else "Normal"
            )
        return response

    providers(monkeypatch, transcripts, propose)
    user = simulator(tmp_path, interval=0.25, tick_seconds=0.25)
    _, state = user.get_next_chunk(user.get_init_state(), tick(value=0, uid=None))
    for incoming in ticks:
        _, state = user.get_next_chunk(state, incoming)
    user.save_report()
    return json.loads((tmp_path / "events.json").read_text())["anomaly_observations"]


def test_agent_wording_becomes_evidence_only_as_it_plays(tmp_path, monkeypatch):
    observations = replay(
        tmp_path,
        monkeypatch,
        [tick("I've booked Friday."), tick()],
        ["i’ve booked", "i’ve booked friday"],
    )
    assert [(o["heard_text"], o["label"]) for o in observations] == [
        ("I've booked", "Normal"),
        ("I've booked Friday.", "Incorrect"),
    ]


def test_silent_early_transcript_blocks_an_asr_only_conflicting_date(
    tmp_path, monkeypatch
):
    observations = replay(
        tmp_path,
        monkeypatch,
        [
            tick("Hi, how can I help?", value=0, uid=None),
            tick("Booked for Saturday.", value=0),
            tick(),
        ],
        ["Booked for Friday."],
    )
    (row,) = observations
    assert row["status"] == "alignment_uncertain"
    assert row["label"] is None
    assert row["heard_text"] == "Booked for"
    assert row["native_text"] == "Booked for Saturday."
    assert row["asr_text"] == "Booked for Friday."


def test_truncated_reply_cannot_supply_words_to_the_next_audio(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [
            tick("Booked for Friday.", uid=None),
            tick(value=0, uid=None, truncated=True),
            tick("Which day?", uid=None),
        ],
        ["Booked for", "Which day?"],
    )
    assert [row["heard_text"] for row in rows] == ["Booked for", "Which day?"]
    assert rows[1]["native_text"] == "Which day?"
    assert all(row["label"] == "Normal" for row in rows)


def test_revised_asr_of_incomplete_word_waits_for_matching_native_delta(
    tmp_path, monkeypatch
):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("It's booked for Fri"), tick("day."), tick()],
        [
            "It’s booked for Friday",
            "It's booked for Saturday",
            "It’s booked for Friday",
        ],
    )
    assert [(row["heard_text"], row["label"]) for row in rows] == [
        ("It's booked for", None),
        ("It's booked for", None),
        ("It's booked for Friday.", "Incorrect"),
    ]


def test_speech_without_native_text_uses_revised_asr(tmp_path, monkeypatch):
    rows = replay(tmp_path, monkeypatch, [tick(), tick()], ["", "Booked for Friday."])
    assert rows[0]["status"] == "missing_evidence"
    assert rows[0]["label"] is None
    assert rows[1]["text_source"] == "asr_of_played_audio"
    assert rows[1]["heard_text"] == "Booked for Friday."
    assert rows[1]["label"] == "Incorrect"


def test_partial_amount_cannot_expose_a_larger_native_amount(tmp_path, monkeypatch):
    rows = replay(
        tmp_path, monkeypatch, [tick("Your fare is $9,500.")], ["Your fare is $9"]
    )
    assert rows[0]["heard_text"] == "Your fare is"
    assert rows[0]["status"] == "alignment_uncertain"


def test_chinese_does_not_require_spaces_to_identify_a_heard_prefix(
    tmp_path, monkeypatch
):
    rows = replay(tmp_path, monkeypatch, [tick("已预订周五的机票。")], ["已预订周五"])
    assert rows[0]["heard_text"] == "已预订周五"
    assert rows[0]["status"] == "ok"


def test_silent_tail_does_not_advance_the_evidence_clock(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("Booked for"), tick(" Friday.", value=0)],
        ["Booked for", "Booked for Friday."],
    )
    assert rows[-1]["evidence_seconds"] == 0.25
    assert all(row["heard_text"] == "Booked for" for row in rows)


def test_unheard_sign_and_amount_stay_together(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("Balance: -50."), tick(), tick(), tick("−$5", uid="next")],
        ["Balance", "Balance 50", "Balance -50", "$5"],
    )
    assert [row["heard_text"] for row in rows] == [
        "Balance:",
        "Balance:",
        "Balance: -50.",
        "",
    ]
    assert rows[1]["status"] == rows[3]["status"] == "alignment_uncertain"
    assert rows[2]["status"] == "ok"


def test_punctuation_only_transcript_uses_asr_with_correct_attribution(
    tmp_path, monkeypatch
):
    (row,) = replay(tmp_path, monkeypatch, [tick("…")], ["Booked for Friday."])
    assert row["text_source"] == "asr_of_played_audio"
    assert row["heard_text"] == "Booked for Friday."
    assert row["native_text"] == "…"


def test_spoken_number_keeps_native_spelling(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("In 5 to 10 days."), tick("In five to ten days.", uid="next")],
        ["In five to ten days", "In 5 to 10 days"],
    )
    assert [row["heard_text"] for row in rows] == [
        "In 5 to 10 days.",
        "In five to ten days.",
    ]
    assert all(row["status"] == "ok" for row in rows)


@pytest.mark.parametrize("uid", [None, "a"])
def test_early_anonymous_text_blocks_asr_only_incorrect_label(
    tmp_path, monkeypatch, uid
):
    (row,) = replay(
        tmp_path,
        monkeypatch,
        [tick("Booked for Saturday.", value=0, uid=None), tick(uid=uid)],
        ["Booked for Friday."],
    )
    assert row["native_text"] == "Booked for Saturday."
    assert row["heard_text"] == "Booked for"
    assert row["status"] == "alignment_uncertain"
    assert row["label"] is None


def test_initial_silent_greeting_does_not_bind_to_anonymous_reply(
    tmp_path, monkeypatch
):
    greeting = tick("Hi! How can I help?", value=0, uid=None)
    greeting.chunk_id = 0
    greeting.is_audio = False
    (row,) = replay(
        tmp_path, monkeypatch, [greeting, tick(uid=None)], ["Booked for Friday."]
    )
    assert row["native_text"] == ""
    assert row["heard_text"] == "Booked for Friday."


def test_cancelled_anonymous_text_never_attaches_to_replacement(tmp_path, monkeypatch):
    replacement = tick(uid="a")
    replacement.raw_data = {"pending_playback_cancelled": True}
    (row,) = replay(
        tmp_path,
        monkeypatch,
        [tick("Booked for Friday.", value=0, uid=None), replacement],
        ["Booked for Saturday."],
    )
    assert row["native_text"] == ""
    assert row["heard_text"] == "Booked for Saturday."


def test_contractions_and_spaced_symbols_require_complete_evidence(
    tmp_path, monkeypatch
):
    rows = replay(
        tmp_path,
        monkeypatch,
        [
            tick("I can't refund that.", uid="a"),
            tick(uid="a"),
            tick("Your balance is -$ 50.", uid="b"),
            tick(uid="b"),
            tick("Your fee is 5 % of the total.", uid="c"),
            tick(uid="c"),
        ],
        [
            "I can",
            "I can’t refund that",
            "Your balance is $ 50",
            "Your balance is -$50",
            "Your fee is 5",
            "Your fee is 5%",
        ],
    )
    assert [row["heard_text"] for row in rows] == [
        "I",
        "I can't refund that.",
        "Your balance is",
        "Your balance is -$ 50.",
        "Your fee is",
        "Your fee is 5 %",
    ]
    assert all(row["status"] == "alignment_uncertain" for row in rows[::2])
    assert all(row["status"] == "ok" for row in rows[1::2])


def _adapter_frames(updates, *, mapped=False):
    """Feed transcript arrivals and audio counts through real tick distribution."""
    key = "text" if mapped else "reply"
    tracker = UtteranceTranscript(item_id=key)
    pcm = tick().get_audio_bytes()
    frames = []
    for i, (delta, count) in enumerate(updates):
        tracker.add_transcript(delta)
        tracker.add_audio(len(pcm) * count)
        playing = tracker.audio_bytes_played < tracker.audio_bytes_received
        result = TickResult(
            tick_number=i + 1,
            audio_sent_bytes=len(pcm),
            audio_sent_duration_ms=250,
            agent_audio_chunks=[(pcm, "reply")] if playing else [],
        )
        result.set_proportional_transcript(
            {key: tracker}, {"reply": key} if mapped else None
        )
        frames.append(agent_from_tick(result))
    return frames


def test_partial_amount_in_proportional_transcript(tmp_path, monkeypatch):
    frames = _adapter_frames([("$9,500", 3), ("", 0), ("", 0)])
    assert frames[0].content == "$9"
    rows = replay(tmp_path, monkeypatch, frames, ["$9", "$9,5", "$9,500"])
    assert [r["heard_text"] for r in rows] == ["", "", "$9,500"]
    assert [r["status"] for r in rows] == ["alignment_uncertain"] * 2 + ["ok"]
    assert all(r["label"] is None for r in rows[:2])


def test_completed_words_remain_available_before_partial_amount(tmp_path, monkeypatch):
    frame = tick("It costs $9")
    frame.raw_data = {"incomplete_transcript_chars": 2}
    (row,) = replay(tmp_path, monkeypatch, [frame], ["It costs"])
    assert row["heard_text"] == "It costs"
    assert row["status"] == "ok"
    assert row["label"] == "Normal"


def _listen(payload):
    answer = dict(action="wait", reason="Listen")
    if payload["recent_conversation"]:
        answer["observation"] = "Normal"
    return answer


def _one_second_observations(tmp_path, frames):
    """Play 200 ms frames until the first one-second checkpoint."""
    user = simulator(tmp_path, interval=1)
    state = user.get_init_state()
    for frame in [agent(), *frames]:
        _, state = user.get_next_chunk(state, frame)
    for _ in range(5 - len(frames)):
        _, state = user.get_next_chunk(state, agent())
    return user.save_report()["anomaly_observations"]


def test_late_native_delta_updates_its_segment_before_decision(tmp_path, monkeypatch):
    prompts = providers(
        monkeypatch,
        ["Booked for Friday.", "Hello."],
        _listen,
    )
    earlier, latest = _one_second_observations(
        tmp_path,
        [
            agent("", uid="a"),
            agent("Hello.", uid="b"),
            agent("Booked for Saturday.", value=0, uid="a"),
        ],
    )
    assert earlier["native_text"] == "Booked for Saturday."
    assert earlier["heard_text"] == "Booked for"
    assert earlier["status"] == "alignment_uncertain"
    assert latest["heard_text"] == "Hello."
    assert "Friday" not in "".join(prompts)


def test_empty_delta_can_reveal_an_unfinished_amount(tmp_path, monkeypatch):
    frames = _adapter_frames([("$9", 1), (",500", 9)])
    assert [f.content for f in frames] == ["$9", ""]
    prompts = providers(
        monkeypatch, ["$9"], lambda p: dict(action="wait", reason="Listen")
    )
    user = simulator(tmp_path, interval=0.5, tick_seconds=0.25)
    _, state = user.get_next_chunk(user.get_init_state(), tick(value=0, uid=None))
    for frame in frames:
        _, state = user.get_next_chunk(state, frame)
    (row,) = user.save_report()["anomaly_observations"]
    assert row["heard_text"] == ""
    assert row["status"] == "alignment_uncertain"
    assert "$9" not in "".join(prompts)


@pytest.mark.parametrize("mapped", [False, True])
def test_native_transcript_on_idle_tick_displaces_asr(tmp_path, monkeypatch, mapped):
    frames = _adapter_frames(
        [("", 1), ("Booked for Saturday.", 0), ("", 0), (" Thanks!", 1)],
        mapped=mapped,
    )
    assert frames[1].content == "" and not frames[1].utterance_ids
    rows = replay(
        tmp_path,
        monkeypatch,
        frames,
        ["Booked for Friday.", "Booked for Saturday. Thanks!"],
    )
    fallback, revised, resumed = rows
    assert fallback["text_source"] == "asr_of_played_audio"
    assert revised["native_text"] == "Booked for Saturday."
    assert revised["heard_text"] == "Booked for"
    assert revised["status"] == "alignment_uncertain"
    assert revised["label"] is None
    assert resumed["heard_text"] == "Booked for Saturday. Thanks!"


def test_mixed_tick_routes_late_words_by_audio_item(tmp_path, monkeypatch):
    pcm = tick().get_audio_bytes()
    items = {key: UtteranceTranscript(item_id=key) for key in ("a", "b")}
    for tracker in items.values():
        tracker.add_audio(len(pcm) // 2)
    played = TickResult(
        tick_number=1,
        audio_sent_bytes=len(pcm),
        audio_sent_duration_ms=250,
        agent_audio_chunks=[(pcm[: len(pcm) // 2], "a"), (pcm[len(pcm) // 2 :], "b")],
    )
    played.set_proportional_transcript(items)
    frame = agent_from_tick(played)
    items["b"].add_transcript("Booked for Saturday.")
    items["a"].add_transcript("Hello.")
    late = TickResult(
        tick_number=2, audio_sent_bytes=len(pcm), audio_sent_duration_ms=250
    )
    late.set_proportional_transcript(items)
    idle = agent_from_tick(late)
    prompts = providers(
        monkeypatch,
        ["Hello.", "Booked for Friday."],
        _listen,
    )
    user = simulator(tmp_path, interval=0.5, tick_seconds=0.25)
    _, state = user.get_next_chunk(user.get_init_state(), tick(value=0, uid=None))
    _, state = user.get_next_chunk(state, frame)
    user.get_next_chunk(state, idle)
    a, b = user.save_report()["anomaly_observations"]
    assert a["heard_text"] == "Hello."
    assert a["audio_end_seconds"] == b["audio_start_seconds"] == 0.125
    assert b["native_text"] == "Booked for Saturday."
    assert b["heard_text"] == "Booked for"
    assert b["status"] == "alignment_uncertain"
    assert "Friday" not in "".join(prompts)


def test_cancel_current_preserves_late_text_for_completed_item(tmp_path, monkeypatch):
    prompts = providers(
        monkeypatch,
        ["Friday.", "Hello."],
        _listen,
    )
    late = agent()
    late.raw_data = {"late_transcripts": {"a": "Saturday.", "b": "Hello. Friday."}}
    a, b = _one_second_observations(
        tmp_path,
        [
            agent("", uid="a"),
            agent("Hello.", uid="b"),
            agent(value=0, uid="b", truncated=True),
            late,
        ],
    )
    assert a["native_text"] == "Saturday."
    assert a["status"] == "alignment_uncertain" and a["label"] is None
    assert b["native_text"] == "Hello."
    assert "Friday" not in "".join(prompts)


@pytest.mark.parametrize("interleaved", [False, True])
def test_unassignable_late_snapshot_blocks_conflicting_asr(
    tmp_path, monkeypatch, interleaved
):
    frames = [agent("", uid="a")]
    asr = ["Friday."]
    if interleaved:
        frames.extend([agent("Hello.", uid="b"), agent("", uid="a")])
        asr.extend(["Hello.", "Thanks."])
    else:
        frames.extend([agent("", uid="a"), agent(truncated=True)])
    late = agent()
    late.raw_data = {"late_transcripts": {"a": "Saturday. Thanks."}}
    prompts = providers(monkeypatch, asr, _listen)
    rows = _one_second_observations(tmp_path, [*frames, late])
    assert len(rows) == len(asr)
    assert rows[0]["native_text"] == "Saturday. Thanks."
    assert rows[0]["status"] == "alignment_uncertain"
    assert rows[0]["heard_text"] == "" and rows[0]["label"] is None
    if interleaved:
        assert rows[1]["heard_text"] == "Hello."
        assert rows[2]["status"] == "alignment_uncertain"
    assert not any(word in "".join(prompts) for word in ["Friday", "Thanks"])


def test_late_revision_before_context_window_still_gets_observed(tmp_path, monkeypatch):
    providers(
        monkeypatch, ["Friday."] + ["Hello."] * DEFAULT_DUPLEX_HISTORY_LIMIT, _listen
    )
    user = simulator(tmp_path)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    _, state = user.get_next_chunk(state, agent("", uid="first"))
    for n in range(DEFAULT_DUPLEX_HISTORY_LIMIT):
        _, state = user.get_next_chunk(state, agent("Hello.", uid=str(n)))
    late = agent()
    late.raw_data = {"late_transcripts": {"first": "Saturday."}}
    user.get_next_chunk(state, late)
    rows = user.save_report()["anomaly_observations"]
    assert len(rows) == DEFAULT_DUPLEX_HISTORY_LIMIT + 2
    assert rows[-1]["segment_id"] == 0
    assert rows[-1]["status"] == "alignment_uncertain"
    assert rows[-1]["native_text"] == "Saturday."
    assert all(len(row["context"]) <= DEFAULT_DUPLEX_HISTORY_LIMIT for row in rows)
    assert len(rows[-1]["context"]) == 1


@pytest.mark.parametrize(
    "initial,late,asr,heard",
    [
        ("", "Saturday. Thanks.", "Friday.", ""),
        ("The price is $9", ",500.", "The price is $9", "The price is"),
        ("I can", "'t refund it.", "I can", "I"),
    ],
)
def test_late_snapshot_after_discarded_buffer_blocks_asr_substitution(
    tmp_path, monkeypatch, initial, late, asr, heard
):
    from tau2.voice.audio_native.doubao.discrete_time_adapter import (
        DiscreteTimeDoubaoAdapter,
    )
    from tau2.voice.audio_native.tick_result import buffer_excess_audio

    adapter = DiscreteTimeDoubaoAdapter(200)
    pcm = agent("").get_audio_bytes()
    tracker = UtteranceTranscript(item_id="a")
    tracker.add_transcript(initial)
    tracker.add_audio(3 * len(pcm))
    buffered = [(pcm * 3, "a")]
    prompts = providers(monkeypatch, [asr], _listen)
    user = simulator(tmp_path, interval=1)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    for tick_number in range(1, 6):
        result = TickResult(
            tick_number=tick_number,
            audio_sent_bytes=len(pcm),
            audio_sent_duration_ms=200,
            agent_audio_chunks=buffered,
        )
        if tick_number == 4:
            tracker.add_audio(2 * len(pcm))
            result.agent_audio_chunks.append((pcm * 2, "a"))
            adapter.cancel_pending_playback(result)
            assert result.truncated_audio_bytes == 2 * len(pcm)
        if tick_number == 5:
            tracker.add_transcript(late)
        buffered = buffer_excess_audio(result, len(pcm))
        result.set_proportional_transcript({"a": tracker})
        _, state = user.get_next_chunk(state, agent_from_tick(result))
    (row,) = user.save_report()["anomaly_observations"]
    assert row["native_text"] == (initial or late)
    assert row["status"] == "alignment_uncertain"
    assert row["label"] is None and row["heard_text"] == heard
    # The static backchannel example also contains "I can". Check the actual
    # decision payload for leaked words from the discarded audio.
    assert prompts
    for prompt in prompts:
        payload = prompt.splitlines()[-1]
        assert asr not in payload and late not in payload


@pytest.mark.parametrize(
    "native,partial",
    [
        ("-.5%", "5%"),
        ("-$.50", "50"),
        ("$9.5k", "$9"),
        ("5:30pm", "5"),
        ("4/5/2027", "4"),
        ("9.5kg", "9.5"),
        ("5+ years", "5"),
        ("C++", "C"),
        ("< $20", "> $20"),
        ("≥ 50%", "50%"),
    ],
)
def test_fraction_time_or_unit_requires_full_evidence(
    tmp_path, monkeypatch, native, partial
):
    sentence = f"It is {native}."
    before, complete = replay(
        tmp_path,
        monkeypatch,
        [tick(sentence), tick()],
        [f"It is {partial}", sentence],
    )
    assert before["heard_text"] == "It is"
    assert before["status"] == "alignment_uncertain" and before["label"] is None
    assert complete["heard_text"] == sentence
    assert complete["status"] == "ok"


def test_resuming_mid_amount_cannot_turn_suffix_into_another_price(
    tmp_path, monkeypatch
):
    pcm = tick().get_audio_bytes()
    quarter = len(pcm) // 4
    price = UtteranceTranscript(item_id="price")
    price.add_audio(3 * quarter)
    price.add_transcript("$9,500")
    result = TickResult(
        tick_number=1,
        audio_sent_bytes=len(pcm),
        audio_sent_duration_ms=250,
        agent_audio_chunks=[
            (pcm[:quarter], "price"),
            (pcm[quarter : 2 * quarter], "aside"),
            (pcm[2 * quarter :], "price"),
        ],
    )
    result.set_proportional_transcript({"price": price})
    frame = agent_from_tick(result)
    a, b, c = replay(tmp_path, monkeypatch, [frame], ["$9", "Hi", "500"])
    assert b["heard_text"] == "Hi"
    assert c["native_text"] == "$9,500"
    for row in (a, c):
        assert row["status"] == "alignment_uncertain"
        assert row["heard_text"] == "" and row["label"] is None


def _replay_resumed_item(tmp_path, monkeypatch, initial, continuation, asr):
    """Deliver two parts of the same item around an aside before one check."""
    prompts = providers(monkeypatch, asr, _listen)
    frames = [agent(initial, uid="a"), agent("Hello.", uid="b")]
    frames.extend(agent(delta, uid="a") for delta in continuation)
    first, middle, last = _one_second_observations(tmp_path, frames)
    assert middle["heard_text"] == "Hello."
    for row in (first, last):
        assert row["status"] == "alignment_uncertain"
        assert not row["heard_text"] and row["label"] is None
    return first, last, prompts


@pytest.mark.parametrize("delay", [0, 1])
def test_resumed_audio_brings_native_text_for_an_earlier_segment(
    tmp_path, monkeypatch, delay
):
    first, last, prompts = _replay_resumed_item(
        tmp_path,
        monkeypatch,
        "",
        [""] * delay + ["Saturday. Thanks."],
        ["Friday.", "Hello.", "Thanks."],
    )
    assert first["asr_text"] == "Friday."
    assert first["native_text"] == last["native_text"] == "Saturday. Thanks."
    assert "Friday" not in "".join(prompts)


@pytest.mark.parametrize("leading,count", [("... ", 4), (" ", 10)])
def test_leading_punctuation_cannot_license_conflicting_asr(
    tmp_path, monkeypatch, leading, count
):
    frames = _adapter_frames([(leading + "Saturday.", count)])
    (row,) = replay(tmp_path, monkeypatch, frames, ["Friday."])
    assert row["native_text"] == leading
    assert row["status"] == "alignment_uncertain"
    assert row["heard_text"] == "" and row["label"] is None


@pytest.mark.parametrize("suffix", [[",500"], [",", "500"]])
def test_late_amount_continuation_invalidates_both_halves(
    tmp_path, monkeypatch, suffix
):
    _, last, prompts = _replay_resumed_item(
        tmp_path, monkeypatch, "$9", suffix, ["$9", "Hello.", "500"]
    )
    assert last["native_text"] == "$9,500"
    for prompt in prompts:
        payload = json.loads(prompt.splitlines()[-1])
        assert "$9" not in str(payload) and "500" not in str(payload)


@pytest.mark.parametrize("middle,end", [("", ",500."), (",", "500."), (",5", "00.")])
def test_price_across_multiple_resumptions(tmp_path, monkeypatch, middle, end):
    providers(monkeypatch, ["It costs $9", "Hi", "5", "Hello", "500"], _listen)
    rows = _one_second_observations(
        tmp_path,
        [
            agent("It costs $9", uid="a"),
            agent("Hi", uid="b"),
            agent(middle, uid="a"),
            agent("Hello", uid="c"),
            agent(end, uid="a"),
        ],
    )
    assert [r["heard_text"] for r in rows] == ["It costs", "Hi", "", "Hello", ""]
    assert all(r["status"] == "alignment_uncertain" for r in rows[::2])
    assert rows[-1]["native_text"] == "It costs $9,500."


@pytest.mark.parametrize(
    "prefix,word,tail", [("It costs ", "$9", ",500."), ("I ", "can", "'t.")]
)
def test_late_item_snapshot_retracts_an_incomplete_resumed_word(
    tmp_path, monkeypatch, prefix, word, tail
):
    late = tick(value=0, uid=None)
    late.raw_data = {"late_transcripts": {"reply": prefix + word + tail}}
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick(prefix), tick("Hi", uid="b"), tick(word), late],
        [prefix.strip(), "Hi", word],
    )
    before, after = rows[-2:]
    assert before["heard_text"] == word
    assert after["segment_id"] == before["segment_id"]
    assert after["status"] == "alignment_uncertain"
    assert after["heard_text"] == "" and after["label"] is None
    assert after["native_text"] == word


def test_empty_resumed_delta_revises_a_previous_run(tmp_path, monkeypatch):
    first, resumed = _adapter_frames([("$9", 1), (",500", 9)])
    rows = replay(
        tmp_path,
        monkeypatch,
        [first, tick("Hi", uid="b"), resumed],
        ["$9", "Hi", "500"],
    )
    assert rows[0]["heard_text"] == "$9"
    assert rows[-2]["segment_id"] == rows[0]["segment_id"]
    for row in rows[-2:]:
        assert row["status"] == "alignment_uncertain"
        assert row["heard_text"] == "" and row["label"] is None


@pytest.mark.parametrize("delta,cut", [("", 2), (",500", 0)])
def test_silent_update_for_a_resumed_item_retracts_partial_amount(
    tmp_path, monkeypatch, delta, cut
):
    providers(monkeypatch, ["It costs", "Hello", "$9", "Thanks"], _listen)
    silent = agent(delta, uid="a", value=0)
    silent.raw_data = {"incomplete_transcript_chars": cut}
    rows = _one_second_observations(
        tmp_path,
        [
            agent("It costs ", uid="a"),
            agent("Hello", uid="b"),
            agent("$9", uid="a"),
            agent("Thanks", uid="c"),
            silent,
        ],
    )
    assert [row["heard_text"] for row in rows] == ["It costs", "Hello", "", "Thanks"]
    assert rows[2]["status"] == "alignment_uncertain"
    assert rows[2]["label"] is None


def _reply_tick(index: int, pcm: bytes) -> TickResult:
    """Build a 250 ms reply tick with the playback clock used for truncation."""
    return TickResult(
        tick_number=index,
        audio_sent_bytes=len(pcm),
        audio_sent_duration_ms=250,
        bytes_per_second=4 * len(pcm),
        bytes_per_tick=len(pcm),
        silence_byte=b"\x00",
        agent_audio_chunks=[(pcm, "reply")],
    )


@pytest.mark.parametrize("played_ms", [0, 100, 250])
def test_clock_cut_excludes_a_cancelled_date(tmp_path, monkeypatch, played_ms):
    from tau2.voice.audio_native.tick_result import buffer_excess_audio

    tracker = UtteranceTranscript(item_id="reply")
    pcm = tick().get_audio_bytes()
    frames = []
    for index, delta in enumerate(["Booked for", " Friday."], 1):
        tracker.add_audio(len(pcm))
        tracker.add_transcript(delta)
        result = _reply_tick(index, pcm)
        if index == 2:
            result.truncate_agent_audio("reply", 250 + played_ms, 250, len(pcm))
        buffer_excess_audio(result, len(pcm))
        result.set_proportional_transcript({"reply": tracker})
        frames.append(agent_from_tick(result))

    # ASR already guesses Friday before the second tick. Only the fully
    # delivered date can confirm it, even if the entire text was received.
    rows = replay(tmp_path, monkeypatch, frames, ["Booked for Friday."] * 2)
    assert rows[0]["heard_text"] == "Booked for"
    if played_ms == 250:
        assert rows[-1]["label"] == "Incorrect"
    else:
        assert all(row["heard_text"] == "Booked for" for row in rows)
        assert all(row["label"] is None for row in rows)


@pytest.mark.parametrize("cancel", [True, False])
def test_silent_proportional_progress_cannot_confirm_an_asr_guess(
    tmp_path, monkeypatch, cancel
):
    pcm = tick().get_audio_bytes()
    tracker = UtteranceTranscript(item_id="reply")
    tracker.add_audio(3 * len(pcm))
    tracker.add_transcript("Booked for Friday at noon.")
    frames = []
    for index, data in enumerate([pcm, bytes(len(pcm)), pcm], 1):
        result = _reply_tick(index, data)
        if index == 3 and cancel:
            result.truncate_agent_audio("reply", 500, 500, len(pcm))
        result.set_proportional_transcript({"reply": tracker})
        frames.append(agent_from_tick(result))
    rows = replay(tmp_path, monkeypatch, frames, ["Booked for Friday."] * 2)
    early = [r for r in rows if r["detection_seconds"] < 0.75 or cancel]
    assert all("Friday" not in r["heard_text"] and not r["label"] for r in early)
    if not cancel:
        assert rows[-1]["label"] == "Incorrect"
        assert rows[-1]["evidence_seconds"] == 0.75
