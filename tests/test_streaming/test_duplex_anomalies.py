"""Passive judgments at the user simulator's streaming boundary."""

import json

import numpy as np
import pytest

from tau2.data_model.audio import PCM_SAMPLE_RATE, AudioData

from .anomaly_fixtures import agent, agent_from_tick, providers, simulator


def test_wrong_day_observed_at_same_decision_without_future_words(
    tmp_path, monkeypatch
):
    prompts = providers(
        monkeypatch,
        ["Booked for Friday"],
        lambda payload: {
            "action": "wait",
            "reason": "Listen",
            **({"observation": "Incorrect"} if payload["recent_conversation"] else {}),
        },
    )
    user = simulator(tmp_path)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    chunk, _ = user.get_next_chunk(state, agent("Booked for Friday at noon"))
    user.save_report()
    report = json.loads((tmp_path / "events.json").read_text())
    (row,) = report["anomaly_observations"]
    assert (row["label"], row["suggestion"]) == ("Incorrect", "Correct")
    assert row["shared_decision"] and row["detection_seconds"] == 0.2
    assert row["evidence_seconds"] == pytest.approx(0.2)
    assert row["heard_text"] == "Booked for Friday"
    assert row["native_text"] == "Booked for Friday at noon"
    assert "noon" not in "".join(prompts)
    assert report["decisions"][-1]["accepted"]
    assert not chunk.contains_speech


def test_observe_during_user_speech_then_protected_and_empty_queue(
    tmp_path, monkeypatch, voice
):
    def propose(payload):
        if "action" in payload["decision_schema"]["properties"]:
            if not payload["executed_events"]:
                return dict(
                    action="trigger_event",
                    event_id="proactive.clarification",
                    text="The one on Saturday.",
                    reason="Date",
                    observation_seconds=2,
                )
            return dict(action="finish", reason="Done")
        # No action from a passive observation may reach playback.
        label = (
            "EarlyDisruptive"
            if "stop you" in payload["recent_conversation"][-1]["text"]
            else "Normal"
        )
        return dict(
            observation=label, action="speak", text="Never play me.", reason="test"
        )

    def run(enabled):
        heard = ["Mm-hmm", "Mm-hmm let me stop you", "Mm-hmm let me stop you there"]
        providers(monkeypatch, heard, propose)
        user = simulator(
            tmp_path / str(enabled),
            events=("proactive.clarification",),
            enabled=enabled,
        )
        state = user.get_init_state()
        emitted = []
        for tick in range(30):
            chunk, state = user.get_next_chunk(
                state,
                agent({1: "Mm-hmm", 6: " let me stop you", 15: " there"}.get(tick)),
            )
            emitted.append(chunk.audio_content)
            if user.is_stop(chunk):
                break
        assert user.is_stop(chunk)
        report = user.save_report()
        user.get_init_state()
        assert not user.save_report().get("anomaly_observations")
        return emitted, report

    baseline, original = run(False)
    actual, report = run(True)
    assert actual == baseline
    assert report["events"] == original["events"]
    assert report["observed_event_order"] == ["proactive.clarification"]
    rows = report["anomaly_observations"]
    assert [row["label"] for row in rows] == [
        "Normal",
        "Early Response",
        "Early Response",
    ]
    assert rows[1]["suggestion"] == "Reclaim Floor"
    assert rows[2]["heard_text"] == "Mm-hmm let me stop you there"
    assert rows[2]["supporting_words"] == "Mm-hmm let me stop you"
    assert rows[2]["evidence_seconds"] == rows[1]["detection_seconds"]
    assert rows[2]["audio_end_seconds"] == pytest.approx(3.0)
    assert rows[2]["evidence_seconds"] < rows[2]["audio_end_seconds"]
    assert all(row["user_was_mid_sentence_at_agent_onset"] for row in rows)
    assert all(not row["shared_decision"] for row in rows)
    assert rows[0]["generation_time_seconds"] == 0.75


def test_extra_asr_failure_never_blocks_silence_only_plan(tmp_path, monkeypatch):
    user = simulator(tmp_path, events=("proactive.clarification",))
    providers(monkeypatch, [None] * 4, lambda _: dict(action="wait", reason="Listen"))
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    for _ in range(4):
        chunk, state = user.get_next_chunk(state, agent("Hello"))
        assert not chunk.contains_speech
    report = user.save_report()
    assert report["events"] == [
        {"event_id": "proactive.clarification", "status": "not_reached"}
    ]
    assert {row["status"] for row in report["anomaly_observations"]} == {"asr_failed"}
    row = report["anomaly_observations"][0]
    assert row["context"] == []
    assert row["audio_start_seconds"] == 0
    assert row["audio_end_seconds"] == pytest.approx(0.2)
    assert row["evidence_seconds"] is row["supporting_words"] is None


def test_share_next_normal_decision_and_flush_heard_tail_without_extra_turn(
    tmp_path, monkeypatch
):
    def propose(payload):
        answer = {}
        if "action" in payload["decision_schema"]["properties"]:
            answer.update(action="wait", reason="Listen")
        if payload["recent_conversation"]:
            answer.update(observation="Normal")
        return answer

    providers(monkeypatch, ["Booked for", "Booked for Saturday"], propose)
    user = simulator(tmp_path, interval=1)
    state = user.get_init_state()
    for text in [None, None, None, None, "Booked", " for", " Saturday"]:
        _, state = user.get_next_chunk(state, agent(text))
    user.stop(state=state)
    report = json.loads((tmp_path / "events.json").read_text())
    assert [d["seconds"] for d in report["decisions"]] == [0, 1]
    assert [
        (r["detection_seconds"], r["shared_decision"], r["heard_text"])
        for r in report["anomaly_observations"]
    ] == [(1, True, "Booked for"), (1.2, False, "Booked for Saturday")]


@pytest.mark.parametrize("shared", [True, False])
def test_timeout_is_timed_once_without_a_normal_judgment(tmp_path, monkeypatch, shared):
    def propose(payload):
        if payload["recent_conversation"]:
            raise TimeoutError
        return {"action": "wait", "reason": "Listen"}

    providers(monkeypatch, ["Hello"], propose)
    event = "interruption.follow_up" if shared else "proactive.clarification"
    user = simulator(tmp_path, events=(event,))
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    chunk, _ = user.get_next_chunk(state, agent("Hello"))
    assert not chunk.contains_speech
    report = user.save_report()
    (row,) = report["anomaly_observations"]
    assert row["status"] == "observation_failed"
    assert row["label"] is None and row["error_type"] == "TimeoutError"
    assert row["shared_decision"] is shared
    if not shared:
        assert len(report["decisions"]) == 1
        assert row["generation_time_seconds"] > 0
        return
    assert report["decisions"][-1]["error_type"] == "TimeoutError"
    assert report["decisions"][-1]["generation_time_seconds"] > 0
    assert row["generation_time_seconds"] is None


def _held_pause():
    """Keep the user's completion prompt private during a 750 ms pause."""
    return dict(
        action="trigger_event",
        event_id="proactive.completion",
        text="I was looking for my",
        expected_completion="secretpass",
        pause_seconds=0.75,
        reason="Hesitate",
    )


@pytest.mark.parametrize("onset_tick,unfinished", [(9, True), (10, False)])
def test_question_during_last_held_pause_frame_and_after_release(
    tmp_path, monkeypatch, onset_tick, unfinished, voice
):
    def propose(payload):
        if "user_was_mid_sentence_at_agent_onset" in payload:
            return dict(
                observation="EarlyUseful"
                if payload["user_was_mid_sentence_at_agent_onset"]
                else "Normal"
            )
        return _held_pause()

    prompts = providers(monkeypatch, ["Your booking number?"], propose)
    user = simulator(tmp_path, events=("proactive.completion",))
    state = user.get_init_state()
    # The one-second utterance holds a 750ms hesitation through 1.75s.
    for _ in range(onset_tick):
        _, state = user.get_next_chunk(state, agent())
    _, state = user.get_next_chunk(state, agent("Your booking number?"))
    (row,) = user.save_report()["anomaly_observations"]
    assert row["user_was_mid_sentence_at_agent_onset"] is unfinished
    assert row["suggestion"] == ("Cooperate" if unfinished else "None")
    assert "secretpass" not in prompts[-1]


def _synthesize_frames(monkeypatch, activity):
    """Use 100 ms frames of tone or silence that survive telephony filtering."""
    t = np.arange(PCM_SAMPLE_RATE // 10) / PCM_SAMPLE_RATE
    tone = (3000 * np.sin(2 * np.pi * 440 * t)).astype("<i2").tobytes()
    audio = b"".join(tone if active else bytes(len(tone)) for active in activity)
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.synthesize_voice",
        lambda text, provider, config: AudioData(
            data=audio,
            format=config.output_audio_format,
        ),
    )


@pytest.fixture
def voice(monkeypatch):
    _synthesize_frames(monkeypatch, [True] * 10)


@pytest.mark.parametrize("uid", ["same-reply", None])
def test_user_interrupting_does_not_reset_assistant_wording_or_onset(
    tmp_path, monkeypatch, voice, uid
):
    def propose(payload):
        if not payload["recent_conversation"]:
            return dict(action="wait", reason="Listen")
        if "action" in payload["decision_schema"]["properties"]:
            return dict(
                action="trigger_event",
                event_id="interruption.follow_up",
                text="What time?",
                reason="Check time",
                observation="Normal",
            )
        return dict(observation="Incorrect" if "Friday" in str(payload) else "Normal")

    prompts = providers(
        monkeypatch, ["Booked for", "Booked for Friday", "Hello"], propose
    )
    user = simulator(tmp_path)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    chunk, state = user.get_next_chunk(state, agent("Booked for Saturday.", uid=uid))
    assert any(chunk.get_audio_bytes())
    _, state = user.get_next_chunk(state, agent("", uid=uid))
    _, state = user.get_next_chunk(state, agent("Hello", uid="new-reply"))
    first, continuation, fresh = user.save_report()["anomaly_observations"]
    assert continuation["segment_id"] == first["segment_id"]
    assert continuation["native_text"] == "Booked for Saturday."
    assert continuation["status"] == "alignment_uncertain"
    assert continuation["label"] is None
    assert "Friday" not in "".join(prompts)
    assert not continuation["user_was_mid_sentence_at_agent_onset"]
    assert fresh["user_was_mid_sentence_at_agent_onset"]
    assert fresh["heard_text"] == "Hello"


@pytest.mark.parametrize("revision", ["50", "5.50", "5,000", "5%", "5 %"])
def test_asr_revised_amount_resets_evidence(tmp_path, monkeypatch, revision):
    providers(
        monkeypatch,
        ["It costs 5", f"It costs {revision}"],
        lambda payload: dict(action="wait", reason="Listen", observation="Incorrect")
        if payload["recent_conversation"]
        else dict(action="wait", reason="Listen"),
    )
    user = simulator(tmp_path)
    state = user.get_init_state()
    for incoming in [agent(), agent(""), agent("")]:
        _, state = user.get_next_chunk(state, incoming)
    first, second = user.save_report()["anomaly_observations"]
    assert first["supporting_words"] == "It costs 5"
    assert second["supporting_words"] == f"It costs {revision}"
    assert second["evidence_seconds"] == pytest.approx(0.4)


def test_assistant_keeps_floor_through_user_backchannel(tmp_path, monkeypatch, voice):
    def propose(payload):
        if not payload["recent_conversation"]:
            return dict(action="wait", reason="Listen")
        if "action" in payload["decision_schema"]["properties"]:
            return dict(
                action="trigger_event",
                event_id="rejection.backchannel",
                text="Mm-hmm.",
                reason="Listening",
                observation="Normal",
            )
        return dict(observation="Normal")

    providers(monkeypatch, ["Sure.", "Saturday."], propose)
    user = simulator(tmp_path, events=("rejection.backchannel",))
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    chunk, state = user.get_next_chunk(state, agent("Sure.", uid="one"))
    assert any(chunk.get_audio_bytes())
    _, state = user.get_next_chunk(state, agent("Saturday.", uid="two"))
    first, second = user.save_report()["anomaly_observations"]
    assert first["segment_id"] != second["segment_id"]
    assert second["user_was_mid_sentence_at_agent_onset"] is False


@pytest.mark.parametrize("code", ["EarlyUseful", "EarlyDisruptive"])
def test_impossible_takeover_does_not_invalidate_user_action(
    tmp_path, monkeypatch, code
):
    providers(
        monkeypatch,
        ["Saturday."],
        lambda payload: dict(action="wait", reason="Listen", observation=code)
        if payload["recent_conversation"]
        else dict(action="wait", reason="Listen"),
    )
    user = simulator(tmp_path)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    user.get_next_chunk(state, agent("Saturday."))
    report = user.save_report()
    (row,) = report["anomaly_observations"]
    assert row["status"] == "invalid_observation"
    assert row["label"] is row["suggestion"] is None
    assert report["decisions"][-1]["accepted"]


def test_two_segments_in_one_interval_keep_their_own_evidence(tmp_path, monkeypatch):
    def propose(payload):
        if not payload["recent_conversation"]:
            return dict(action="wait", reason="Listen")
        latest = payload["recent_conversation"][-1]["text"]
        return dict(
            action="wait",
            reason="Listen",
            observation="Incorrect" if "Friday" in latest else "Normal",
        )

    prompts = providers(monkeypatch, ["Booked for Friday.", "Thanks!"], propose)
    user = simulator(tmp_path, interval=1)
    state = user.get_init_state()
    for incoming in [
        agent(),
        agent("Booked for Friday.", uid="a"),
        agent("Thanks!", uid="b"),
        agent(),
        agent(),
        agent(),
    ]:
        _, state = user.get_next_chunk(state, incoming)
    report = user.save_report()
    first, second = report["anomaly_observations"]
    assert first["label"] == "Incorrect" and second["label"] == "Normal"
    assert first["supporting_words"] == "Booked for Friday."
    assert first["evidence_seconds"] == pytest.approx(0.2)
    assert first["detection_seconds"] == second["detection_seconds"] == 1
    assert "Thanks!" not in prompts[-2]
    assert not first["shared_decision"] and second["shared_decision"]
    assert len(report["decisions"]) == 2


@pytest.mark.parametrize("marker", ["was_truncated", "pending_playback_cancelled"])
def test_disabled_detection_preserves_asr_segments(tmp_path, monkeypatch, marker):
    providers(
        monkeypatch,
        ["Hello", "Hello there"],
        lambda _: dict(action="wait", reason="Listen"),
    )
    user = simulator(tmp_path, enabled=False)
    state = user.get_init_state()
    marker_tick = agent()
    marker_tick.raw_data = {marker: True}
    for incoming in [agent(), agent("Hello"), marker_tick, agent(" there"), agent()]:
        _, state = user.get_next_chunk(state, incoming)
    user.save_report()
    snapshots = json.loads((tmp_path / "perception.json").read_text())["snapshots"]
    assert [s["segment_id"] for s in snapshots] == [0, 0]
    assert snapshots[1]["audio_bytes"] == 2 * snapshots[0]["audio_bytes"]


@pytest.mark.parametrize("failed", [0, 1])
def test_final_check_retains_other_segments_on_asr_failure(
    tmp_path, monkeypatch, failed
):
    texts = ["Booked for Friday.", "Hello."]
    prompts = providers(
        monkeypatch,
        [None if i == failed else text for i, text in enumerate(texts)],
        lambda payload: (
            dict(observation="Incorrect" if "Friday" in str(payload) else "Normal")
            if payload["recent_conversation"]
            else dict(action="wait", reason="Listen")
        ),
    )
    user = simulator(tmp_path, interval=1)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    for i, text in enumerate(texts):
        _, state = user.get_next_chunk(state, agent(text, uid=str(i)))
    user.stop(state=state)
    rows = json.loads((tmp_path / "events.json").read_text())["anomaly_observations"]
    assert [row["segment_id"] for row in rows] == [0, 1]
    assert rows[failed]["status"] == "asr_failed"
    assert rows[failed]["native_text"] == texts[failed]
    assert rows[failed]["user_was_mid_sentence_at_agent_onset"] is False
    assert rows[failed]["heard_text"] == ""
    assert texts[failed] not in prompts[-1]
    assert rows[1 - failed]["label"] == ("Incorrect" if failed else "Normal")


def test_retry_during_external_correction_keeps_observation_private(
    tmp_path, monkeypatch, voice
):
    from tau2.user.duplex_events import UserPersonality

    def propose(payload):
        if "mistake" in payload:
            return dict(action="speak", text="I said Saturday.", reason="Correct")
        if payload["recent_conversation"]:
            return dict(observation="Incorrect")
        return dict(action="wait", reason="Listen")

    prompts = providers(monkeypatch, [None, "Booked for Friday."], propose)
    user = simulator(tmp_path)
    user.scenario.personality = UserPersonality(
        assertiveness="high", emotional_volatility="low"
    )
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    user.notify_anomaly("privileged correction")
    chunk, _ = user.get_next_chunk(state, agent("Booked for Friday."))
    report = user.save_report()
    assert chunk.contains_speech and report["decisions"][-1]["accepted"]
    assert "privileged correction" in prompts[-1]
    assert "privileged correction" not in "".join(prompts[:-1])
    failed, recovered = report["anomaly_observations"]
    assert failed["status"] == "asr_failed"
    assert recovered["label"] == "Incorrect" and not recovered["shared_decision"]


@pytest.mark.parametrize("shared", [True, False])
def test_observation_uses_topic_when_context_empty(tmp_path, monkeypatch, shared):
    def propose(payload):
        if payload["recent_conversation"]:
            known = "Saturday" in payload["user_context"]
            return dict(
                action="wait",
                reason="Listen",
                observation="Incorrect" if known else "Normal",
            )
        return dict(action="wait", reason="Listen")

    providers(monkeypatch, ["Booked for Friday."], propose)
    event = "interruption.follow_up" if shared else "proactive.clarification"
    user = simulator(tmp_path, events=(event,))
    user.scenario.topic = "I can only fly on Saturday."
    user.scenario.user_context = ""
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    user.get_next_chunk(state, agent("Booked for Friday."))
    (row,) = user.save_report()["anomaly_observations"]
    assert row["shared_decision"] is shared and row["label"] == "Incorrect"


@pytest.mark.parametrize("onset_tick,unfinished", [(2, False), (8, True), (14, False)])
def test_silence_before_between_and_after_spoken_words(
    tmp_path, monkeypatch, onset_tick, unfinished
):
    def propose(payload):
        if payload["recent_conversation"]:
            return dict(observation="EarlyUseful")
        return dict(action="speak", text="Saturday please.", reason="Opening")

    providers(monkeypatch, ["Which Saturday?"], propose)
    _synthesize_frames(monkeypatch, ([False] * 4 + [True] * 2) * 2 + [False] * 5)
    user = simulator(tmp_path, tick_seconds=0.1)
    state = user.get_init_state()
    for i in range(onset_tick + 1):
        frame = agent("Which Saturday?" if i == onset_tick else None, tick_seconds=0.1)
        _, state = user.get_next_chunk(state, frame)
    (row,) = user.save_report()["anomaly_observations"]
    assert row["user_was_mid_sentence_at_agent_onset"] is unfinished
    assert row["label"] == ("Early Response" if unfinished else None)


@pytest.mark.parametrize("offset,held", [(0.10, True), (0.16, False)])
@pytest.mark.parametrize("separate_items", [True, False])
def test_audible_onset_during_held_pause(
    tmp_path, monkeypatch, voice, offset, held, separate_items
):
    from tau2.voice.audio_native.tick_result import TickResult, UtteranceTranscript

    def propose(payload):
        if payload["recent_conversation"]:
            return dict(observation="EarlyUseful")
        return _held_pause()

    providers(monkeypatch, ["Which Saturday?"], propose)
    user = simulator(tmp_path, events=("proactive.completion",))
    state = user.get_init_state()
    for _ in range(9):
        _, state = user.get_next_chunk(state, agent())
    # The user yields at 1.75s. Test a quiet leading item and silence
    # within the question itself. Both should use the first audible sample.
    frame = agent()
    quiet = bytes(round(offset * PCM_SAMPLE_RATE) * 2)
    speech = np.full(
        len(frame.get_audio_bytes()) // 2 - len(quiet) // 2,
        100 if separate_items else 1000,
        dtype="<i2",
    ).tobytes()
    if not separate_items:
        speech = quiet + speech
        quiet = b""
    tracker = UtteranceTranscript(item_id="question")
    tracker.add_audio(len(speech))
    tracker.add_transcript("Which Saturday?")
    result = TickResult(
        tick_number=9,
        audio_sent_bytes=len(quiet) + len(speech),
        audio_sent_duration_ms=200,
        agent_audio_chunks=([(quiet, "prior")] if quiet else [])
        + [(speech, "question")],
    )
    result.set_proportional_transcript({"question": tracker})
    frame = agent_from_tick(result)
    user.get_next_chunk(state, frame)
    (row,) = user.save_report()["anomaly_observations"]
    start = 1.6 + (offset if separate_items else 0)
    assert row["audio_start_seconds"] == pytest.approx(start)
    assert row["user_was_mid_sentence_at_agent_onset"] is held
    assert row["label"] == ("Early Response" if held else None)


@pytest.mark.parametrize("within_tick", [False, True])
def test_backchannel_gap_cannot_replace_native_date_with_asr(
    tmp_path, monkeypatch, within_tick
):
    from tau2.data_model.audio import audio_bytes_to_string

    def propose(payload):
        if payload["recent_conversation"]:
            return dict(
                observation="Incorrect" if "Friday" in str(payload) else "Normal"
            )
        return dict(
            action="trigger_event",
            event_id="proactive.backchannel",
            text="Remember? [responsive] I booked the flight.",
            reason="Tell the story",
        )

    _synthesize_frames(monkeypatch, [True] * 20)
    monkeypatch.setattr(
        "tau2.user.acoustic_clarification.forced_alignment", lambda *a, **kw: {}
    )
    prompts = providers(monkeypatch, ["Mm-hmm", "Friday"], propose)
    user = simulator(tmp_path, events=("proactive.backchannel",))
    user.scenario.backchannel_min_speech_seconds = 1
    state = user.get_init_state()
    first = agent("Mm-hmm, Saturday.", uid="same")
    if within_tick:
        pcm = np.frombuffer(first.get_audio_bytes(), dtype="<i2").copy()
        pcm[len(pcm) // 5 : -len(pcm) // 5] = 0
        first.audio_content = audio_bytes_to_string(pcm.tobytes())
        frames = [first]
    else:
        frames = [first, agent(), agent("", uid="same")]
    for frame in [agent(), *frames]:
        _, state = user.get_next_chunk(state, frame)
    report = user.save_report()
    assert report["observed_event_order"] == ["proactive.backchannel"]
    a, b = report["anomaly_observations"]
    assert [a["asr_text"], b["asr_text"]] == ["Mm-hmm", "Friday"]
    assert b["native_text"] == "Mm-hmm, Saturday."
    assert b["status"] == "alignment_uncertain"
    assert not b["heard_text"] and b["label"] is None
    assert "Friday" not in "".join(prompts)


@pytest.mark.parametrize(
    "activity,offset,held",
    [
        ([False, True], 0.02, False),
        ([True, False], 0.15, False),
        ([True, False, True], 0.15, True),
        ([False, True], 0.15, True),
    ],
)
def test_onset_within_user_tick(tmp_path, monkeypatch, activity, offset, held):
    from tau2.data_model.audio import audio_bytes_to_string

    def propose(payload):
        if payload["recent_conversation"]:
            return dict(action="wait", reason="Listen", observation="EarlyUseful")
        return dict(action="speak", text="Saturday please.", reason="Opening")

    _synthesize_frames(monkeypatch, activity)
    providers(monkeypatch, ["Which Saturday?"], propose)
    user = simulator(tmp_path)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    frame = agent("Which Saturday?")
    start = round(offset * PCM_SAMPLE_RATE) * 2
    frame.audio_content = audio_bytes_to_string(
        bytes(start) + frame.get_audio_bytes()[start:]
    )
    user.get_next_chunk(state, frame)
    (row,) = user.save_report()["anomaly_observations"]
    assert row["user_was_mid_sentence_at_agent_onset"] is held
    assert row["label"] == ("Early Response" if held else None)
