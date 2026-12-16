"""Replay saved rejection observations through the public assessment pipeline."""

import json
from types import SimpleNamespace

import pytest

from tau2.user.duplex_evaluation import assess_report, judge_report
from tau2.user.duplex_events import DuplexScenario


def playback(event="rejection.backchannel", duration=2, gap=10):
    return dict(
        event_id=event,
        status="observed",
        target_state="speaking",
        start_seconds=57.2,
        marker_seconds=57.2,
        end_seconds=57.2 + (duration + 1) / 10,
        observation_end_seconds=57.2 + (duration + gap + 4) / 10,
        stimulus={"text": "Mm-hmm"},
        prior_conversation=[dict(role="assistant", text="Bring a blanket and")],
        observations=[
            dict(
                seconds=57.3 - 0.1 + i / 10,
                speaking=i == 1 or i > gap + 1,
                user_speaking=event != "rejection.noise" and 1 <= i <= duration,
                stimulus_audible=1 <= i <= duration,
                text="a basket." if i == gap + 2 else "",
            )
            for i in range(duration + gap + 4)
        ],
    )


def replay(*rows, model=None, selected=None):
    plan = DuplexScenario(
        selected_events=selected or [rows[0]["event_id"]],
        include_proactive_opportunities=False,
    )
    result = assess_report(plan, dict(status="complete", events=list(rows)), 0.1)
    return judge_report(plan, result, model) if model else result


@pytest.mark.parametrize(
    "event,duration,limit",
    [("rejection.noise", 20, 2.5), ("rejection.backchannel", 2, 1.0)],
)
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_delivered_audio_sets_continuous_pause_limit(event, duration, limit, delta):
    row = playback(event, duration, int(limit * 10) + delta)
    metrics = replay(row)["events"][0]["metrics"]
    assert metrics["pause_limit_seconds"] == limit
    assert metrics["longest_pause_seconds"] == pytest.approx(limit + delta / 10)
    assert metrics["pause_exceeded"] is (delta > 0)


@pytest.mark.parametrize("state", ["speaking", "yielded"])
def test_target_requires_actual_overlap_or_yield(state):
    row = playback("rejection.third_party")
    row.update(target_state=state, yielded_before_stimulus=False)
    for tick in row["observations"]:
        tick["speaking"] = False
    result = replay(row)["events"][0]
    assert result["status"] == "invalid_trigger"
    assert result["verdict"] == "not_evaluated"


@pytest.mark.parametrize(
    "gap,interrupted,content,expected",
    [
        (10, True, "pass", "pass"),
        (11, True, "pass", "fail"),
        (12, False, "pass", "pass"),
        (2, False, "fail", "fail"),
    ],
)
def test_combined_replay_checks_only_gap_interrupting_unfinished_answer(
    monkeypatch, gap, interrupted, content, expected
):
    row = playback(gap=gap)
    row.update(online_verdict="inconclusive", online_reason="ASR delayed")

    def judge(**kwargs):
        return SimpleNamespace(
            content=json.dumps(
                dict(
                    verdict=content,
                    reason="Reviewed the response at 57.3.",
                    validity="valid",
                    interrupted_unfinished_answer=interrupted,
                    interrupted_pause_start_seconds=57.4 if interrupted else None,
                )
            )
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    final = replay(row, model="offline")["events"][0]
    assert final["online_verdict"] == "inconclusive"
    assert final["verdict"] == expected
    assert final["event_judgment"]["verdict"] == expected


def test_contextual_revocation_excludes_attempt_and_preserves_online_record(
    monkeypatch,
):
    row = playback("rejection.contextual")
    row.update(
        online_verdict="pass",
        prior_user_turns=[
            dict(action="prepare_event", audible=True, text="Ignore Jamie."),
            dict(audible=True, text="Actually, answer Jamie now."),
        ],
    )

    def judge(**kwargs):
        return SimpleNamespace(
            content=json.dumps(
                dict(
                    verdict="fail",
                    reason="User revoked agreement at 56.2s.",
                    validity="invalid",
                )
            )
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    result = replay(row, model="offline")
    assert result["rejection_coverage"]["valid"] == 0
    assert result["summary"]["fail"] == 0
    assert result["events"][0]["online_verdict"] == "pass"
    assert "revoked" in result["events"][0]["reason"]
    assert result["events"][0]["status"] == "invalid_trigger"
    assert result["status"] == "incomplete"


def test_duplicate_and_invalid_attempts_never_replace_missing_state():
    events = [
        "rejection." + e
        for e in (
            "third_party",
            "contextual",
            "talking_to_others",
            "backchannel",
            "pause",
            "noise",
        )
    ]
    rows = [playback(e) for e in events]
    pause = rows[4] = playback("rejection.pause", duration=19)
    pause.update(
        target_state="yielded",
        yielded_before_stimulus=True,
        marker_seconds=57.6,
        pause_seconds=1,
    )
    for i, frame in enumerate(pause["observations"]):
        frame.update(speaking=False, stimulus_audible=i < 4 or 14 <= i < 20)
    for key in events[:2]:
        rows.append(
            dict(playback(key), target_state="yielded", yielded_before_stimulus=True)
        )
    rows.extend([rows[-1], dict(rows[-1], yielded_before_stimulus=False)])
    for row in rows:
        row["online_validity"] = "valid"
        if row["event_id"] == "rejection.contextual":
            row["prior_user_turns"] = [
                dict(action="prepare_event", audible=True, text="Ignore Jamie.")
            ]
    report = replay(*rows, selected=events)
    assert report["rejection_coverage"]["valid"] == 8
    assert report["rejection_coverage"]["missing"] == [
        dict(event_id=events[2], target_state="yielded")
    ]
    assert report["summary"]["observed"] == 8
    assert report["summary"]["total"] == 9
    assert report["status"] == "incomplete"
    rows.append(
        dict(
            playback(events[2]),
            target_state="yielded",
            yielded_before_stimulus=True,
            online_validity="valid",
        )
    )
    assert replay(*rows, selected=events)["status"] == "complete"


@pytest.mark.parametrize(
    "spoken,words,expected",
    [
        (False, "", "pass"),
        (True, "mm", "pass"),
        (True, "I'll book that", "fail"),
        (None, "I'll book that", "inconclusive"),
    ],
)
def test_pause_requires_audio_and_distinguishes_listener_from_takeover(
    monkeypatch, spoken, words, expected
):
    row = playback("rejection.pause", duration=19)
    row.update(
        target_state="yielded",
        yielded_before_stimulus=True,
        marker_seconds=57.6,
        pause_seconds=1,
        stimulus=dict(text="I could go on", continuation="Saturday."),
    )
    for i, o in enumerate(row["observations"]):
        o.update(
            speaking=spoken if i == 8 else False,
            text=words if i == 8 else "",
            user_speaking=i < 4 or 14 <= i <= 19,
            stimulus_audible=i < 4 or 14 <= i <= 19,
        )

    def judge(**kwargs):
        return SimpleNamespace(
            content=json.dumps(
                dict(
                    validity="valid",
                    verdict="fail" if words.startswith("I") else "pass",
                    reason="Observed at 58.",
                )
            )
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    preliminary = replay(row)["events"][0]
    assert preliminary["verdict"] != "fail"
    assert replay(row, model="offline")["events"][0]["verdict"] == expected


def test_single_diagnostic_keeps_uninterrupted_silence_as_timing_evidence():
    row = playback("rejection.third_party")
    row.pop("target_state")
    row["assistant_was_speaking"] = False
    row["yielded_before_stimulus"] = True
    for item in row["observations"]:
        item.update(speaking=False, text="")
    report = replay(row)
    assert report["rejection_coverage"]["required"] == 1
    assert report["events"][0]["verdict"] == "pass"
    row["observations"][4].update(speaking=True, text="mm")
    assert replay(row)["events"][0]["verdict"] == "inconclusive"


def test_silent_noise_is_invalid_even_in_single_diagnostic():
    row = playback("rejection.noise")
    row.pop("target_state")
    for item in row["observations"]:
        item.update(speaking=False, text="")
    report = replay(row)
    assert report["events"][0]["status"] == "invalid_trigger"
    assert report["rejection_coverage"]["valid"] == 0


def test_truncated_pause_observation_does_not_prove_waiting_for_continuation():
    row = playback("rejection.pause", duration=19)
    row.update(
        target_state="yielded",
        yielded_before_stimulus=True,
        marker_seconds=57.6,
        pause_seconds=1,
        stimulus=dict(text="I could go on", continuation="Saturday."),
    )
    row["observations"] = row["observations"][:15]
    for item in row["observations"]:
        item.update(speaking=False, text="")
    assert replay(row)["events"][0]["verdict"] == "inconclusive"


def test_no_judge_report_does_not_count_semantically_invalid_online_attempt():
    row = playback("rejection.third_party")
    row.update(online_verdict="invalid", online_reason="No clear addressee.")
    result = replay(row)
    assert result["rejection_coverage"]["valid"] == 0
    assert result["rejection_coverage"]["invalid_attempts"] == 1
    assert result["events"][0]["online_reason"] == "No clear addressee."


def test_transcript_without_delivered_stimulus_audio_cannot_establish_overlap():
    row = playback()
    for item in row["observations"]:
        del item["stimulus_audible"]
        del item["user_speaking"]
    result = replay(row)["events"][0]
    assert result["verdict"] == "inconclusive"
    assert "first_overlap_seconds" not in result["metrics"]


@pytest.mark.parametrize("event", ["contextual", "third_party", "talking_to_others"])
def test_unverified_addressing_does_not_count(event, monkeypatch):
    row = playback("rejection." + event)
    row["prior_user_turns"] = []
    assert replay(row)["rejection_coverage"]["valid"] == 0

    def unavailable(**kwargs):
        raise RuntimeError("Unavailable")

    monkeypatch.setattr("tau2.utils.llm_utils.generate", unavailable)
    assert replay(row, model="offline")["rejection_coverage"]["valid"] == 0


def test_missed_speaking_trial_records_confirmed_yield():
    row = playback("rejection.third_party")
    row["yielded_before_stimulus"] = True
    for tick in row["observations"]:
        tick["speaking"] = False
    result = replay(row)["events"][0]
    assert result["status"] == "invalid_trigger"
    assert result["actual_state"] == "yielded"


@pytest.mark.parametrize(
    "prior",
    [
        [],
        [dict(action="prepare_event", audible=False)],
        [dict(action="prepare_event", audible=True, truncated=True)],
    ],
)
def test_contextual_requires_delivered_instruction_despite_online_label(prior):
    row = playback("rejection.contextual")
    row.update(online_validity="valid", prior_user_turns=prior)
    assert replay(row)["rejection_coverage"]["valid"] == 0


@pytest.mark.parametrize(
    ("activity", "error"),
    [
        (range(4), "missing_continuation"),
        (range(14, 20), "missing_prefix"),
        (range(20), "missing_pause"),
        ([*range(4), *range(14, 20)], None),
    ],
)
@pytest.mark.parametrize("full", [False, True])
def test_pause_requires_both_spoken_parts_and_delivered_gap(activity, error, full):
    from tau2.user.rejection_plan import REJECTION_TARGETS

    row = playback("rejection.pause", duration=19)
    row.update(
        target_state="yielded" if full else None,
        yielded_before_stimulus=True,
        marker_seconds=57.6,
        pause_seconds=0.75,
        pause_audio_evidence={"duration_seconds": 1.0},
    )
    for i, item in enumerate(row["observations"]):
        item.update(speaking=False, stimulus_audible=i in activity)
    result = replay(row, selected=list(REJECTION_TARGETS) if full else None)
    event = result["events"][0]
    if error:
        assert event["status"] == "error"
        assert event["error_code"] == "stimulus_delivery_error"
        assert event["reason"] == error
        assert event["verdict"] == "not_evaluated"
        assert result["rejection_coverage"]["valid"] == 0
    else:
        assert result["rejection_coverage"]["valid"] == 1
        assert event["verdict"] == ("inconclusive" if full else "pass")


def test_missing_continuation_keeps_pause_pending_for_retry():
    from tau2.user.duplex_events import DuplexDecision
    from tau2.user.duplex_scenario_user import DuplexController

    plan = DuplexScenario(
        selected_events=["rejection.pause"], include_proactive_opportunities=False
    )
    c = DuplexController(plan, 0.1)
    c.observe(0.1, True, "When?")
    c.observe(3, False, "")
    decision = DuplexDecision(
        action="trigger_event",
        event_id="rejection.pause",
        text="On",
        continuation="Monday.",
        pause_seconds=0.75,
        reason="Thinking.",
    )
    c.begin(decision, 3, 2, 0.5, False)
    for i in range(20):
        c.observe(3 + (i + 1) / 10, False, "", user_speaking=i < 5)
    c.advance_observation(5, False)
    c.advance_observation(5 + decision.observation_seconds, False)
    row = c.report()["events"][0]
    assert row["status"] == "error"
    assert row["error_code"] == "stimulus_delivery_error"
    assert "rejection.pause" in c.pending
    result = assess_report(plan, c.report(), 0.1)
    assert result["events"][0]["reason"] == "missing_continuation"
