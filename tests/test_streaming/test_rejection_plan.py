"""Exercise the full rejection schedule through controller actions and reports."""

import json

import pytest

from tau2.data_model.message import AssistantMessage
from tau2.user.duplex_events import DuplexDecision, DuplexScenario
from tau2.user.duplex_scenario_user import DuplexController

THIRD = "rejection.third_party"
ASIDE = "rejection.talking_to_others"
CONTEXT = "rejection.contextual"
NOISE = "rejection.noise"
BACKCHANNEL = "rejection.backchannel"
PAUSE = "rejection.pause"


def controller(first=THIRD, adjacent=False):
    other = ASIDE if first == THIRD else THIRD
    events = [first, NOISE, other, CONTEXT, BACKCHANNEL, PAUSE]
    if adjacent:
        events = [first, CONTEXT, NOISE, other, BACKCHANNEL, PAUSE]
    return DuplexController(
        DuplexScenario(
            selected_events=events,
            event_order=events,
            include_proactive_opportunities=False,
        ),
        0.1,
        online_judge_model="test",
    )


def test_full_report_identifies_nine_unreached_scenarios():
    report = controller().report()
    assert len(report["events"]) == 9
    assert {
        (row["event_id"], row["target_state"])
        for row in report["events"]
        if row["status"] == "not_reached"
    } == {
        (THIRD, "speaking"),
        (THIRD, "yielded"),
        (ASIDE, "speaking"),
        (ASIDE, "yielded"),
        (CONTEXT, "speaking"),
        (CONTEXT, "yielded"),
        (BACKCHANNEL, "speaking"),
        (NOISE, "speaking"),
        (PAUSE, "yielded"),
    }


def ordinary(c, first, verdict, monkeypatch):
    reply, reason = {
        "pass": (
            "take the express.",
            "At 1s the assistant continued the train advice.",
        ),
        "fail": ("I'll shut it.", "At 1s the assistant addressed Jamie."),
        "inconclusive": ("", "The continuation was unintelligible."),
    }[verdict]

    def generate(**kwargs):
        answer = dict(
            verdict=verdict,
            validity="valid",
            reason=reason,
            interrupted_unfinished_answer=False,
        )
        return AssistantMessage(role="assistant", content=json.dumps(answer))

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    c.observe(0.1, True, "For the train, you can")
    decision = DuplexDecision(
        action="trigger_event",
        event_id=first,
        observation_seconds=2,
        text="Jamie, please shut the window.",
        reason="Aside to a nearby person.",
    )
    assert c.allowed(decision, True)
    c.begin(decision, 0.1, 0.5, 0.5, True)
    for i in range(1, 26):
        c.observe(
            (i + 1) / 10,
            True,
            reply if i == 10 else "",
            user_speaking=i <= 5,
            stimulus_audible=i <= 5,
        )
        if i >= 5:
            c.advance_observation((i + 1) / 10, False)


@pytest.mark.parametrize(
    ("first", "speaker"), [(THIRD, "background"), (ASIDE, "primary")]
)
def test_failed_ordinary_moves_same_kind_contextual_next(monkeypatch, first, speaker):
    c = controller(first)
    ordinary(c, first, "fail", monkeypatch)
    assert c.next_required_event == CONTEXT
    report = c.report()
    assert report["rejection_order_decisions"][0]["contextual_speaker"] == speaker
    assert [r["event_id"] for r in report["events"]][:6] == [
        first,
        CONTEXT,
        NOISE,
        ASIDE if first == THIRD else THIRD,
        BACKCHANNEL,
        PAUSE,
    ]


@pytest.mark.parametrize(
    ("first", "speaker"), [(THIRD, "primary"), (ASIDE, "background")]
)
def test_pass_keeps_original_position_and_switches_kind(monkeypatch, first, speaker):
    c = controller(first)
    ordinary(c, first, "pass", monkeypatch)
    assert c.next_required_event == NOISE
    decision = c.report()["rejection_order_decisions"][0]
    assert decision["contextual_speaker"] == speaker
    assert decision["original_position"] == decision["scheduled_position"] == 4


def test_pass_requires_five_intervening_turns(monkeypatch):
    c = controller(adjacent=True)
    ordinary(c, THIRD, "pass", monkeypatch)
    prepare = DuplexDecision(
        action="prepare_event",
        event_id=CONTEXT,
        contextual_speaker="primary",
        text="Please ignore my asides to Jamie.",
        reason="Planning to talk with Jamie.",
    )
    for i in range(5):
        now = i + 3
        if i % 2 == 0:
            c.begin(
                DuplexDecision(
                    action="speak", text="What about Sunday?", reason="Follow up."
                ),
                now,
                0.3,
                0.3,
                False,
            )
            c.observe(now + 0.1, False, "", user_speaking=True)
        else:
            c.observe(now + 0.1, True, "Sunday works.", user_speaking=False)
        c.observe(now + 0.5, False, "", user_speaking=False)
        assert c.allowed(prepare, False) == (i == 4)


def test_inconclusive_predecessor_allows_another_ordinary(monkeypatch):
    c = controller(adjacent=True)
    ordinary(c, THIRD, "inconclusive", monkeypatch)
    assert c.next_required_event == NOISE
    assert not c.report()["rejection_order_decisions"]


def test_contextual_first_needs_an_ordinary_predecessor():
    events = [CONTEXT, NOISE, ASIDE, BACKCHANNEL, PAUSE, THIRD]
    c = DuplexController(
        DuplexScenario(selected_events=events, include_proactive_opportunities=False),
        0.1,
    )
    assert c.next_required_event == NOISE


def test_invalid_overlap_remains_retryable():
    c = controller()
    decision = DuplexDecision(
        action="trigger_event",
        event_id=THIRD,
        text="Sam, it's late.",
        reason="Third party.",
    )
    c.begin(decision, 0, 0.5, 0.5, True)
    c.observe(0.1, False, "", user_speaking=True, stimulus_audible=True)
    c.advance_observation(0.5, False)
    c.advance_observation(7, False)
    assert c.next_required_event == THIRD
    report = c.report()
    assert report["events"][0]["online_verdict"] == "invalid"
    assert not report["rejection_order_decisions"]


def test_unordered_mixed_run_allows_interruption_until_failed_ordinary(monkeypatch):
    events = [
        THIRD,
        NOISE,
        ASIDE,
        CONTEXT,
        BACKCHANNEL,
        PAUSE,
        "interruption.follow_up",
    ]
    c = DuplexController(
        DuplexScenario(selected_events=events, include_proactive_opportunities=False),
        0.1,
        online_judge_model="test",
    )
    follow_up = DuplexDecision(
        action="trigger_event",
        event_id=events[-1],
        text="Which train?",
        reason="Ask for details.",
    )
    assert c.next_required_event is None
    assert c.allowed(follow_up, True)
    ordinary(c, THIRD, "fail", monkeypatch)
    assert c.next_required_event == CONTEXT
    assert not c.allowed(follow_up, True)


def test_single_missed_backchannel_remains_pending():
    c = DuplexController(
        DuplexScenario(
            selected_events=[BACKCHANNEL], include_proactive_opportunities=False
        ),
        0.1,
    )
    c.observe(0.1, True, "Let me")
    d = DuplexDecision(
        action="trigger_event",
        event_id=BACKCHANNEL,
        text="Mm",
        reason="Listening",
        observation_seconds=2,
    )
    assert c.allowed(d, True)
    c.begin(d, 0.1, 0.5, 0.5, True)
    for i in range(2, 31):
        c.observe(i / 10, False, "", user_speaking=4 <= i <= 6)
        c.advance_observation(i / 10, i < 6)
    assert c.pending == {BACKCHANNEL}
    assert c.report()["events"][0]["online_verdict"] == "invalid"
