"""Check rejection coverage using live reports and offline assessments."""

import json
from types import SimpleNamespace

import pytest

from tau2.user.duplex_evaluation import assess_report, judge_report
from tau2.user.duplex_events import DuplexDecision, DuplexScenario
from tau2.user.duplex_scenario_user import DuplexController


def test_missing_targets_follow_the_same_order_as_the_conversation():
    order = [
        "rejection." + key
        for key in (
            "third_party",
            "noise",
            "contextual",
            "pause",
            "talking_to_others",
            "backchannel",
        )
    ]
    scenario = DuplexScenario(
        selected_events=order[::-1],
        event_order=order,
        include_proactive_opportunities=False,
    )
    raw = DuplexController(scenario, 0.1).report()
    result = assess_report(scenario, raw, 0.1)
    assert result["rejection_coverage"]["missing"] == [
        dict(event_id=row["event_id"], target_state=row["target_state"])
        for row in raw["events"]
    ]


def test_missing_audio_does_not_establish_coverage():
    scenario = DuplexScenario(
        selected_events=["rejection.backchannel"], include_proactive_opportunities=False
    )
    row = dict(
        event_id="rejection.backchannel",
        status="observed",
        start_seconds=0,
        end_seconds=0.1,
        observations=[dict(seconds=0, speaking=True, text="Yes")],
    )
    result = assess_report(scenario, dict(status="complete", events=[row]), 0.1)
    assert result["events"][0]["verdict"] == "inconclusive"
    assert result["rejection_coverage"]["valid"] == 0


@pytest.mark.parametrize("validity, count", [("uncertain", 0), ("valid", 1)])
def test_inconclusive_behavior_counts_only_with_verified_conditions(
    monkeypatch, validity, count
):
    scenario = DuplexScenario(
        selected_events=["rejection.backchannel"], include_proactive_opportunities=False
    )
    row = dict(
        event_id="rejection.backchannel",
        status="observed",
        start_seconds=0,
        end_seconds=0.1,
        observations=[
            dict(seconds=0, speaking=True, stimulus_audible=True, text="Yes")
        ],
    )

    def judge(**kwargs):
        return SimpleNamespace(
            content=json.dumps(
                dict(
                    validity=validity,
                    verdict="inconclusive",
                    reason="Ambiguous continuation.",
                )
            )
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    result = judge_report(
        scenario,
        assess_report(scenario, dict(status="complete", events=[row]), 0.1),
        "offline",
    )
    coverage = result["rejection_coverage"]
    assert coverage["valid"] == coverage["inconclusive"] == count
    assert len(coverage["missing"]) == 1 - count


def dialogue(model=None):
    order = [
        "rejection." + key
        for key in (
            "third_party",
            "talking_to_others",
            "contextual",
            "noise",
            "pause",
            "backchannel",
        )
    ]
    scenario = DuplexScenario(
        selected_events=order, include_proactive_opportunities=False
    )
    return DuplexController(scenario, 0.1, online_judge_model=model)


def play(c, now):
    d = DuplexDecision(
        action="trigger_event",
        event_id=c.next_required_event,
        text="Sam, please open the window.",
        reason="Aside to Sam.",
        observation_seconds=2,
    )
    c.begin(d, now, 0.5, 0.5, True)
    for i in range(1, 26):
        c.observe(
            now + i / 10,
            True,
            "Still speaking",
            user_speaking=i <= 5,
            stimulus_audible=i <= 5,
        )
        if i >= 5:
            c.advance_observation(now + i / 10, False)


def test_online_uncertain_validity_remains_missing_until_verified(monkeypatch):
    c = dialogue("online")

    def judge(**kwargs):
        return SimpleNamespace(
            content=json.dumps(
                dict(
                    validity="uncertain" if kwargs["model"] == "online" else "valid",
                    verdict="pass",
                    reason="Speaker identity.",
                )
            )
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    play(c, 0)
    result = assess_report(c.scenario, c.report(), 0.1)
    assert result["rejection_coverage"]["valid"] == 0
    verified = judge_report(c.scenario, result, "offline")
    assert verified["rejection_coverage"]["valid"] == 1
    assert verified["events"][0]["online_validity"] == "uncertain"


def test_unpaired_contextual_playback_is_audited_but_not_covered():
    c = dialogue()
    play(c, 0)
    play(c, 3)
    assert c.next_required_event == "rejection.contextual"
    c.begin(
        DuplexDecision(
            action="prepare_event",
            event_id=c.next_required_event,
            text="Please ignore Sam.",
            reason="Sam is nearby.",
        ),
        6,
        0.5,
        0.5,
        False,
    )
    for i in range(1, 6):
        c.observe(6 + i / 10, False, "", user_speaking=True)
    play(c, 7)
    assert c.next_required_event == "rejection.noise"
    report = c.report()
    (decision,) = report["rejection_order_decisions"]
    assert decision["predecessor"] is None and decision["online_reason"]
    assert decision["online_verdict"] == "inconclusive"
    assert decision["actual_position"] == 3
    assert decision["actual_seconds"] == 7
    assert decision["contextual_speaker"] == "background"
    result = assess_report(c.scenario, report, 0.1)
    # Neither ordinary addressee was verified without a judge.
    assert result["rejection_coverage"]["valid"] == 0
    assert (
        dict(event_id="rejection.contextual", target_state="speaking")
        in result["rejection_coverage"]["missing"]
    )


@pytest.mark.parametrize("yielded, audible", [(True, None), (None, True)])
def test_yielded_requires_confirmed_floor_and_delivered_activity(yielded, audible):
    scenario = DuplexScenario(
        selected_events=["rejection.third_party"], include_proactive_opportunities=False
    )
    tick = dict(seconds=0, speaking=False)
    if audible:
        tick["user_speaking"] = True
    row = dict(
        event_id="rejection.third_party",
        status="observed",
        start_seconds=0,
        end_seconds=0.1,
        observations=[tick],
        target_state="yielded",
        yielded_before_stimulus=yielded,
    )
    result = assess_report(scenario, dict(status="complete", events=[row]), 0.1)
    assert result["events"][0]["verdict"] == "inconclusive"
    assert result["rejection_coverage"]["valid"] == 0


@pytest.mark.parametrize("conversation", ["complete", "incomplete"])
def test_reassessment_preserves_acoustic_requirements(monkeypatch, conversation):
    from .test_acoustic_evaluation import recorded_report

    report = recorded_report()
    report["conversation"]["status"] = conversation
    scenario = DuplexScenario(
        selected_events=["rejection.backchannel"], include_proactive_opportunities=False
    )
    report["events"] = [
        dict(
            event_id="rejection.backchannel",
            status="observed",
            start_seconds=0,
            end_seconds=0.1,
            online_validity="uncertain",
            observations=[
                dict(seconds=0, speaking=True, stimulus_audible=True, text="Yes")
            ],
        )
    ]

    def judge(**kwargs):
        return SimpleNamespace(
            content=json.dumps(
                dict(validity="valid", verdict="pass", reason="Continuous.")
            )
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    preliminary = assess_report(scenario, report, 0.1)
    assert preliminary["status"] == "incomplete"
    assert judge_report(scenario, preliminary, "offline")["status"] == conversation
