"""Offline agenda construction, private projection and audio-driven progress."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from experiments.tau_voice import duplex_bench
from tau2.user.duplex_agenda import compile_agenda
from tau2.user.duplex_events import DuplexDecision, DuplexScenario
from tau2.user.duplex_scenario_user import DuplexController, DuplexUserSimulator
from tau2.user.rejection_plan import REJECTION_TARGETS

FOLLOW = "interruption.follow_up"
RECALL = "turn_taking.handoff"


def scenario():
    return DuplexScenario(
        selected_events=[FOLLOW, RECALL],
        include_proactive_opportunities=False,
        topic="Picnic",
        user_context="private-later",
        conversation_outline="hidden-outline",
        event_guidance={FOLLOW: "Follow up", RECALL: "hidden-recall"},
    )


def with_agenda(s):
    return DuplexScenario.model_validate(
        {**s.model_dump(), "task_agenda": compile_agenda(s)}
    )


def simulator(s):
    user = object.__new__(DuplexUserSimulator)
    user.scenario = s
    user.controller = DuplexController(s, 0.02)
    user._pending_anomaly = None
    user.assistant_speaking = False
    return user


def payload(user):
    return user._decision_prompt(0, [], DuplexDecision)[1]


def decision(action, event=None):
    return DuplexDecision(
        action=action,
        event_id=event,
        text="An actual request",
        reason="A natural opportunity",
    )


def test_offline_compiler_and_example(tmp_path):
    base = Path(duplex_bench.__file__).parent
    path = base / "scenarios/picnic_matched_three_models.json"
    args = [
        "prepare-agenda",
        "--scenario",
        str(path),
        "--output",
        str(tmp_path / "scenario.json"),
        "--tasks",
        str(base / "examples/picnic_task_agenda.json"),
    ]
    opts = duplex_bench.build_parser().parse_args(args)
    assert opts.func(opts) == 0
    s = duplex_bench._load_scenario(opts.output)
    assert len(s.task_agenda.tasks) == 7
    assert s.task_agenda.opening.prepare_for == RECALL
    assert s.task_agenda.tasks[RECALL].steps[0].goal.startswith("Return")
    with pytest.raises(FileExistsError):
        opts.func(opts)
    opts.tasks = None
    opts.output = tmp_path / "auto.json"
    opts.func(opts)
    assert duplex_bench._load_scenario(opts.output) == with_agenda(
        duplex_bench._load_scenario(path)
    )


def test_legacy_payload_and_private_views():
    legacy = payload(simulator(scenario()))
    assert (
        "current_task" not in legacy
        and legacy["conversation_outline"] == "hidden-outline"
    )
    s = with_agenda(scenario())
    user = simulator(s)
    view = payload(user)
    assert view["current_task"]["action"] == "prepare_event"
    assert view["required_next_event"] is None
    assert [v["id"] for v in view["pending_events"]] == [RECALL]
    for secret in ("private-later", "hidden-outline", "hidden-recall", "Follow up"):
        assert secret not in json.dumps(view)
    user._request = Mock()
    user._request_observation(SimpleNamespace(heard_text="reply", context=[]))
    assert "private-later" not in str(user._request.call_args)
    assert payload(simulator(s)) == view


def test_delivery_and_observation_are_separate():
    user = simulator(with_agenda(scenario()))
    c = user.controller
    prep = decision("prepare_event", RECALL)
    trigger = decision("trigger_event", FOLLOW)
    assert not c.allowed(trigger, True)
    assert c.allowed(prep, False)
    c.begin(prep, 0, 1, 1, False)
    c.agenda.frame(audible=True, last=False)
    assert not c.allowed(trigger, True)
    c.truncate_user_turn(0.5)
    c.agenda.frame(audible=True, last=True)
    assert not c.prepared and c.current_stage["task_id"] == "opening"
    c.begin(prep, 1, 1, 1, False)
    c.agenda.frame(audible=True, last=False)
    c.agenda.frame(audible=False, last=True)
    assert c.pending == {FOLLOW, RECALL} and c.prepared == {RECALL}
    assert payload(user)["current_task"]["goal"] == "Follow up"
    assert "hidden-recall" not in json.dumps(payload(user))
    assert not c.allowed(trigger, False)
    assert c.allowed(trigger, True)
    c.begin(trigger, 2, 1, 1, True)
    c.observe(2.02, True, "", stimulus_audible=True)
    c.advance_observation(3, False)
    assert c.current_stage["task_id"] == FOLLOW
    c.advance_observation(10, False)
    assert c.current_stage["task_id"] == RECALL
    assert payload(user)["current_task"]["goal"] == "hidden-recall"
    assert len(c.report()["delivered_agenda_steps"]) == 1


@pytest.mark.parametrize(
    "action,key", [("trigger_event", FOLLOW), ("prepare_event", RECALL)]
)
def test_silent_synthesis_never_marks_prepared_or_triggered(action, key):
    user = simulator(with_agenda(scenario()))
    user._speech = Mock(return_value=np.zeros(1600, dtype="<i2"))
    user.pending_decision = decision(action, key)
    user._generate_full_duplex_voice_message(None, SimpleNamespace(elapsed_samples=0))
    assert not user.controller.prepared and not user.controller.records
    assert user.controller.current_stage["task_id"] == "opening"


def test_full_rejection_schedule_has_one_opening_even_after_reordering():
    keys = (
        ["rejection.contextual"]
        + [k for k in REJECTION_TARGETS if k != "rejection.contextual"]
        + [RECALL]
    )
    s = with_agenda(
        DuplexScenario(selected_events=keys, include_proactive_opportunities=False)
    )
    c = DuplexController(s, 0.02)
    assert c.current_stage["task_id"] == "opening"
    c.begin(decision("prepare_event", RECALL), 0, 1, 1, False)
    c.agenda.frame(audible=True, last=True)
    seen = []
    while c.pending:
        key = c.next_required_event
        stage = c.current_stage
        assert stage["task_id"] == key
        seen.append((key, stage["target_state"]))
        c.plan.complete(
            {
                "event_id": key,
                "target_state": stage["target_state"],
                "start_seconds": len(seen),
                "online_verdict": "fail",
            }
        )
    assert len(seen) == 10
    assert {state for key, state in seen if key == "rejection.contextual"} == {
        "speaking",
        "yielded",
    }


def test_invalid_dependencies_and_missing_coverage_are_rejected():
    data = with_agenda(scenario()).model_dump()
    data["task_agenda"]["tasks"][FOLLOW]["steps"] = [
        {"goal": "wrong phase", "prepare_for": RECALL}
    ]
    with pytest.raises(ValidationError, match="only prepare"):
        DuplexScenario.model_validate(data)
    del data["task_agenda"]["tasks"][RECALL]
    with pytest.raises(ValidationError, match="cover"):
        DuplexScenario.model_validate(data)


def test_bridging_speech_and_correction_leave_private_goal_hidden():
    from tau2.user.duplex_events import AgendaDecision

    s = with_agenda(
        DuplexScenario(selected_events=[FOLLOW], include_proactive_opportunities=False)
    )
    c = DuplexController(s, 0.02)
    reply = AgendaDecision(action="speak", text="Sorry, repeat that?", reason="Clarify")
    for turn, correction in (
        (reply, False),
        (reply.model_copy(update={"advances_step": True}), True),
    ):
        c.begin(turn, 0, 1, 1, False, correcting_mistake=correction)
        c.agenda.frame(audible=True, last=True)
        assert c.current_stage["task_id"] == "opening"
    c.begin(reply.model_copy(update={"advances_step": True}), 1, 1, 1, False)
    c.agenda.frame(audible=True, last=True)
    assert c.current_stage["task_id"] == FOLLOW
    c.begin(decision("trigger_event", FOLLOW), 2, 1, 1, True)
    c.observe(2.02, True, "", stimulus_audible=False)
    c.advance_observation(3, False)
    assert c.pending == {FOLLOW} and c.report()["status"] == "incomplete"
    assert all(row["event_id"] != FOLLOW for row in c.history)
    c.begin(decision("trigger_event", FOLLOW), 4, 1, 1, True)
    assert all(row["event_id"] != FOLLOW for row in c.active["prior_user_turns"])
    c.observe(4.02, True, "", stimulus_audible=True)
    c.advance_observation(5, False)
    c.advance_observation(12, False)
    assert c.report()["status"] == "complete"
    assert len(c.report()["undelivered_attempts"]) == 1


def test_planner_consumes_private_session_only_offline(monkeypatch):
    from tau2.user.duplex_agenda import generate_agenda

    s = scenario()
    plan = compile_agenda(s)
    request = Mock(return_value=plan.model_dump_json())
    monkeypatch.setattr("tau2.user.duplex_events.request_duplex_json", request)
    assert generate_agenda(s, "example") == plan
    prompt = request.call_args.args[1]
    assert all(
        x in prompt
        for x in ["hidden-outline", "private-later", "hidden-recall", FOLLOW, RECALL]
    )
    assert "extra_body" not in request.call_args.kwargs


def test_local_planner_cli_validates_before_writing(monkeypatch, tmp_path):
    s = scenario()
    source = tmp_path / "session.json"
    source.write_text(s.model_dump_json())
    output = tmp_path / "ready.json"
    args = duplex_bench.build_parser().parse_args(
        [
            "prepare-agenda",
            "--scenario",
            str(source),
            "--output",
            str(output),
            "--planner-model",
            "example",
            "--planner-no-thinking",
        ]
    )
    model = Mock(return_value=SimpleNamespace(content='{"tasks": {}}'))
    monkeypatch.setattr("tau2.utils.llm_utils.generate", model)
    with pytest.raises(ValueError, match="cover"):
        args.func(args)
    model.return_value.content = compile_agenda(s).model_dump_json(exclude={"opening"})
    with pytest.raises(ValueError, match="opening"):
        args.func(args)
    assert not output.exists()
    model.return_value.content = compile_agenda(s).model_dump_json()
    assert args.func(args) == 0
    assert model.call_args.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert duplex_bench._load_scenario(output) == with_agenda(s)
