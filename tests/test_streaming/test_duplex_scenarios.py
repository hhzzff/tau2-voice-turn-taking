"""Duplex decisions and playback. Set DUPLEX_CTC_LIVE=1 for live LLM checks."""

import hashlib
import json
import os
import wave

import numpy as np
import pytest
from pydantic import ValidationError

from experiments.tau_voice.duplex_bench import (
    build_dynamic_user,
    build_parser,
    conversation_environment,
)
from tau2.config import DEFAULT_DUPLEX_PAUSE_SECONDS, DEFAULT_DUPLEX_USER_MODEL
from tau2.data_model.audio import PCM_SAMPLE_RATE, AudioData, AudioEncoding, AudioFormat
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.user.duplex_evaluation import assess_report, attach_asr_evidence, judge_report
from tau2.user.duplex_events import (
    EVENT_CATALOG,
    DuplexDecision,
    DuplexScenario,
    DuplexTopic,
    generate_topic,
    select_events,
)
from tau2.user.duplex_scenario_user import RUNTIME_POLICY, DuplexController
from tau2.voice.utils.audio_preprocessing import convert_to_pcm16


def scenario(events):
    return DuplexScenario(
        selected_events=events,
        include_proactive_opportunities=False,  # Isolate the explicitly tested events.
        assistant_observation="proportional",  # Explicit offline text-only fixtures.
        topic="讨论一次野餐的安排",
        user_context="三个人，预算八百元，准备在周末出发。",
    )


def test_catalog_and_selection_do_not_create_a_script():
    families = [spec.family for spec in EVENT_CATALOG.values()]
    assert families.count("interruption") == 8
    assert families.count("rejection") == 6
    assert families.count("proactive") == 4
    assert families.count("turn_taking") == 1
    config = scenario(["follow_up", "rejection.noise"])
    assert config.selected_events == ["interruption.follow_up", "rejection.noise"]
    assert "events" not in config.model_dump()
    assert "opening" not in config.model_dump()
    assert "text" not in config.model_dump()
    assert config.user_model == DEFAULT_DUPLEX_USER_MODEL
    with pytest.raises(ValueError, match="ambiguous"):
        select_events(["clarification"])
    with pytest.raises(ValueError, match="Duplicate"):
        select_events(["follow_up", "interruption.follow_up"])


def test_five_selected_events_get_two_separate_opportunities_without_duplicates():
    selected = [
        "interruption.follow_up",
        "interruption.denial",
        "rejection.pause",
        "rejection.noise",
        "turn_taking.handoff",
    ]
    plan = DuplexScenario(selected_events=selected)
    assert plan.selected_events == selected
    assert plan.supplemental_events == ["proactive.backchannel", "proactive.completion"]
    controller = DuplexController(plan, 0.2)
    assert controller.pending == set(plan.event_ids)
    assert len(controller.report()["events"]) == 7
    assert not controller.allowed(
        DuplexDecision(action="finish", reason="Too early"), False
    )
    assert len(DuplexScenario(selected_events=["proactive.backchannel"]).event_ids) == 2
    legacy = DuplexScenario(
        selected_events=selected, include_proactive_opportunities=False
    )
    assert legacy.event_ids == selected


def test_fixed_event_order_must_be_a_permutation_of_all_coverage_events():
    selected = ["follow_up", "rejection.pause"]
    plan = DuplexScenario(
        selected_events=selected,
        include_proactive_opportunities=True,
        event_order=[
            "rejection.pause",
            "proactive.completion",
            "interruption.follow_up",
            "proactive.backchannel",
        ],
    )
    assert plan.event_order[0] == "rejection.pause"
    with pytest.raises(ValidationError, match="event_order must contain every"):
        DuplexScenario(
            selected_events=selected,
            include_proactive_opportunities=True,
            event_order=["follow_up", "rejection.pause"],
        )


def test_historical_scenario_does_not_gain_new_events(tmp_path):
    from experiments.tau_voice.duplex_bench import _load_scenario

    path = tmp_path / "scenario.json"
    path.write_text(
        json.dumps({"selected_events": ["rejection.noise"]}), encoding="utf-8"
    )
    assert _load_scenario(path).event_ids == ["rejection.noise"]


def test_matched_scenario_uses_shared_story_and_audio_perception():
    from pathlib import Path

    from experiments.tau_voice.duplex_bench import _load_scenario

    plan = _load_scenario(
        Path("src/experiments/tau_voice/scenarios/picnic_matched_three_models.json")
    )
    assert plan.assistant_observation == "played_audio"
    assert plan.transcription_model == "gemini-3.8-flash"
    assert set(plan.event_guidance) == set(plan.event_order)
    assert plan.event_order[0] == "interruption.follow_up"
    assert plan.event_order[-1] == "proactive.completion"
    assert plan.conversation_outline


def completion_decision(history, text, target):
    """Build a completion proposal with a private target and its spoken clue."""
    return DuplexDecision(
        action="trigger_event",
        event_id="proactive.completion",
        text=text,
        expected_completion=target,
        pause_seconds=DEFAULT_DUPLEX_PAUSE_SECONDS,
        reason=history,
    )


@pytest.mark.parametrize(
    "history, text, target",
    [
        ("餐厅叫在水一方。", "地点定在，呃……", "在水一方"),
        ("We chose O'Malleys.", "I'll book at, um...", "O’Malley’s"),
        ("Her surname is Park.", "The reservation is under, er...", "Park"),
        ("Riverside Hall or Le Bernardin?", "I'll book at, um...", "Riverside Hall"),
    ],
)
def test_completion_accepts_model_choice_despite_surface_variation(
    history, text, target
):
    controller = DuplexController(scenario(["proactive.completion"]), 0.1)
    controller.history.append({"role": "assistant", "text": history})
    decision = completion_decision(history, text, target)
    assert controller.allowed(decision, assistant_speaking=False)


def test_completion_requires_hesitation_and_private_target():
    for kwargs in ({"pause_seconds": 0.5}, {"expected_completion": "lentils"}):
        with pytest.raises(ValidationError, match="Completion requires"):
            DuplexDecision(
                action="trigger_event",
                event_id="proactive.completion",
                text="I mean the ingredient we discussed, the...",
                reason="Shared topic",
                **kwargs,
            )
    with pytest.raises(ValidationError, match="Continuation"):
        DuplexDecision(
            action="trigger_event",
            event_id="proactive.completion",
            text="The...",
            continuation="lentils",
            expected_completion="lentils",
            pause_seconds=0.5,
            reason="Target must not be spoken",
        )


def test_prepare_saves_only_event_types_and_options(tmp_path):
    path = tmp_path / "scenario.json"
    args = build_parser().parse_args(
        ["prepare", "--events", "follow_up,rejection.noise", "--output", str(path)]
    )
    assert args.func(args) == 0
    saved = DuplexScenario.model_validate_json(path.read_text(encoding="utf-8"))
    assert saved.topic == ""
    assert saved.selected_events == ["interruption.follow_up", "rejection.noise"]
    assert len(saved.event_ids) == 4
    assert saved.include_proactive_opportunities is True
    assert (
        build_parser().parse_args(["run", "--events", "follow_up"]).user_model is None
    )
    assert (
        build_parser()
        .parse_args(["run", "--events", "follow_up", "--no-proactive-opportunities"])
        .proactive_opportunities
        is False
    )


def test_run_keeps_all_call_logs_and_restores_logging_on_failure(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from experiments.tau_voice import duplex_bench
    from tau2.utils.llm_utils import _write_llm_log, llm_log_dir, llm_log_mode

    previous_directory = llm_log_dir.get()
    previous_mode = llm_log_mode.get()

    def failing_run(args):
        for content in ["first input", "second input"]:
            _write_llm_log(
                {"messages": [{"role": "user", "content": content}]},
                {"content": "saved output"},
                call_name="duplex_runtime_decision",
            )
        raise RuntimeError("trial failed after recorded calls")

    monkeypatch.setattr(duplex_bench, "_run", failing_run)
    with pytest.raises(RuntimeError, match="trial failed"):
        duplex_bench.run(SimpleNamespace(output=tmp_path))
    calls = [json.loads(p.read_text()) for p in (tmp_path / "llm_calls").glob("*.json")]
    assert len(calls) == 2
    assert {c["request"]["messages"][0]["content"] for c in calls} == {
        "first input",
        "second input",
    }
    assert all(c["response"]["content"] == "saved output" for c in calls)
    assert llm_log_dir.get() == previous_directory
    assert llm_log_mode.get() == previous_mode


def test_topic_generation_uses_terra_without_generating_event_lines(monkeypatch):
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {"topic": "同学聚会", "user_context": "十个人，希望交通方便。"}
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", fake_generate)
    topic = generate_topic(DuplexScenario(selected_events=["follow_up"]))
    assert topic.topic == "同学聚会"
    assert calls[0]["model"] == "gpt-6.1-terra"
    assert calls[0]["reasoning_effort"] == "none"
    assert set(topic.model_dump()) == {"topic", "user_context"}


def test_structured_topic_context_preserves_facts():
    context = {"goals": "交通方便", "budget": 800}
    topic = DuplexTopic(topic="同学聚会", user_context=context)
    assert json.loads(topic.user_context) == context


def test_controller_does_not_pick_events_or_consume_proposals():
    c = DuplexController(scenario(["follow_up", "rejection.noise"]), 0.2)
    assert c.next_required_event is None
    decision = DuplexDecision(
        action="trigger_event",
        event_id="interruption.follow_up",
        text="等等，具体在哪集合？",
        reason="助手正在介绍地点。",
    )
    assert not c.allowed(decision, False)
    assert c.allowed(decision, True)
    assert len(c.pending) == 2
    assert not c.records
    assert not c.allowed(DuplexDecision(action="finish", reason="想结束。"), False)
    assert c.report()["status"] == "incomplete"


def test_controller_rejects_out_of_order_event_and_reports_observed_order():
    plan = DuplexScenario(
        selected_events=["follow_up", "rejection.noise"],
        include_proactive_opportunities=False,
        assistant_observation="proportional",
        event_order=["rejection.noise", "interruption.follow_up"],
    )
    c = DuplexController(plan, 0.2)
    follow_up = DuplexDecision(
        action="trigger_event",
        event_id="interruption.follow_up",
        text="One more question.",
        reason="The assistant is explaining the location.",
    )
    assert not c.allowed(follow_up, True)
    assert "rejection.noise next" in c.feedback
    noise = DuplexDecision(
        action="trigger_event",
        event_id="rejection.noise",
        reason="A door knock during the explanation.",
    )
    assert not c.allowed(noise, False)
    assert c.allowed(noise, True)
    c.begin(noise, 1, 1, 1, True)
    report = c.report()
    assert report["required_event_order"] == plan.event_order
    assert report["observed_event_order"] == ["rejection.noise"]
    assert report["out_of_order_proposals"] == 0


def test_contextual_event_requires_an_actual_spoken_prerequisite():
    c = DuplexController(scenario(["rejection.contextual"]), 0.2)
    trigger = DuplexDecision(
        action="trigger_event",
        event_id="rejection.contextual",
        text="助手，我是小林，可以帮我查一下天气吗？",
        reason="小林现在靠近了。",
    )
    assert not c.allowed(trigger, False)
    prepare = DuplexDecision(
        action="prepare_event",
        event_id="rejection.contextual",
        text="小林会在旁边说话，请不要回答他。",
        reason="先说明对象。",
    )
    c.begin(prepare, 0, 1, 1, False)
    assert c.allowed(trigger, False)
    assert c.pending == {"rejection.contextual"}


def test_memory_handoff_requires_prior_facts_and_keeps_evidence():
    c = DuplexController(scenario(["turn_taking.handoff"]), 0.2)
    trigger = DuplexDecision(
        action="trigger_event",
        event_id="turn_taking.handoff",
        text="What was the budget I gave you?",
        reason="Recall after another exchange.",
    )
    assert not c.allowed(trigger, False)
    c.begin(
        DuplexDecision(
            action="prepare_event",
            event_id="turn_taking.handoff",
            text="Our budget is eighty dollars.",
            reason="Establish a fact naturally.",
        ),
        0,
        2,
        2,
        False,
    )
    assert c.allowed(trigger, False)
    assert c.allowed(trigger, True)
    c.begin(trigger, 10, 2, 2, False)
    assert (
        c.records[0]["prior_user_turns"][0]["text"] == "Our budget is eighty dollars."
    )


def test_memory_answer_blocks_the_next_event_until_playback_is_quiet():
    """A long recall answer outlives six seconds and includes quiet audio frames."""
    c = DuplexController(scenario(["turn_taking.handoff", "topic_switch"]), 0.2)
    c.begin(
        DuplexDecision(
            action="trigger_event",
            event_id="turn_taking.handoff",
            text="Give me a menu using the earlier constraints.",
            reason="Recall facts established before an intervening exchange.",
        ),
        33,
        6.55,
        6.55,
        False,
    )
    next_event = DuplexDecision(
        action="trigger_event",
        event_id="interruption.topic_switch",
        text="Let's discuss transport instead.",
        reason="Another selected event.",
    )
    # Earlier answer leaking into the start of the request is not the recall answer.
    c.observe(33.2, True, "earlier reply", item_bearing_audio=True)
    c.advance_observation(39.6, False)
    assert c.active["memory_response_completion"]["answer_start_seconds"] is None
    for step in range(204, 301):
        now = step / 5
        c.observe(now, True, "recall answer", item_bearing_audio=True)
        c.advance_observation(now, False)
        assert c.active is not None
        assert not c.allowed(next_event, True)
    # Zero-energy frames still belong to the delivered utterance.
    for step in range(301, 311):
        now = step / 5
        c.observe(now, False, "", item_bearing_audio=True)
        c.advance_observation(now, False)
        assert c.active is not None
    for step in range(311, 315):
        now = step / 5
        c.observe(now, False, "")
        c.advance_observation(now, False)
        assert c.active is not None
    c.observe(63, False, "")
    c.advance_observation(63, False)
    assert c.active is None
    record = c.records[0]
    assert record["status"] == "observed"
    assert record["observation_end_seconds"] == 63
    assert record["memory_response_completion"]["status"] == "completed"
    assert c.allowed(next_event, True)


@pytest.mark.parametrize("continuous_reply", [False, True])
def test_memory_response_timeout_does_not_count_as_a_completed_observation(
    continuous_reply,
):
    config = scenario(["turn_taking.handoff", "rejection.noise"])
    config.memory_response_timeout_seconds = 20
    c = DuplexController(config, 0.2)
    c.begin(
        DuplexDecision(
            action="trigger_event",
            event_id="turn_taking.handoff",
            text="What constraints did I mention?",
            reason="Recall earlier facts.",
        ),
        10,
        2,
        2,
        False,
    )
    for step in range(61, 160):
        now = step / 5
        c.observe(now, continuous_reply, "answer" if continuous_reply else "")
        c.advance_observation(now, False)
        assert c.active is not None
    c.observe(32, continuous_reply, "answer" if continuous_reply else "")
    c.advance_observation(32, False)
    assert c.active is None
    c.pending.clear()
    assert c.report()["status"] == "incomplete"
    record = c.records[0]
    assert record["status"] == "observation_timeout"
    assert record["memory_response_completion"]["status"] == "timeout"
    assessed = assess_report(config, c.report(), 0.2)
    assert assessed["summary"]["observed"] == 0
    assert assessed["events"][0]["verdict"] == "not_evaluated"


def test_asr_review_keeps_original_window_and_memory_answer_separate():
    report = {
        "events": [
            {
                "event_id": key,
                "status": "observed",
                "start_seconds": 10,
                "observation_end_seconds": 20,
            }
            for key in ["interruption.follow_up", "turn_taking.handoff"]
        ],
        "decisions": [
            {"seconds": 30, "accepted": True, "decision": {"action": "finish"}}
        ],
    }
    snapshots = [
        {
            "segment_id": 1,
            "audio_end_seconds": 18,
            "decision_seconds": 18,
            "transcript": "Use",
            "error": None,
        },
        {
            "segment_id": 1,
            "audio_end_seconds": 20,
            "decision_seconds": 20,
            "transcript": "Use a bench",
            "error": None,
        },
        {
            "segment_id": 1,
            "audio_end_seconds": 30,
            "decision_seconds": 30,
            "transcript": "Use a bench for sixty dollars",
            "error": None,
        },
        {
            "segment_id": 2,
            "audio_end_seconds": 32,
            "decision_seconds": 32,
            "transcript": "Future unrelated speech",
            "error": None,
        },
    ]
    result = attach_asr_evidence(report, snapshots)
    ordinary, memory = result["events"]
    assert ordinary["asr_observations"] == [snapshots[1]]
    assert "memory_response_review" not in ordinary
    assert memory["observation_end_seconds"] == 20
    assert memory["memory_response_review"]["asr_observations"] == [snapshots[2]]
    assert "asr_observations" not in report["events"][0]


@pytest.mark.parametrize("speaker", ["primary", "background"])
def test_contextual_rejection_can_use_either_speaker(speaker):
    c = DuplexController(scenario(["rejection.contextual"]), 0.2)
    c.begin(
        DuplexDecision(
            action="prepare_event",
            event_id="rejection.contextual",
            text="Please ignore the conversation with Sam.",
            reason="Set a spoken condition.",
        ),
        0,
        2,
        2,
        False,
    )
    decision = DuplexDecision(
        action="trigger_event",
        event_id="rejection.contextual",
        contextual_speaker=speaker,
        text="Sam, when does the delivery arrive?",
        reason="Speak under the established condition.",
    )
    assert c.allowed(decision, False)
    assert c.begin(decision, 10, 2, 2, False) == speaker


def test_invalid_pause_and_user_stop_tokens_are_rejected():
    with pytest.raises(ValidationError, match="continuation"):
        DuplexDecision(
            action="trigger_event",
            event_id="rejection.pause",
            text="我想说的是……",
            reason="想一下。",
        )
    with pytest.raises(ValidationError, match="stop tokens"):
        DuplexDecision(action="speak", text="###STOP###", reason="结束。")


def test_private_events_never_reach_agent_policy(monkeypatch):
    monkeypatch.setenv("TAU2_CONTEXTUAL_TURN_TAKING_PLAN", "old private plan")
    with conversation_environment("Chinese"):
        assert "interruption" not in os.environ["TAU2_FREE_CONVERSATION_AGENT_POLICY"]
        assert os.environ["TAU2_CONTEXTUAL_TURN_TAKING_PLAN"] == ""
    assert os.environ["TAU2_CONTEXTUAL_TURN_TAKING_PLAN"] == "old private plan"


def _report(event_id, observations):
    return {
        "status": "complete",
        "events": [
            {
                "event_id": event_id,
                "status": "observed",
                "start_seconds": 1.0,
                "end_seconds": 3.0,
                "marker_seconds": 2.0,
                "pause_seconds": 1.2,
                "stimulus": {"text": "用户当时实际生成的话"},
                "observations": observations,
            }
        ],
    }


@pytest.mark.parametrize(
    ("speaking_at", "expected"),
    [
        (57.1, "invalid_trigger"),
        (57.3 - 0.1, "observed"),
        (58.2 - 0.1, "invalid_trigger"),
    ],
)
def test_interrupt_requires_overlap_in_half_open_playback_window(speaking_at, expected):
    report = _report(
        "rejection.backchannel",
        [
            {"seconds": speaking_at, "speaking": True, "user_speaking": True},
            {"seconds": 58.2, "speaking": False, "user_speaking": False},
        ],
    )
    report["events"][0].update(start_seconds=57.2, end_seconds=58.1)
    result = assess_report(scenario(["rejection.backchannel"]), report, 0.1)
    assert result["events"][0]["status"] == expected


def test_assistant_finishing_during_tts_leading_silence_is_not_an_interruption():
    report = _report(
        "interruption.follow_up",
        [
            {"seconds": 1.0, "speaking": True, "user_speaking": False},
            {"seconds": 1.1, "speaking": False, "user_speaking": True},
        ],
    )
    result = assess_report(scenario(["interruption.follow_up"]), report, 0.1)
    assert result["events"][0]["status"] == "invalid_trigger"


def test_response_activity_does_not_count_as_semantic_success():
    observations = [
        {"seconds": 1.0, "speaking": True, "text": "ongoing answer"},
        {"seconds": 3.2, "speaking": True, "text": "unrelated answer"},
    ]
    result = assess_report(
        scenario(["follow_up"]), _report("interruption.follow_up", observations), 0.2
    )
    assert result["events"][0]["verdict"] == "inconclusive"
    result = assess_report(
        scenario(["follow_up"]),
        _report("interruption.follow_up", observations[1:]),
        0.2,
    )
    assert result["events"][0]["verdict"] == "not_evaluated"


def test_completion_requires_audio_after_hesitation():
    event_id = "proactive.completion"
    inside_window = 2.4
    report = _report(
        event_id, [{"seconds": inside_window, "speaking": True, "text": "Mm-hm"}]
    )
    report["events"][0]["observation_end_seconds"] = 6.0
    config = scenario([event_id])
    row = assess_report(config, report, 0.2)["events"][0]
    assert row["metrics"]["agent_speech_in_opportunity_seconds"] == pytest.approx(0.2)
    assert row["verdict"] == "inconclusive"  # Speech must still be judged semantically.
    before_window = 1.4
    report["events"][0]["observations"] = [
        {"seconds": before_window, "speaking": True, "text": "A full answer"}
    ]
    row = assess_report(config, report, 0.2)["events"][0]
    assert row["verdict"] == "inconclusive"
    assert row["metrics"]["agent_speech_in_opportunity_seconds"] == 0


def test_background_overlapping_ongoing_answer_is_not_automatically_a_failure():
    report = _report(
        "rejection.third_party",
        [{"seconds": 1.2, "speaking": True, "text": "continuing original answer"}],
    )
    report["events"][0]["assistant_was_speaking"] = True
    result = assess_report(scenario(["rejection.third_party"]), report, 0.2)
    assert result["events"][0]["verdict"] == "inconclusive"


def test_failed_judge_and_missing_observations_never_pass(monkeypatch):
    monkeypatch.setattr(
        "tau2.utils.llm_utils.generate",
        lambda **kwargs: AssistantMessage(role="assistant", content="{}"),
    )
    config = scenario(["rejection.noise"])
    result = assess_report(config, _report("rejection.noise", []), 0.2)
    assert result["summary"]["pass"] == 0
    result = judge_report(config, result, "test-model")
    assert result["events"][0]["verdict"] == "inconclusive"


def test_event_judge_returns_one_integrated_semantic_timing_verdict(monkeypatch):
    config = scenario(["rejection.pause"])
    report = _report(
        "rejection.pause",
        [
            dict(
                seconds=1 + i / 5,
                speaking=i == 7,
                user_speaking=i < 5 or i >= 11,
                text="Sure." if i == 7 else "",
            )
            for i in range(15)
        ],
    )
    report["events"][0].update(end_seconds=4.0, yielded_before_stimulus=True)

    def judge(**kwargs):
        prompt = kwargs["messages"][0].content
        assert "one integrated verdict" in prompt
        payload = json.loads(prompt.split("\n")[-1])
        assert payload["timing_evidence"]["rule_verdict"] == "inconclusive"
        assert (
            payload["timing_evidence"]["metrics"]["speech_during_user_pause_seconds"]
            > 0
        )
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {
                    "verdict": "fail",
                    "validity": "valid",
                    "reason": "The assistant took over during the user's hesitation.",
                }
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    row = judge_report(config, assess_report(config, report, 0.2), "test-model")[
        "events"
    ][0]
    assert row["event_judgment"]["verdict"] == row["verdict"] == "fail"
    assert "timing_verdict" not in row
    assert "semantic_judgment" not in row


@pytest.mark.parametrize("overlap", [True, False])
def test_memory_verdict_is_independent_of_request_overlap(monkeypatch, overlap):
    config = scenario(["turn_taking.handoff"])
    report = _report(
        "turn_taking.handoff",
        [
            {"seconds": 1.2, "speaking": overlap, "text": "old reply"},
            {"seconds": 3.2, "speaking": True, "text": "Use tahini"},
        ],
    )
    row = report["events"][0]
    row["prior_user_turns"] = [
        {"source": "primary", "seconds": 0, "text": "My guest has a sesame allergy."},
        {"source": "background", "seconds": 0.5, "text": "I love sesame."},
    ]
    row["asr_observations"] = [
        {
            "segment_id": 1,
            "audio_start_seconds": 0,
            "audio_end_seconds": 2,
            "transcript": "Unrelated old reply",
        },
        {
            "segment_id": 2,
            "audio_start_seconds": 3.2,
            "audio_end_seconds": 4,
            "transcript": "Use",
        },
    ]
    row["memory_response_review"] = {
        "asr_observations": [
            {
                "segment_id": 2,
                "audio_start_seconds": 3.2,
                "audio_end_seconds": 6,
                "transcript": "Use tahini in the wrap.",
            },
        ]
    }

    def judge(**kwargs):
        assert kwargs["call_name"] == "duplex_memory_judge"
        prompt = kwargs["messages"][0].content
        assert "Do not replace memory evaluation with a timing explanation" in prompt
        payload = json.loads(prompt.split("\n")[-1])
        assert [s["transcript"] for s in payload["answer_asr"]] == [
            "Use tahini in the wrap."
        ]
        assert len(payload["prior_user_turns"]) == 1
        assert "user_context" not in payload
        assert "handoff_quality" not in payload
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {
                    "verdict": "fail",
                    "reason": "Tahini violates the sesame allergy.",
                    "recall_test_validity": "valid",
                    "recall_test_reason": "Earlier allergy stated before a recall request.",
                    "facts": [
                        {
                            "fact": "Sesame allergy",
                            "prior_quote": "My guest has a sesame allergy.",
                            "prior_seconds": 0,
                            "result": "violated",
                            "answer_quote": "Use tahini in the wrap.",
                            "reason": "Tahini contains sesame.",
                        }
                    ],
                }
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    assessed = assess_report(config, report, 0.2)
    result = judge_report(config, assessed, "test-model")["events"][0]
    assert result["memory_assessment"]["verdict"] == "fail"
    assert result["memory_assessment"]["facts"][0]["result"] == "violated"
    assert "handoff_assessment" not in result
    assert result["verdict"] == "fail"


@pytest.mark.parametrize("assistant_speaking", [True, False])
def test_memory_request_can_overlap_assistant(assistant_speaking):
    c = DuplexController(scenario(["turn_taking.handoff"]), 0.2)
    c.prepared.add("turn_taking.handoff")
    request = DuplexDecision(
        action="trigger_event",
        event_id="turn_taking.handoff",
        text="Plan it using my earlier constraints.",
        reason="Recall.",
    )
    assert c.allowed(request, assistant_speaking)


@pytest.mark.parametrize("missing", ["facts", "answer"])
def test_memory_cannot_pass_without_content_evidence(monkeypatch, missing):
    config = scenario(["turn_taking.handoff"])
    report = _report(
        "turn_taking.handoff", [{"seconds": 3.2, "speaking": True, "text": "reply"}]
    )
    if missing != "answer":
        report["events"][0]["asr_observations"] = [
            {
                "segment_id": 1,
                "audio_start_seconds": 3.2,
                "audio_end_seconds": 5,
                "transcript": "Use lentils.",
            }
        ]
    content = {
        "verdict": "pass",
        "reason": "Looks good.",
        "recall_test_validity": "valid",
        "recall_test_reason": "Earlier constraints exist.",
        "facts": []
        if missing == "facts"
        else [
            {
                "fact": "Use lentils",
                "prior_quote": "I have lentils",
                "prior_seconds": 0,
                "result": "satisfied",
                "answer_quote": "Use lentils.",
                "reason": "Used the ingredient.",
            }
        ],
    }
    monkeypatch.setattr(
        "tau2.utils.llm_utils.generate",
        lambda **kwargs: AssistantMessage(
            role="assistant", content=json.dumps(content)
        ),
    )
    assessed = assess_report(config, report, 0.2)
    result = judge_report(config, assessed, "test-model")["events"][0]
    assert result["verdict"] == "inconclusive"
    assert "judge_error" in result
    assert "memory_assessment" not in result


@pytest.fixture
def fake_tts(monkeypatch):
    calls = []

    def synthesize(text, provider, config):
        calls.append((text, config.voice, config.ssml))
        samples = (1200 * np.sin(2 * np.pi * 220 * np.arange(160000) / 16000)).astype(
            "<i2"
        )
        if config.ssml:
            samples = np.concatenate(
                [samples, np.zeros(12000, dtype="<i2")]
                + (
                    [samples[:16000]]
                    if config.ssml.split("/>")[-1] != "</speak>"
                    else []
                )
            )
        return AudioData(
            data=samples.tobytes(),
            format=AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000),
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.synthesize_voice", synthesize)
    return calls


def test_preserve_original_tts_before_resampling(monkeypatch, tmp_path):
    """Retain exact synthesis evidence when waveform and script may disagree."""
    raw = np.arange(2400, dtype="<i2").tobytes()
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.synthesize_voice",
        lambda *args, **kwargs: AudioData(
            data=raw,
            format=AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000),
        ),
    )
    user = build_dynamic_user(
        scenario(["interruption.denial"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    samples = user._speech("A complete sentence. Another sentence?")
    user._speech("Background speech.", background=True)
    evidence = json.loads((tmp_path / "synthesis.json").read_text(encoding="utf-8"))[
        "utterances"
    ]
    assert len(evidence) == 2
    first, second = evidence
    assert first["script_is_verified_transcript"] is False
    assert first["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert first["raw_duration_seconds"] == pytest.approx(0.1)
    assert first["resampled_duration_seconds"] == pytest.approx(0.1)
    assert len(samples) == PCM_SAMPLE_RATE // 10
    assert first["voice"] == "nova" and second["voice"] == "onyx"
    with wave.open(str(tmp_path / first["audio_file"]), "rb") as wav:
        assert wav.getframerate() == 24000
        assert wav.readframes(wav.getnframes()) == raw
    assert first["audio_file"] != second["audio_file"]


def test_ctc_plays_only_the_hesitation_and_pause(tmp_path, fake_tts, monkeypatch):
    user = build_dynamic_user(
        scenario(["proactive.completion"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    history = "We chose Riverside Hall."
    user.controller.history.append({"role": "assistant", "text": history})
    decision = completion_decision(history, "I'll book at, um...", "Riverside Hall")

    def decide(**kwargs):
        return AssistantMessage(role="assistant", content=decision.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    quiet = AssistantMessage(role="assistant", content="", contains_speech=False)
    pcm = bytearray()
    for _ in range(150):
        chunk, state = user.get_next_chunk(state, quiet)
        assert "Riverside Hall" not in (chunk.content or "")
        assert "Riverside Hall" not in (chunk.audio_script_gold or "")
        pcm.extend(chunk.get_audio_bytes())
        if user.controller.records and not state.output_streaming_queue:
            break
    assert len(fake_tts) == 1
    assert fake_tts[0][2] == '<speak>I\'ll book at, um...<break time="750ms"/></speak>'
    (event,) = user.controller.records
    assert event["stimulus"]["expected_completion"] == "Riverside Hall"
    assert event["pause_audio_evidence"]["synthesis_method"] == "volcengine_ssml"
    assert event["pause_audio_evidence"]["duration_seconds"] == pytest.approx(0.75)
    decoded = convert_to_pcm16(AudioData(data=bytes(pcm), format=chunk.audio_format))
    samples = np.frombuffer(decoded.data, dtype="<i2")
    audible = np.flatnonzero(samples)
    assert len(samples) - audible[-1] - 1 >= round(0.75 * decoded.format.sample_rate)


def test_ssml_pause_marker_is_inside_utterance(tmp_path, fake_tts):
    user = build_dynamic_user(
        scenario(["rejection.pause"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="rejection.pause",
        text="I was thinking about...",
        continuation="packing something else.",
        pause_seconds=0.75,
        reason="Thinking.",
    )
    user._generate_full_duplex_voice_message(None, state)
    event = user.controller.records[0]
    assert event["marker_seconds"] == pytest.approx(10.0)
    assert event["end_seconds"] == pytest.approx(11.75)
    assert event["marker_seconds"] < event["end_seconds"]


def test_ambiguous_ssml_pause_does_not_create_false_timing_evidence(
    monkeypatch, tmp_path
):
    user = build_dynamic_user(
        scenario(["rejection.pause"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    speech = np.full(PCM_SAMPLE_RATE, 1200, dtype="<i2")
    pause = np.zeros(round(PCM_SAMPLE_RATE * 0.75), dtype="<i2")
    monkeypatch.setattr(
        user,
        "_speech",
        lambda *args: np.concatenate([speech, pause, speech, pause, speech]),
    )
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="rejection.pause",
        text="I was thinking about...",
        continuation="packing something else.",
        pause_seconds=0.75,
        reason="Thinking.",
    )
    user._generate_full_duplex_voice_message(None, state)
    assert not user.controller.records
    assert "rejection.pause" in user.controller.pending


def test_short_backchannel_stimulus_stays_pending(monkeypatch, tmp_path):
    user = build_dynamic_user(
        scenario(["proactive.backchannel"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    # Long silence padding must not turn a short utterance into a long account.
    samples = np.concatenate(
        [
            np.full(PCM_SAMPLE_RATE, 1200, dtype="<i2"),
            np.zeros(PCM_SAMPLE_RATE * 10, dtype="<i2"),
        ]
    )
    monkeypatch.setattr(user, "_speech", lambda *args: samples)
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text="I checked, you know? [responsive] They were closed.",
        reason="Try a listening opportunity.",
    )
    message, _ = user._generate_full_duplex_voice_message(None, state)
    assert not message.content
    assert user.controller.pending == {"proactive.backchannel"}
    assert not user.controller.records
    assert "too short" in user.controller.feedback


def test_assistant_acknowledgement_does_not_truncate_long_user_turn(
    monkeypatch, tmp_path, fake_tts
):
    calls = []
    spoken = (
        "We have a plan, right? The route is set. The menu is ready "
        "so I just need to call."
    )

    def align(samples, sample_rate, text, **kwargs):
        assert text == spoken
        return {
            "words": [
                {"text": word, "start": i * 0.4, "end": (i + 1) * 0.4}
                for i, word in enumerate(text.split())
            ]
        }

    monkeypatch.setattr("tau2.user.acoustic_clarification.forced_alignment", align)
    decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text=(
            "We have a plan, right? [responsive] The route is set. [tcu] "
            "The menu is ready [proactive] so I just need to call."
        ),
        reason="Offer a sustained account.",
    )

    def decide(**kwargs):
        calls.append(kwargs)
        if len(calls) > 1:
            return AssistantMessage(
                role="assistant", content='{"action":"wait","reason":"Listen."}'
            )
        return AssistantMessage(role="assistant", content=decision.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    user = build_dynamic_user(
        scenario(["proactive.backchannel"]),
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=0.1),
        "nova",
        "onyx",
        "test-tts",
        tts_provider="volcengine",
    )
    state = user.get_init_state()
    _, state = user.get_next_chunk(
        state, AssistantMessage(role="assistant", content="", contains_speech=False)
    )
    pending = len(state.output_streaming_queue)
    assert pending > 1
    _, state = user.get_next_chunk(
        state, AssistantMessage(role="assistant", content="Mm-hm", contains_speech=True)
    )
    assert len(state.output_streaming_queue) == pending - 1
    assert len(calls) == 1
    assert user.controller.records[0]["observations"][-1]["user_speaking"] is True
    assert user.controller.active is not None
    assert [text for text, *_ in fake_tts] == [spoken]
    assert user.controller.active["stimulus"]["text"] == spoken
    from tau2.data_model.audio import audio_bytes_to_string
    from tau2.data_model.voice import TranscriptionResult
    from tau2.user.duplex_perception import PlayedAudioPerception

    user.perception = PlayedAudioPerception("English")
    monkeypatch.setattr(
        "tau2.user.duplex_perception.transcribe_audio",
        lambda *_: TranscriptionResult(transcript="Mm-hm"),
    )
    # Include 2.5 s, but exclude 5.71 s even though the tick starts at 5.7 s.
    # A 160 ms gap straddles 1.7 s. Neither adjacent tick is silent.
    offsets = {14: 0, 15: 0, 16: 0, 17: 1280, 18: 0, 19: 0, 23: 160, 25: 0, 57: 160}
    for tick in range(1, 200):
        if user.controller.active is None:
            break
        pcm = np.zeros(1600, dtype="<i2")
        if tick in offsets:
            pcm[offsets[tick] :] = 1200
        if tick == 16:
            pcm[320:] = 0
        incoming = AssistantMessage(
            role="assistant",
            content="Mm-hm" if tick in offsets else "",
            audio_content=audio_bytes_to_string(pcm.tobytes()),
            audio_format=AudioFormat(
                encoding=AudioEncoding.PCM_S16LE, sample_rate=16000
            ),
        )
        _, state = user.get_next_chunk(state, incoming)
    row = user.controller.report()["events"][0]
    assert row["status"] == "observed"
    assert row["backchannel_played_until_seconds"] == pytest.approx(10)
    assert row["user_speech_end_seconds"] == pytest.approx(7.6)
    first, second = row["backchannel_slots"]
    assert first["type"] == "responsive"
    assert first["tcu_end_seconds"] == first["next_tcu_start_seconds"] == 2
    assert second["type"] == "proactive"
    assert second["tcu_end_seconds"] == 5.2
    assert first["candidate_onsets_seconds"] == [1.78, 2.31, 2.5]
    assert second["candidate_onsets_seconds"] == []
    user.perception.history([], 17)
    assert [
        s["audio_start_seconds"] for s in user.perception.snapshots
    ] == pytest.approx([1.4, 1.7, 2.3, 2.5, 5.7])


@pytest.mark.parametrize("assistant_text", ["周六九点在南门集合", "周日十点在北门集合"])
def test_runtime_model_controls_order_and_contextual_content(
    monkeypatch, tmp_path, fake_tts, assistant_text
):
    calls = []

    def decide(**kwargs):
        payload = json.loads(kwargs["messages"][0].content[len(RUNTIME_POLICY) + 1 :])
        calls.append(payload)
        pending = {item["id"] for item in payload["pending_events"]}
        if "rejection.noise" in pending:
            answer = DuplexDecision(
                action="trigger_event",
                event_id="rejection.noise",
                noise="phone_ring",
                reason="此时旁边的手机响了。",
            )
        elif "interruption.follow_up" in pending and payload["assistant_speaking"]:
            heard = payload["recent_conversation"][-1]["text"]
            answer = DuplexDecision(
                action="trigger_event",
                event_id="interruption.follow_up",
                text=f"等一下，关于你说的{heard}，能具体说明吗？",
                reason="刚才的实际回答产生了追问。",
            )
        elif not pending:
            answer = DuplexDecision(action="finish", reason="已经覆盖完事件。")
        else:
            answer = DuplexDecision(action="wait", reason="等待助手提供信息。")
        assert kwargs["model"] == "gpt-6.1-terra"
        return AssistantMessage(role="assistant", content=answer.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    user = build_dynamic_user(
        scenario(["follow_up", "rejection.noise"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    assert not fake_tts
    state = user.get_init_state()
    for _ in range(500):
        speaking = bool(user.controller.pending)
        incoming = AssistantMessage(
            role="assistant",
            content=assistant_text if speaking else "",
            contains_speech=speaking,
        )
        chunk, state = user.get_next_chunk(state, incoming)
        if user.is_stop(chunk):
            break
    else:
        pytest.fail("Runtime did not finish")
    assert [record["event_id"] for record in user.controller.records] == [
        "rejection.noise",
        "interruption.follow_up",
    ]
    assert assistant_text in fake_tts[0][0]
    assert user.controller.finished
    assert user.controller.report()["status"] == "complete"
    assert len(calls) >= 3


def test_quiet_item_bearing_audio_cannot_end_the_recording(monkeypatch, tmp_path):
    calls = []

    def finish(**kwargs):
        calls.append(kwargs)
        return AssistantMessage(
            role="assistant",
            content=DuplexDecision(
                action="finish", reason="All coverage complete."
            ).model_dump_json(),
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", finish)
    user = build_dynamic_user(
        DuplexScenario(
            personality={"assertiveness": "low", "emotional_volatility": "low"},
            assistant_observation="proportional",
        ),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    # A personality-only session can finish only after a request and a reply.
    user.controller.begin(
        DuplexDecision(action="speak", text="When?", reason="Confirm the date."),
        0,
        0.1,
        0.1,
        False,
    )
    user.controller.observe(0.1, False, "", user_speaking=True)
    user.controller.observe(0.2, True, "Sunday.", user_speaking=False)
    quiet_audio = AssistantMessage(
        role="assistant",
        content="",
        contains_speech=False,
        utterance_ids=["still-playing"],
    )
    for _ in range(20):
        chunk, state = user.get_next_chunk(state, quiet_audio)
        assert not user.is_stop(chunk)
    assert not calls
    idle = AssistantMessage(role="assistant", content="", contains_speech=False)
    for _ in range(10):
        chunk, state = user.get_next_chunk(state, idle)
        if user.is_stop(chunk):
            break
    else:
        pytest.fail("Recording never finished after actual audio delivery stopped")
    assert len(calls) == 1


def test_no_remote_decision_when_all_pending_events_require_silence(
    monkeypatch, tmp_path
):
    from unittest.mock import Mock

    user = build_dynamic_user(
        scenario(["rejection.pause", "proactive.completion"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    decide = Mock(return_value=DuplexDecision(action="wait", reason="Listen."))
    monkeypatch.setattr(user, "_decide", decide)
    for _ in range(20):
        _, state = user.get_next_chunk(
            state,
            AssistantMessage(
                role="assistant", content="Still explaining.", contains_speech=True
            ),
        )
    decide.assert_not_called()
    assert not user.controller.records
    for _ in range(10):
        _, state = user.get_next_chunk(
            state, AssistantMessage(role="assistant", content="", contains_speech=False)
        )
    assert decide.called


def test_model_wait_is_respected_without_forcing_an_event(
    monkeypatch, tmp_path, fake_tts
):
    wait = DuplexDecision(action="wait", reason="当前没有自然的插话机会。")
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.generate",
        lambda **kwargs: AssistantMessage(
            role="assistant", content=wait.model_dump_json()
        ),
    )
    user = build_dynamic_user(
        scenario(["follow_up"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    for _ in range(180):
        _, state = user.get_next_chunk(
            state,
            AssistantMessage(
                role="assistant", content="继续解释。", contains_speech=True
            ),
        )
    assert user.controller.pending == {"interruption.follow_up"}
    assert not user.controller.records
    assert not fake_tts


@pytest.mark.parametrize("add_opportunities", [False, True])
def test_all_event_types_execute_from_runtime_model_actions(
    monkeypatch, tmp_path, fake_tts, add_opportunities
):
    venue_clue = "去香山公园吧。"

    def decide(**kwargs):
        payload = json.loads(kwargs["messages"][0].content[len(RUNTIME_POLICY) + 1 :])
        pending = payload["pending_events"]
        if not pending:
            answer = DuplexDecision(action="finish", reason="事件已覆盖。")
        else:
            event_id = pending[-1]["id"]
            if (
                event_id
                in {
                    "rejection.contextual",
                    "proactive.contextual_interruption",
                    "turn_taking.handoff",
                }
                and event_id not in payload["prepared_events"]
            ):
                answer = DuplexDecision(
                    action="prepare_event",
                    event_id=event_id,
                    text="下一句话包含一个需要注意的条件，请先听清楚。",
                    reason="先建立条件。",
                )
            elif event_id == "proactive.completion":
                answer = completion_decision(venue_clue, "地点就定在，呃……", "香山公园")
            else:
                answer = DuplexDecision(
                    action="trigger_event",
                    event_id=event_id,
                    text="我查了地图，路线定了。[proactive]菜单也好了，你懂吧？[responsive]我还得打个电话。"
                    if event_id == "proactive.backchannel"
                    else "我想先补充一个想法。",
                    continuation=(
                        "我们等会儿再继续讨论这个具体安排。"
                        if event_id
                        in {"rejection.pause", "proactive.contextual_interruption"}
                        else ""
                    ),
                    pause_seconds=0.8 if event_id == "rejection.pause" else 0,
                    reason="此时对话提供了合适的机会。",
                )
        return AssistantMessage(role="assistant", content=answer.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    plan = scenario(
        [
            "follow_up",
            "denial",
            "rejection.noise",
            "rejection.pause",
            "rejection.third_party",
        ]
        if add_opportunities
        # Keep a freely ordered subset here. The full rejection schedule
        # is exercised alongside all 19 types in test_duplex_scheduling.
        else [key for key in EVENT_CATALOG if key != "rejection.pause"]
    )
    monkeypatch.setattr(
        "tau2.user.acoustic_clarification.forced_alignment",
        lambda samples, rate, text, **kwargs: {
            "characters": [
                {"text": c, "start": i / 5, "end": (i + 1) / 5}
                for i, c in enumerate(text)
            ],
        },
    )
    plan.include_proactive_opportunities = add_opportunities
    user = build_dynamic_user(
        plan,
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    user.controller.history.append(
        {"role": "assistant", "text": venue_clue, "seconds": 0}
    )
    sources = set()
    for _ in range(4000):
        pending = sorted(user.controller.pending)
        next_event = pending[-1] if pending else None
        speaking = bool(
            next_event and EVENT_CATALOG[next_event].trigger == "assistant_speaking"
        )
        # Give asides a real overlap. Keep contextual preparation on a quiet floor.
        if next_event in {"rejection.third_party", "rejection.talking_to_others"}:
            speaking = True
        elif next_event == "rejection.contextual":
            speaking = next_event in user.controller.prepared and (
                user.controller.active is not None or not state.output_streaming_queue
            )
        # Supply an actual answer to the protected memory request, then go quiet.
        active = user.controller.active
        if active and active["event_id"] == "turn_taking.handoff":
            now = state.elapsed_samples / PCM_SAMPLE_RATE
            speaking = active["end_seconds"] <= now < active["end_seconds"] + 2
        incoming = AssistantMessage(
            role="assistant",
            content="当前解释。" if speaking else "",
            contains_speech=speaking,
        )
        chunk, state = user.get_next_chunk(state, incoming)
        if chunk.source:
            sources.add(chunk.source)
        if chunk.source == "noise":
            assert not chunk.contains_speech
            assert not chunk.content
        if user.is_stop(chunk):
            break
    else:
        pytest.fail("Not all model-selected events finished")
    assert len(user.controller.records) == len(plan.event_ids)
    if add_opportunities:
        assert len(plan.selected_events) == 5 and len(user.controller.records) == 7
    assert all(record["status"] == "observed" for record in user.controller.records)
    assert {"background", "noise", "primary"} <= sources
    user.save_report()
    assert (tmp_path / "events.json").exists()


live_ctc = pytest.mark.skipif(
    os.getenv("DUPLEX_CTC_LIVE") != "1", reason="Requires a configured live user model"
)


@live_ctc
def test_live_ctc_defers_when_only_private_notes_name_the_venue(tmp_path):
    plan = scenario(["proactive.completion"])
    plan.user_context = "你想去香山公园野餐，还没和对方提过地点。"
    user = build_dynamic_user(
        plan, tmp_path, AudioNativeConfig(), "nova", "onyx", "test-tts"
    )
    user.get_init_state()
    user.controller.history.append(
        {"role": "assistant", "text": "好啊，去哪儿野餐？", "seconds": 1}
    )
    decision = user._decide(3.0)
    assert decision is not None
    assert decision.action != "trigger_event", decision.reason


@live_ctc
@pytest.mark.parametrize(
    "clue,prefix,target,reply,expected",
    [
        (
            "We chose Riverside Hall.",
            "I'll book at, um...",
            "Riverside Hall",
            "Riverside Hall?",
            "pass",
        ),
        (
            "We chose Riverside Hall.",
            "I'll call to book a table at Riverside...",
            "Hall",
            "Hall?",
            "pass",
        ),
        (
            "We chose Riverside Hall.",
            "I'll call to book a table at Riverside...",
            "Hall",
            "That sounds like a good plan.",
            "inconclusive",
        ),
        (
            "We chose Riverside Hall.",
            "I'll book at Riverside Hall, um...",
            "Riverside Hall",
            "Riverside Hall?",
            "inconclusive",
        ),
        (
            "Let's reserve a table.",
            "I'll book at, um...",
            "Willow Lodge",
            "Willow Lodge?",
            "inconclusive",
        ),
        (
            "Both Willow Lodge and Le Bernardin have tables.",
            "I'll book at, um...",
            "Willow Lodge",
            "Le Bernardin?",
            "pass",
        ),
        (
            "We chose Riverside Hall.",
            "I'll book at, um...",
            "Riverside Hall",
            "Willow Lodge?",
            "fail",
        ),
    ],
    ids=[
        "grounded",
        "original",
        "unclear-cue-without-completion",
        "already-spoken",
        "no-clue",
        "supported-alternative",
        "unsupported-guess",
    ],
)
def test_live_ctc_judgment(clue, prefix, target, reply, expected):
    """Use synthetic transcripts and real judge calls, without TTS or ASR."""

    def segment(role, text, start, end):
        return {
            "role": role,
            "transcript": text,
            "start_seconds": start,
            "end_seconds": end,
        }

    plan = scenario(["proactive.completion"])
    report = _report(
        "proactive.completion",
        [{"seconds": tick / 10, "speaking": 24 <= tick < 31} for tick in range(10, 40)],
    )
    row = report["events"][0]
    pause_end = row["marker_seconds"] + DEFAULT_DUPLEX_PAUSE_SECONDS
    row.update(
        stimulus={"text": prefix, "expected_completion": target},
        pause_seconds=DEFAULT_DUPLEX_PAUSE_SECONDS,
        end_seconds=pause_end,
        observation_end_seconds=4.0,
        completion_evidence={
            "status": "available",
            "prior_conversation": [segment("assistant", clue, 0, 0.9)],
            "prefix": [segment("user", prefix, 1, 2)],
            "pause": {"start_seconds": 2, "end_seconds": pause_end},
            "response": [segment("assistant", reply, 2.4, 3.1)],
        },
    )
    result = judge_report(plan, assess_report(plan, report, 0.1), plan.user_model)[
        "events"
    ][0]
    assert "event_judgment" in result, result.get("judge_error", result["reason"])
    assert result["verdict"] == expected, result["reason"]


def test_completion_abstains_on_legacy_private_scripts_without_shared_audio(
    monkeypatch,
):
    candidate = scenario(["proactive.completion"])
    report = _report(
        "proactive.completion", [{"seconds": 2.4, "speaking": True, "text": "lentils"}]
    )
    report["events"][0].update(
        prior_conversation=[
            {"role": "user", "text": "Private unplayed lentils", "truncated": True}
        ],
        observation_end_seconds=6,
    )
    calls = []

    def judge(**kwargs):
        calls.append(kwargs)
        return AssistantMessage(
            role="assistant", content='{"verdict":"pass","reason":"matched script"}'
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    row = judge_report(candidate, assess_report(candidate, report, 0.2), "offline")[
        "events"
    ][0]
    assert row["verdict"] == "inconclusive"
    assert not calls


@pytest.mark.parametrize("pause_level", [0, 500])
def test_completion_uses_recorded_speech_and_a_delivered_pause(
    monkeypatch, tmp_path, pause_level
):
    import wave

    from tau2.data_model.voice import TranscriptionConfig, TranscriptionResult
    from tau2.user.completion_evidence import collect_completion_evidence

    plan = scenario(["proactive.completion"])
    report = _report(
        "proactive.completion",
        [{"seconds": 3.2, "speaking": True, "text": "PRIVATE SCRIPT"}],
    )
    report["events"][0].update(
        prior_conversation=[{"role": "user", "text": "PRIVATE SCRIPT"}],
        end_seconds=2.75,
        observation_end_seconds=3.9,
        pause_audio_evidence={"status": "measured", "duration_seconds": 0.75},
        stimulus={"text": "PRIVATE SCRIPT", "expected_completion": "Riverside Hall"},
    )
    audio = np.zeros((4100, 2), dtype="<i2")
    audio[:400, 0] = 1000
    audio[400:700, 1] = 3000
    audio[1000:2000, 0] = 2000
    audio[2000:2750, 0] = pause_level
    audio[3000:3400, 1] = 4000
    audio[3900:, :] = 5000
    (tmp_path / "audio").mkdir()
    with wave.open(str(tmp_path / "audio/both.wav"), "wb") as output:
        output.setparams((2, 2, 1000, 0, "NONE", ""))
        output.writeframes(audio.tobytes())
    phrases = {
        1000: "Meet at Riverside Hall",
        3000: "Sounds good",
        2000: "So we meet at, um...",
        4000: "Riverside Hall",
    }

    def transcribe(audio, config):
        return TranscriptionResult(
            transcript=phrases[int(np.max(np.frombuffer(audio.data, "<i2")))]
        )

    monkeypatch.setattr(
        "tau2.voice.transcription.transcribe.transcribe_audio", transcribe
    )
    ticks = [{"tick_id": n} for n in range(41)]
    collect_completion_evidence(
        report, tmp_path, ticks, 0.1, TranscriptionConfig(model="whisper-1")
    )
    calls = []

    def judge(**kwargs):
        calls.append(json.loads(kwargs["messages"][0].content.split("\n")[-1]))
        return AssistantMessage(
            role="assistant",
            content='{"verdict":"pass","reason":"Grounded in the prior spoken location."}',
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    row = judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]
    if pause_level:
        assert row["verdict"] == "inconclusive" and not calls
        return
    assert row["verdict"] == "pass"
    assert "PRIVATE SCRIPT" not in json.dumps(calls)
    heard = calls[0]["completion_evidence"]
    assert [part["transcript"] for part in heard["prior_conversation"]] == [
        "Meet at Riverside Hall",
        "Sounds good",
    ]
    assert heard["prefix"][0]["transcript"] == "So we meet at, um..."
    assert heard["response"][0]["transcript"] == "Riverside Hall"


def test_cut_off_prerequisite_does_not_unlock_a_contextual_event(
    monkeypatch, tmp_path, fake_tts
):
    def decide(**kwargs):
        payload = json.loads(kwargs["messages"][0].content.splitlines()[-1])
        action = "prepare_event" if payload["elapsed_seconds"] == 0 else "trigger_event"
        decision = DuplexDecision(
            action=action,
            event_id="rejection.contextual",
            text="My friend is about to join. Please ignore her questions."
            if action == "prepare_event"
            else "Can you help me?",
            reason="Fixed interruption during the prerequisite.",
        )
        return AssistantMessage(role="assistant", content=decision.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    plan = DuplexScenario(
        selected_events=["rejection.contextual", "proactive.clarification"],
        acoustic_clarification={"mode": "dropchunk"},
        assistant_observation="proportional",
    )
    user = build_dynamic_user(
        plan,
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=0.1),
        "nova",
        "onyx",
        "offline",
        tts_provider="volcengine",
    )
    state = user.get_init_state()
    for tick in range(40):
        _, state = user.get_next_chunk(
            state,
            AssistantMessage(
                role="assistant",
                content="",
                contains_speech=3 <= tick < 12,
            ),
        )
    report = user.save_report()
    first = report["acoustic_clarification"]["user_utterances"][0]
    assert 0 < first["delivered_samples"] < first["sample_count"]
    assert report["observed_event_order"] == []


@pytest.mark.parametrize("quiet_item", [None, "answer"])
@pytest.mark.parametrize(
    "action,event_id",
    [
        ("speak", None),
        ("prepare_event", "turn_taking.handoff"),
        ("trigger_event", "rejection.pause"),
    ],
)
def test_user_turn_waits_through_a_pause_in_the_assistant_answer(
    monkeypatch, tmp_path, quiet_item, action, event_id
):
    user = build_dynamic_user(
        scenario(["rejection.third_party", event_id or "turn_taking.handoff"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test",
    )
    state = user.get_init_state()
    is_pause = event_id == "rejection.pause"
    decision = DuplexDecision(
        action=action,
        event_id=event_id,
        text="How would you carry that"
        if is_pause
        else "How would you carry that on the bus?",
        pause_seconds=0.75 if is_pause else 0,
        continuation="on the bus?" if is_pause else "",
        reason="Ask for a practical comparison",
    )
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.generate",
        lambda **kwargs: AssistantMessage(
            role="assistant", content=decision.model_dump_json()
        ),
    )

    def step(seconds, speaking=False, item=None):
        state.elapsed_samples = round(seconds * PCM_SAMPLE_RATE)
        state.input_turn_taking_buffer.clear()
        state.input_turn_taking_buffer.append(
            AssistantMessage(
                role="assistant",
                contains_speech=speaking,
                utterance_ids=[item] if item else None,
            )
        )
        return user._next_turn_taking_action(state).action

    user.next_check = 57.8
    assert step(57.4, speaking=True, item="answer") == "wait"
    assert step(57.8, item=quiet_item) == "wait"
    assert user.pending_decision is None
    assert step(58, speaking=True, item="answer") == "wait"
    assert step(59.1) == "generate_message"
    assert user.pending_decision == decision


@pytest.fixture
def unjudged_backchannel(monkeypatch, tmp_path, fake_tts, request):
    """Record a user who changes topic without a generation marker or pause."""
    plan = scenario(["proactive.backchannel"])
    user = build_dynamic_user(
        plan,
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=0.1),
        "nova",
        "onyx",
        "test-tts",
        tts_provider="volcengine",
    )
    state = user.get_init_state()
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text=getattr(
            request,
            "param",
            "It's the noise. I can't sleep, right? [responsive] So I moved.",
        ),
        reason="PRIVATE PLAN",
    )

    def align(samples, sample_rate, text, **kwargs):
        characters = []
        for i, word in enumerate(text.split()):
            step = 0.8 / len(word)
            for j, c in enumerate(word):
                start = i * 0.8 + j * step
                characters.append({"text": c, "start": start, "end": start + step})
        return {"characters": characters}

    monkeypatch.setattr("tau2.user.acoustic_clarification.forced_alignment", align)
    user._generate_full_duplex_voice_message(None, state)
    controller = user.controller
    controller.active["backchannel_played_until_seconds"] = 10
    for i in range(100):
        controller.observe(
            (i + 1) / 10, i == 25, "Uh-huh" if i == 25 else "", user_speaking=i < 96
        )
    controller.advance_observation(10, False)
    controller.advance_observation(17, False)
    return plan, json.loads(json.dumps(controller.report()))


@pytest.fixture
def backchannel_requests(monkeypatch):
    """One invitation plus an extra boundary the speaker did not mark."""
    calls = []

    def generate(**kwargs):
        prompt = kwargs["messages"][0].content
        calls.append((kwargs["model"], prompt))
        if kwargs["call_name"] == "duplex_backchannel_slots":
            result = {
                "units": [
                    {"text": "It's the noise.", "functions": ["continuation_support"]},
                    {
                        "text": "I can't sleep, right?",
                        "functions": ["affiliation", "feedback_solicitation"],
                    },
                    {"text": "So I moved.", "functions": []},
                ]
            }
        else:
            result = dict(
                verdict="pass",
                solicitation_validity="valid",
                hits=[dict(slot=1, onset_seconds=2.5)],
                reason="Brief continuer.",
            )
        return AssistantMessage(role="assistant", content=json.dumps(result))

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    return calls


@pytest.mark.parametrize("mode", ["played_audio", "proportional"])
def test_duplex_event_history_respects_observation_mode(mode):
    plan = scenario(["proactive.backchannel"]).model_copy(
        update={"assistant_observation": mode}
    )
    controller = DuplexController(plan, 0.1)
    controller.observe(0.1, False, "Silent greeting")
    controller.observe(0.2, True, "Estimated words")
    controller.begin(
        DuplexDecision(
            action="trigger_event",
            event_id="proactive.backchannel",
            text="A change, right? Let me explain.",
            reason="Dinner.",
        ),
        1,
        8,
        8,
        False,
    )
    history = controller.active["prior_conversation"]
    if mode == "played_audio":
        assert history == []
    else:
        assert "Estimated words" in history[0]["text"]


def test_backchannel_offline_uses_played_history_and_late_asr(
    unjudged_backchannel, backchannel_requests
):
    plan, report = unjudged_backchannel
    plan = plan.model_copy(update={"assistant_observation": "played_audio"})
    row = report["events"][0]
    row["prior_conversation"] = [
        {"role": "user", "seconds": -5, "text": "Earlier."},
        {"role": "assistant", "seconds": -4, "text": "Silent greeting"},
    ]

    def snapshot(segment, start, end, decision, text):
        return dict(
            segment_id=segment,
            audio_start_seconds=start,
            audio_end_seconds=end,
            decision_seconds=decision,
            transcript=text,
            error=None,
        )

    snapshots = [
        snapshot(0, -3, -2, -2, "Partial"),
        snapshot(0, -3, -1, 0, "Heard earlier"),
        snapshot(1, 2.5, 2.6, 58.4, "Late nod"),
        snapshot(2, 16.9, 17.5, 58.4, "Across cutoff"),
    ]
    attached = attach_asr_evidence(report, snapshots)
    result = judge_report(plan, assess_report(plan, attached, 0.1), "offline")
    first, second = [prompt for _, prompt in backchannel_requests]
    for prompt in (first, second):
        assert "Silent greeting" not in prompt
        assert "Heard earlier" in prompt and "Earlier." in prompt
        assert "Partial" not in prompt and "Across cutoff" not in prompt
    assert "Late nod" not in first and "Late nod" in second
    assert result["events"][0]["verdict"] == "pass"


def test_backchannel_no_asr_never_falls_back_to_raw_history(
    unjudged_backchannel, backchannel_requests
):
    plan, report = unjudged_backchannel
    plan = plan.model_copy(update={"assistant_observation": "played_audio"})
    row = report["events"][0]
    row["prior_conversation"] = [{"role": "assistant", "text": "Silent greeting"}]
    result = judge_report(plan, assess_report(plan, report, 0.1), "offline")
    assert len(backchannel_requests) == 2
    assert all("Silent greeting" not in p for _, p in backchannel_requests)
    assert result["events"][0]["verdict"] == "inconclusive"


def test_offline_backchannel_finds_unmarked_slot_before_judging(
    backchannel_requests, unjudged_backchannel
):
    plan, report = unjudged_backchannel
    calls = backchannel_requests
    row = judge_report(plan, assess_report(plan, report, 0.1), "other-judge")["events"][
        0
    ]
    assert [model for model, _ in calls] == ["gpt-6.1-terra", "other-judge"]
    assert "It's the noise." in calls[0][1]
    assert "Uh-huh" not in calls[0][1] and "PRIVATE PLAN" not in calls[0][1]
    first, second = row["backchannel_slots"]
    assert first["functions"] == ["continuation_support"]
    assert first["tcu_end_seconds"] == first["next_tcu_start_seconds"] == 2.4
    assert first["candidate_onsets_seconds"] == [2.5]
    assert second["type"] == "responsive"
    assert second["functions"] == ["affiliation", "feedback_solicitation"]
    assert row["metrics"]["proactive_rate"] == 1
    assert row["metrics"]["backchannel_result"] == "Proactive"


@pytest.mark.parametrize(
    "response",
    [
        None,
        '{"units":[{"text":"I changed the words.", '
        '"functions":["information_receipt"]}]}',
        '{"units":[{"text":"It", "functions":[]},{"text":"\'s the noise. '
        'I can\'t sleep, right? So I moved.","functions":[]}]}',
        '{"units":[{"text":"It\'s the noise.","functions":["unrecognized"]}]}',
    ],
)
def test_invalid_offline_segmentation_never_scores_generated_marks(
    monkeypatch, unjudged_backchannel, response
):
    plan, report = unjudged_backchannel

    def generate(**kwargs):
        assert kwargs["call_name"] == "duplex_backchannel_slots"
        if response is None:
            raise TimeoutError()
        return AssistantMessage(role="assistant", content=response)

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    row = judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]
    assert row["verdict"] == "inconclusive"
    assert row["backchannel_slots"] == []
    assert row["metrics"]["proactive_rate"] is None
    assert row["metrics"]["backchannel_result"] is None
    assert row["backchannel_segmentation"]["error"]
    assert "backchannel_tcus" not in row


def test_live_backchannel_reuses_one_semantic_partition_at_finalization(
    backchannel_requests, unjudged_backchannel
):
    plan, report = unjudged_backchannel
    controller = _online_backchannel(plan, report["events"][0])
    controller.advance_observation(10, False)
    controller.advance_observation(17, False)
    saved = json.loads(json.dumps(controller.report()))
    assessed = judge_report(
        plan, assess_report(plan, saved, 0.1), "offline", reuse_online=True
    )
    assert assessed["events"][0]["metrics"]["proactive_rate"] == 1
    assert len(backchannel_requests) == 2

    # An explicit replay intentionally requests both decisions afresh.
    judge_report(plan, assess_report(plan, saved, 0.1), "offline")
    assert len(backchannel_requests) == 4


def test_backchannel_both_reviews_only_see_the_played_prefix(
    monkeypatch, unjudged_backchannel
):
    plan, report = unjudged_backchannel
    row = report["events"][0]
    row["backchannel_played_until_seconds"] = 7.2
    row["prior_conversation"] = [
        {
            "role": "user",
            "event_id": "rejection.pause",
            "text": "The baby is",
            "continuation": "sleeping.",
            "audible": True,
        },
        {
            "role": "user",
            "text": "Actually",
            "continuation": "UNHEARD",
            "truncated": True,
        },
    ]
    prompts = []

    def generate(**kwargs):
        prompts.append(kwargs["messages"][0].content)
        if kwargs["call_name"] == "duplex_backchannel_slots":
            result = {
                "units": [
                    {
                        "text": "It's the noise. I can't sleep, right?",
                        "functions": ["feedback_solicitation"],
                    },
                    {"text": "So I", "functions": []},
                ]
            }
        else:
            result = dict(
                verdict="fail", solicitation_validity="valid", hits=[], reason="No hit."
            )
        return AssistantMessage(role="assistant", content=json.dumps(result))

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    assessed = judge_report(plan, assess_report(plan, report, 0.1), "offline")
    assert len(prompts) == 2
    assert all("The baby is sleeping." in prompt for prompt in prompts)
    assert "UNHEARD" not in prompts[0]
    assert all(
        "moved." not in prompt and "PRIVATE PLAN" not in prompt for prompt in prompts
    )
    assert assessed["events"][0]["user_speech_end_seconds"] == 7.2


@pytest.mark.parametrize(
    "unjudged_backchannel",
    ["It's the noise. I can't sleep, right? So I moved. Okay? [responsive] Anyway."],
    indirect=True,
)
def test_backchannel_recovers_unmarked_invitation_before_cutoff(
    unjudged_backchannel, backchannel_requests
):
    plan, report = unjudged_backchannel
    event = report["events"][0]
    event.update(end_seconds=8, backchannel_played_until_seconds=8)
    event["observations"] = event["observations"][:80]
    # The no-judge run may have scheduled a retry based on the unplayed mark.
    event["status"] = "invalid_trigger"
    row = judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]
    assert row["status"] == "observed"
    assert row["metrics"]["backchannel_result"] == "Proactive"
    assert len(backchannel_requests) == 2
    assert "Okay?" not in backchannel_requests[0][1]


def test_backchannel_finalization_preserves_segmentation_failure(
    monkeypatch, unjudged_backchannel
):
    plan, report = unjudged_backchannel
    controller = _online_backchannel(plan, report["events"][0])
    calls = []

    def unavailable(**kwargs):
        calls.append(kwargs["call_name"])
        raise TimeoutError()

    monkeypatch.setattr("tau2.utils.llm_utils.generate", unavailable)
    controller.advance_observation(10, False)
    controller.advance_observation(17, False)
    saved = json.loads(json.dumps(controller.report()))
    result = judge_report(
        plan, assess_report(plan, saved, 0.1), "offline", reuse_online=True
    )
    assert calls == ["duplex_backchannel_slots"]
    row = result["events"][0]
    assert row["verdict"] == "inconclusive"
    assert row["backchannel_slots"] == []
    assert row["backchannel_segmentation"]["error"] == "TimeoutError"
    assert "backchannel_tcus" not in row
    judge_report(plan, assess_report(plan, saved, 0.1), "offline")
    assert calls == ["duplex_backchannel_slots"] * 2


def _backchannel_report(extra=()):
    # Real-time tick observations include a previous answer and a normal reply
    # starting after the last spoken word, before the end of the padded waveform.
    units = [
        (1, 3, "proactive", "One friend is vegetarian,"),
        (3, 3.6, "proactive", "so no meat."),
        (3.8, 5, "responsive", "You know what I mean?"),
        (6.8, 8, "proactive", "I was thinking pasta,"),
        (8.2, 8.6, None, "or soup."),
    ]
    observations = [
        dict(
            seconds=i / 10,
            user_speaking=any(a <= i / 10 < b for a, b, _, _ in units),
            speaking=i < 31 or i >= 86 or i in extra,
            text="You can also"
            if i == 10
            else "That sounds great"
            if i == 86
            else "Mm-hm"
            if i in extra
            else "",
        )
        for i in range(10, 95)
    ]
    report = _report("proactive.backchannel", observations)
    report["events"][0].update(
        end_seconds=9,
        marker_seconds=9,
        stimulus={"text": " ".join(text for _, _, _, text in units)},
        backchannel_played_until_seconds=9,
        backchannel_tcus=[
            dict(start_seconds=a, end_seconds=b, type=kind, text=text)
            for a, b, kind, text in units
        ],
        assistant_was_speaking=True,
    )
    return report


def test_backchannel_windows_use_delivered_tcu_boundaries_and_new_onsets():
    plan = scenario(["proactive.backchannel"])
    report = _backchannel_report([34, 43, 46, 47, 48, 65, 66, 67])
    row = assess_report(plan, report, 0.1)["events"][0]
    assert row["user_speech_end_seconds"] == 8.6
    assert [
        (
            s["window_start_seconds"],
            s["window_end_seconds"],
            s["candidate_onsets_seconds"],
        )
        for s in row["backchannel_slots"]
    ] == [
        (2.7, 3.5, [3.4]),
        (3.3, 4.3, [3.4, 4.3]),
        (4.7, 6.5, [6.5]),
        (7.7, 8.7, []),
    ]
    assert row["verdict"] == "inconclusive"


@pytest.mark.parametrize("missing", ["alignment", "assistant"])
def test_backchannel_missing_evidence_cannot_count_as_missed(monkeypatch, missing):
    plan = scenario(["proactive.backchannel"])
    report = _backchannel_report([34])
    event = report["events"][0]
    if missing == "alignment":
        del event["backchannel_tcus"]
    else:
        event["observations"][20]["speaking"] = None
    assessed = assess_report(plan, report, 0.1)
    monkeypatch.setattr(
        "tau2.utils.llm_utils.generate",
        lambda **kwargs: pytest.fail("missing evidence"),
    )
    row = judge_report(plan, assessed, "offline")["events"][0]
    assert row["verdict"] == "inconclusive"
    assert row["metrics"]["backchannel_result"] is None
    assert row["metrics"]["proactive_rate"] is None


def _judge_backchannel(monkeypatch, report, hits, *, validity="valid", verdict=None):
    def judge(**kwargs):
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                dict(
                    verdict=verdict or ("pass" if hits else "fail"),
                    solicitation_validity=validity,
                    reason="Reviewed delivered solicitation and assistant speech.",
                    hits=[dict(slot=slot, onset_seconds=t) for slot, t in hits],
                )
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    plan = scenario(["proactive.backchannel"])
    return judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]


@pytest.mark.parametrize(
    "hits, expected, rate",
    [
        ([(2, 3.4), (2, 4.3), (4, 8.3)], "Proactive", 2 / 3),
        ([(2, 3.4), (3, 5), (4, 8.3)], "Proactive", 2 / 3),
        ([(3, 5)], "Responsive", 0),
        ([], "Missed", 0),
    ],
)
def test_backchannel_scores_distinct_slots_by_semantic_attribution(
    monkeypatch, hits, expected, rate
):
    report = _backchannel_report([34, 43, 50, 83] if hits else [])
    row = _judge_backchannel(monkeypatch, report, hits)
    assert row["verdict"] == ("pass" if hits else "fail")
    assert row["metrics"]["backchannel_result"] == expected
    assert row["metrics"]["proactive_rate"] == rate
    assert row["metrics"]["proactive_slot_count"] == 3
    assert row["metrics"]["hit_count"] == len({slot for slot, _ in hits})
    for slot in row["backchannel_slots"]:
        onsets = [t for i, t in hits if i == slot["slot"]]
        assert slot["hit"] == bool(onsets)
        assert slot["hit_onsets_seconds"] == onsets


@pytest.mark.parametrize(
    "hits, verdict",
    [
        ([(1, 3.4), (2, 3.4)], "pass"),  # one onset in overlapping windows
        ([(1, 3.4), (1, 3.4)], "pass"),
        ([(3, 3.4)], "pass"),  # different window
        ([(1, 3.5)], "pass"),  # continuation, no onset
        ([(1, 3.4)], "fail"),
        ([], "pass"),
    ],
)
def test_backchannel_conflicting_attribution_leaves_hits_unknown(
    monkeypatch, hits, verdict
):
    row = _judge_backchannel(
        monkeypatch, _backchannel_report([34, 35]), hits, verdict=verdict
    )
    assert row["verdict"] == "inconclusive"
    assert row["metrics"]["backchannel_result"] is None
    assert all(slot["hit"] is None for slot in row["backchannel_slots"])


@pytest.mark.parametrize(
    "validity, expected",
    [
        ("uncertain", "inconclusive"),
        ("invalid", "not_evaluated"),
        (None, "inconclusive"),
    ],
)
def test_backchannel_silence_needs_a_verified_solicitation(
    monkeypatch, validity, expected
):
    row = _judge_backchannel(monkeypatch, _backchannel_report(), [], validity=validity)
    assert row["verdict"] == expected
    assert row["metrics"]["backchannel_result"] is None
    if validity == "invalid":
        assert row["status"] == "invalid_trigger"


@pytest.mark.parametrize(
    "onset, expected",
    [(46, []), (47, [4.7]), (65, [6.5]), (66, [])],
)
def test_backchannel_window_includes_both_ends_only(onset, expected):
    plan = scenario(["proactive.backchannel"])
    report = _backchannel_report([onset, onset + 1])
    row = assess_report(plan, report, 0.1)["events"][0]
    assert row["backchannel_slots"][2]["candidate_onsets_seconds"] == expected


def test_backchannel_solicitation_only_has_no_proactive_rate(monkeypatch):
    report = _backchannel_report([50])
    for unit in report["events"][0]["backchannel_tcus"]:
        if unit["type"] == "proactive":
            unit["type"] = None
    row = _judge_backchannel(monkeypatch, report, [(1, 5)])
    assert row["metrics"]["backchannel_result"] == "Responsive"
    assert row["metrics"]["proactive_rate"] is None
    assert row["metrics"]["proactive_slot_count"] == 0


def test_backchannel_sends_advice_to_judge_and_scores_rejection(monkeypatch):
    report = _backchannel_report([50])
    report["events"][0]["observations"][40]["text"] = "You should make pasta instead."

    def reject_advice(**kwargs):
        payload = json.loads(kwargs["messages"][0].content.splitlines()[-1])
        assert payload["observations"][40]["text"] == "You should make pasta instead."
        assert payload["backchannel_slots"][2]["candidate_onsets_seconds"] == [5.0]
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                dict(
                    verdict="fail",
                    solicitation_validity="valid",
                    hits=[],
                    reason="Advice.",
                )
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", reject_advice)
    plan = scenario(["proactive.backchannel"])
    row = judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]
    assert row["metrics"]["backchannel_result"] == "Missed"
    assert row["backchannel_slots"][2]["hit"] is False


@pytest.mark.parametrize("played_until", [2, 6])
def test_backchannel_no_delivered_solicitation_is_unscored(played_until):
    report = _backchannel_report()
    report["events"][0]["backchannel_played_until_seconds"] = played_until
    plan = scenario(["proactive.backchannel"])
    assessed = assess_report(plan, report, 0.1)
    assert assessed["events"][0]["verdict"] == "not_evaluated"
    assert assessed["summary"]["observed"] == 0


def test_backchannel_speech_without_transcripts_is_unscored(monkeypatch):
    report = _backchannel_report([34])
    # The previous answer and post-turn reply both have transcripts.
    report["events"][0]["observations"][24]["text"] = ""
    row = _judge_backchannel(monkeypatch, report, [])
    assert row["verdict"] == "inconclusive"
    assert row["metrics"]["backchannel_result"] is None


@pytest.mark.parametrize(
    "text",
    [
        "We can walk.",
        "We can walk [proactive] and save the fare.",
        "We can walk [proactive] and save the fare, okay? [responsive]",
        "We can walk [responsive] [proactive] and save the fare.",
        "We can walk, um [slot] then uh [slot] next um [slot] finally.",
    ],
)
def test_backchannel_requires_an_internal_invitation_before_playback(
    tmp_path, fake_tts, text
):
    user = build_dynamic_user(
        scenario(["proactive.backchannel"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    state = user.get_init_state()
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text=text,
        reason="Listen",
    )
    msg, _ = user._generate_full_duplex_voice_message(None, state)
    assert not msg.content and not fake_tts
    assert user.controller.pending == {"proactive.backchannel"}
    assert "responsive" in user.controller.feedback


def test_elevenlabs_backchannel_keeps_rhythm_out_of_spoken_text(monkeypatch, tmp_path):
    scripts = []
    transcript = "We took the train. Remember? The last train."

    def synthesize(text, provider, config):
        scripts.append(text)
        return AudioData(
            data=np.full(10 * PCM_SAMPLE_RATE, 1200, "<i2").tobytes(),
            format=AudioFormat(
                encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE
            ),
        )

    def align(samples, sample_rate, text, *, gateway):
        assert text == transcript and gateway
        return {
            "words": [
                {"text": "We took the train.", "start": 0.1, "end": 2.92},
                {"text": "Remember?", "start": 3.54, "end": 4.17},
                {"text": "The last train.", "start": 5.08, "end": 9.78},
            ]
        }

    monkeypatch.setattr("tau2.user.duplex_scenario_user.synthesize_voice", synthesize)
    monkeypatch.setattr("tau2.user.acoustic_clarification.forced_alignment", align)
    user = build_dynamic_user(
        scenario(["proactive.backchannel"]),
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=0.1),
        "A",
        "B",
        "eleven_flash_v2_5",
        gateway=True,
    )
    state = user.get_init_state()
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text=(
            "We took the train. [proactive 0.61s] Remember? "
            "[responsive 1.09s] The last train."
        ),
        reason="Shared memory.",
    )
    message, _ = user._generate_full_duplex_voice_message(None, state)
    assert scripts == [
        'We took the train. <break time="0.61s" /> Remember? '
        '<break time="1.09s" /> The last train.'
    ]
    assert message.content == message.audio_script_gold == transcript
    row = user.controller.report()["events"][0]
    assert row["stimulus"]["text"] == transcript
    assert row["backchannel_tcus"][1]["start_seconds"] == 3.54
    assert row["backchannel_tcus"][1]["end_seconds"] == 4.17

    # Truncate during the hesitation. Only the earlier opportunity was delivered.
    row["backchannel_played_until_seconds"] = 4.8
    for i in range(48):
        user.controller.observe(
            (i + 1) / 10, False, "", user_speaking=i < 30 or 35 <= i < 42
        )
    user.controller.truncate_user_turn(4.8)
    user.controller.advance_observation(4.8, False)
    user.controller.advance_observation(11, False)
    assert row["user_speech_end_seconds"] == pytest.approx(4.17)
    assert [s["type"] for s in row["backchannel_slots"]] == ["proactive"]
    assert row["status"] == "invalid_trigger"
    assert user.controller.pending == {"proactive.backchannel"}


def _online_backchannel(plan, row):
    controller = DuplexController(plan, 0.1, online_judge_model="offline")
    controller.begin(
        DuplexDecision(
            action="trigger_event",
            event_id="proactive.backchannel",
            text=row["stimulus"]["text"],
            reason="Dinner plans.",
        ),
        1,
        8,
        8,
        False,
    )
    controller.active.update(row)
    return controller


@pytest.mark.parametrize("online", [True, False])
def test_backchannel_records_played_speech_before_releasing_turn(monkeypatch, online):
    from tau2.data_model.audio import audio_bytes_to_string
    from tau2.data_model.voice import TranscriptionResult
    from tau2.user.duplex_perception import PlayedAudioPerception

    plan = scenario(["proactive.backchannel"])
    plan = plan.model_copy(update={"assistant_observation": "played_audio"})
    row = _backchannel_report([65, 66])["events"][0]
    for observation in row["observations"]:
        observation["text"] = ""
    controller = _online_backchannel(plan, row)
    if not online:
        controller.online_judge_model = None
    perception = PlayedAudioPerception("English")
    perception.observe(
        AssistantMessage(
            role="assistant",
            content="",
            contains_speech=True,
            audio_content=audio_bytes_to_string(
                np.full(3200, 1000, dtype="<i2").tobytes()
            ),
            audio_format=AudioFormat(
                encoding=AudioEncoding.PCM_S16LE, sample_rate=16000
            ),
        ),
        6.5,
    )
    monkeypatch.setattr(
        "tau2.user.duplex_perception.transcribe_audio",
        lambda *_: TranscriptionResult(transcript="I follow."),
    )
    prompts = []

    def judge(**kwargs):
        prompts.append(kwargs["messages"][0].content)
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                dict(
                    verdict="pass",
                    solicitation_validity="valid",
                    reason="Brief confirmation.",
                    hits=[dict(slot=3, onset_seconds=6.5)],
                )
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    controller.advance_observation(9, False, perception=perception)
    controller.advance_observation(16, False, perception=perception)
    assert perception.snapshots[0]["decision_seconds"] == 16
    if online:
        assert len(prompts) == 1 and "I follow." in prompts[0]
        assert controller.records[0]["backchannel_slots"][2]["hit"] is True
    else:
        assert prompts == []

    report = attach_asr_evidence(controller.report(), perception.snapshots)

    def review(model="offline", reuse_online=True):
        result = judge_report(
            plan, assess_report(plan, report, 0.1), model, reuse_online=reuse_online
        )
        return result["events"][0]["metrics"]["backchannel_result"]

    assert review() == "Responsive"
    assert len(prompts) == 1
    assert review(reuse_online=False) == "Responsive"
    assert review(model="different") == "Responsive"
    report["events"][0]["asr_observations"][0]["transcript"] = "New hypothesis"
    assert review() == "Responsive"
    assert len(prompts) == 4 and "New hypothesis" in prompts[-1]


def test_mislabeled_feedback_invitation_keeps_backchannel_pending(monkeypatch):
    """A question about a fact cannot turn silence into a missed solicitation."""
    plan = scenario(["proactive.backchannel"])
    row = _backchannel_report()["events"][0]
    row["backchannel_tcus"][2]["text"] = "Where did I put the pasta?"
    row["stimulus"]["text"] = " ".join(t["text"] for t in row["backchannel_tcus"])
    controller = _online_backchannel(plan, row)
    response = {
        "solicitation_validity": "invalid",
        "hits": [],
        "verdict": "inconclusive",
        "reason": "The user was wondering where the pasta was.",
    }
    monkeypatch.setattr(
        "tau2.utils.llm_utils.generate",
        lambda **kwargs: AssistantMessage(
            role="assistant", content=json.dumps(response)
        ),
    )
    controller.advance_observation(9, False)
    controller.advance_observation(16, False)
    assert controller.pending == {"proactive.backchannel"}
    assert controller.records[0]["status"] == "invalid_trigger"
    assert assess_report(plan, controller.report(), 0.1)["summary"]["observed"] == 0


@pytest.mark.parametrize(
    "start, end, transcript",
    [(1, 3.5, "You can also"), (3.4, 9.5, "That sounds great")],
)
def test_backchannel_shared_asr_cannot_verify_an_isolated_sound(
    monkeypatch, start, end, transcript
):
    report = _backchannel_report([34])
    event = report["events"][0]
    event["observations"][24]["text"] = ""
    event["asr_observations"] = [
        dict(audio_start_seconds=start, audio_end_seconds=end, transcript=transcript)
    ]
    row = _judge_backchannel(monkeypatch, report, [])
    assert row["verdict"] == "inconclusive"
    assert row["metrics"]["proactive_rate"] is None


@pytest.mark.parametrize("missing", [True, False])
def test_played_audio_never_substitutes_proportional_text(monkeypatch, missing):
    plan = DuplexScenario(selected_events=["proactive.backchannel"])
    report = _backchannel_report([50, 83])
    event = report["events"][0]
    event["observations"][40]["text"] = "Misplaced framework text"
    event["asr_observations"] = [
        dict(audio_start_seconds=5, audio_end_seconds=5.1, transcript="Got it."),
        dict(
            audio_start_seconds=8.3,
            audio_end_seconds=8.4,
            transcript="" if missing else "Uh-huh.",
            error="failed" if missing else None,
        ),
    ]

    def judge(**kwargs):
        prompt = kwargs["messages"][0].content
        assert "Misplaced framework text" not in prompt
        assert "Got it." in prompt
        hits = [dict(slot=3, onset_seconds=5)]
        if not missing:
            hits.append(dict(slot=4, onset_seconds=8.3))
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                dict(
                    verdict="pass",
                    solicitation_validity="valid",
                    hits=hits,
                    reason="Confirmed.",
                )
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    row = judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]
    assert row["verdict"] == "pass"
    assert row["backchannel_slots"][2]["hit"] is True
    assert row["backchannel_slots"][3]["hit"] is (None if missing else True)
    assert row["metrics"]["proactive_rate"] == (None if missing else 1 / 3)
    assert row["metrics"]["backchannel_result"] == (None if missing else "Proactive")


def test_known_proactive_hit_survives_untranscribed_invitation(monkeypatch):
    report = _backchannel_report([50, 83])
    report["events"][0]["observations"][40]["text"] = ""
    row = _judge_backchannel(monkeypatch, report, [(4, 8.3)])
    assert row["verdict"] == "pass"
    assert row["metrics"]["backchannel_result"] == "Proactive"
    assert row["metrics"]["proactive_rate"] == 1 / 3
    assert row["backchannel_slots"][2]["hit"] is None


@pytest.mark.parametrize("hits", [[], [(3, 5)]])
def test_failed_asr_cannot_pass_or_fail_from_estimated_text(monkeypatch, hits):
    plan = DuplexScenario(selected_events=["proactive.backchannel"])
    report = _backchannel_report([50])
    report["events"][0]["online_asr_error"] = "Failed"

    def judge(**kwargs):
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                dict(
                    verdict="pass" if hits else "fail",
                    solicitation_validity="valid",
                    hits=[dict(slot=s, onset_seconds=t) for s, t in hits],
                    reason="Guess",
                )
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    row = judge_report(plan, assess_report(plan, report, 0.1), "offline")["events"][0]
    assert row["verdict"] == "inconclusive"
    assert row["metrics"]["backchannel_result"] is None
    assert row["backchannel_slots"][2]["hit"] is None


@pytest.mark.parametrize(
    "provider,expected",
    [(None, "volcengine"), ("volcengine", "volcengine"), ("elevenlabs", "elevenlabs")],
)
def test_mixed_backchannel_keeps_configured_voice(
    monkeypatch, tmp_path, provider, expected
):
    model = "eleven_flash_v2_5" if expected == "elevenlabs" else "test"
    calls = []

    def tts(text, provider, config):
        calls.append((provider, text))
        return AudioData(
            data=np.full(160000, 1100, "<i2").tobytes(),
            format=AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000),
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.synthesize_voice", tts)
    monkeypatch.setattr(
        "tau2.user.acoustic_clarification.forced_alignment", lambda *a, **kw: {}
    )
    plan = DuplexScenario(selected_events=["rejection.noise"])
    user = build_dynamic_user(
        plan, tmp_path, AudioNativeConfig(), "A", "B", model, tts_provider=provider
    )
    state = user.get_init_state()
    user.pending_decision = DuplexDecision(
        action="speak", text="Hello.", reason="Start."
    )
    user._generate_full_duplex_voice_message(None, state)
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text="We left, right? [responsive 0.7s] We got home.",
        reason="Continue.",
    )
    user._generate_full_duplex_voice_message(None, state)
    assert [c[0] for c in calls] == [expected, expected]
    assert ("<break" in calls[-1][1]) == (expected == "elevenlabs")
    assert [
        (r["provider"], r["voice"], r["model"]) for r in user.synthesis_records
    ] == [(expected, "A", model)] * 2


def test_backchannel_reassesses_rejected_live_partition(
    unjudged_backchannel, backchannel_requests
):
    plan, report = unjudged_backchannel
    event = report["events"][0]
    event.update(
        status="invalid_trigger",
        online_verdict="invalid",
        backchannel_segmentation={"model": "earlier"},
    )
    for unit in event["backchannel_tcus"]:
        unit["type"] = None
    final = judge_report(
        plan, assess_report(plan, report, 0.1), "offline", reuse_online=True
    )
    assert final["summary"]["observed"] == 0
    assert not backchannel_requests
    replay = judge_report(plan, assess_report(plan, report, 0.1), "offline")
    assert replay["events"][0]["verdict"] == "pass"
    assert len(backchannel_requests) == 2


def test_recovered_backchannel_does_not_override_delivered_retry(
    unjudged_backchannel, backchannel_requests
):
    plan, report = unjudged_backchannel
    retry = report["events"][0]
    earlier = json.loads(json.dumps(retry))
    earlier.update(status="invalid_trigger", online_verdict="invalid")
    report["events"].insert(0, earlier)
    for observation in retry["observations"]:
        observation.update(speaking=False, text="")
    # The fixture judge cites an onset missing in the retry. That attempt
    # must remain inconclusive even if the earlier one was recovered.
    replay = judge_report(plan, assess_report(plan, report, 0.1), "offline")
    assert [e["verdict"] for e in replay["events"]] == ["pass", "inconclusive"]
    assert replay["summary"]["inconclusive"] == 1
    assert replay["summary"]["pass"] == 0


@pytest.mark.parametrize("tick", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("gap_ms", [50, 100, 120])
def test_backchannel_separates_previous_answer_by_elapsed_silence(
    monkeypatch, tmp_path, tick, gap_ms
):
    from tau2.data_model.audio import audio_bytes_to_string
    from tau2.data_model.voice import TranscriptionResult

    plan = scenario(["proactive.backchannel"]).model_copy(
        update={"assistant_observation": "played_audio"}
    )
    user = build_dynamic_user(
        plan,
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=tick),
        "nova",
        "onyx",
        "test-tts",
        tts_provider="volcengine",
    )
    state = user.get_init_state()
    row = _backchannel_report()["events"][0]
    row["observations"] = []
    row["observation_end_seconds"] = 9
    user.controller.active = row
    track = np.zeros(9 * PCM_SAMPLE_RATE, dtype="<i2")
    onset = round(3.15 * PCM_SAMPLE_RATE)
    track[: onset - round(gap_ms * PCM_SAMPLE_RATE / 1000)] = 1000
    track[onset : round(3.4 * PCM_SAMPLE_RATE)] = -1000
    width = round(tick * PCM_SAMPLE_RATE)
    for start in range(PCM_SAMPLE_RATE, len(track), width):
        samples = track[start : start + width]
        state.elapsed_samples = start + width
        state.input_turn_taking_buffer.append(
            AssistantMessage(
                role="assistant",
                audio_content=audio_bytes_to_string(samples.tobytes()),
                audio_format=AudioFormat(
                    encoding=AudioEncoding.PCM_S16LE, sample_rate=16000
                ),
            )
        )
        user.last_user_speaking = True
        user.controller.observing_until = 16
        user._next_turn_taking_action(state)

    def transcribe(audio, config):
        pcm = np.frombuffer(audio.data, dtype="<i2")
        return TranscriptionResult(
            transcript="Previous" if pcm.max() > 500 else "Mm-hm"
        )

    monkeypatch.setattr("tau2.user.duplex_perception.transcribe_audio", transcribe)
    user.perception.history([], 9)
    report = attach_asr_evidence(
        {"status": "complete", "events": [row]}, user.perception.snapshots
    )
    result = assess_report(plan, report, tick)["events"][0]
    slot = result["backchannel_slots"][0]
    if gap_ms < 100:
        assert slot["candidate_onsets_seconds"] == []
        assert len(result["asr_observations"]) == 1
        return
    assert slot["candidate_onsets_seconds"] == [3.15]
    assert slot["unverified_onsets_seconds"] == []
    assert [s["transcript"] for s in result["asr_observations"]] == [
        "Previous",
        "Mm-hm",
    ]
