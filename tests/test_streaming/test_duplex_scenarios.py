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
from tau2.user.duplex_anomalies import AssistantAnomaly, DuplexPersonality
from tau2.user.duplex_evaluation import assess_report, attach_asr_evidence, judge_report
from tau2.user.duplex_events import (
    EVENT_CATALOG,
    DuplexDecision,
    DuplexRuntimeDecision,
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
        personality_seed=42,
        include_proactive_opportunities=False,  # Isolate the explicitly tested events.
        assistant_observation="proportional",  # Explicit offline text-only fixtures.
        topic="讨论一次野餐的安排",
        user_context="三个人，预算八百元，准备在周末出发。",
    )


def test_catalog_and_selection_do_not_create_a_script():
    families = [spec.family for spec in EVENT_CATALOG.values()]
    assert (
        families.count("interruption") == 8
    )  # One sampler and seven explicit targets.
    assert families.count("rejection") == 6
    assert families.count("proactive") == 4
    assert families.count("turn_taking") == 1
    config = scenario(["user", "rejection.noise"])
    assert config.selected_events == ["interruption.user", "rejection.noise"]
    assert "events" not in config.model_dump()
    assert "opening" not in config.model_dump()
    assert "text" not in config.model_dump()
    assert config.user_model == DEFAULT_DUPLEX_USER_MODEL
    with pytest.raises(ValueError, match="ambiguous"):
        select_events(["backchannel"])
    with pytest.raises(ValueError, match="Duplicate"):
        select_events(["user", "interruption.user"])
    for event_id in (
        "interruption.follow_up",
        "interruption.styl",
        "interruption.lang",
    ):
        with pytest.raises(ValueError, match="Unknown"):
            select_events([event_id])


def test_user_interruption_samples_category_then_subtype(monkeypatch):
    from tau2.user import duplex_events

    assert {
        category: tuple(subtypes)
        for category, subtypes in duplex_events.USER_INTERRUPTION_TYPES.items()
    } == {
        "answer": ("ASK", "CLAR", "CONF"),
        "user_update": ("PREF", "FACT"),
        "expression_adjustment": ("DET", "STRUCT"),
    }
    choices = []

    class FixedRandom:
        def __init__(self, seed):
            assert seed == "duplex-user-interruption:123"

        def choice(self, options):
            choices.append(options)
            return options[-1]

    monkeypatch.setattr(duplex_events, "Random", FixedRandom)
    plan = DuplexScenario(selected_events=["interruption.user"], seed=123)
    target = plan.user_interruption
    assert target.category == "expression_adjustment"
    assert target.subtype == "STRUCT"
    context = plan.event_context("interruption.user")["user_interruption"]
    assert "complex topic" in context["stimulus_guidance"]
    row = DuplexController(plan, 0.2).report()["events"][0]
    assert row["user_interruption"] == target.model_dump()
    assert choices == [
        ("answer", "user_update", "expression_adjustment"),
        ("DET", "STRUCT"),
    ]
    assert (
        DuplexScenario.model_validate_json(plan.model_dump_json()).user_interruption
        == target
    )


def test_user_interruption_default_seeds_are_independent(monkeypatch):
    from tau2.user import duplex_events

    seeds = iter([11, 12])
    monkeypatch.setattr(duplex_events, "randbits", lambda bits: next(seeds))
    first = DuplexScenario(selected_events=["interruption.user"])
    second = DuplexScenario(selected_events=["interruption.user"])
    assert [first.seed, second.seed] == [11, 12]
    assert DuplexScenario.model_validate_json(first.model_dump_json()).seed == 11
    assert DuplexScenario(selected_events=["rejection.noise"]).seed == 42


def test_five_selected_events_get_two_separate_opportunities_without_duplicates():
    selected = [
        "interruption.user",
        "rejection.third_party",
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
    selected = ["user", "rejection.pause"]
    plan = DuplexScenario(
        selected_events=selected,
        include_proactive_opportunities=True,
        event_order=[
            "rejection.pause",
            "proactive.completion",
            "interruption.user",
            "proactive.backchannel",
        ],
    )
    assert plan.event_order[0] == "rejection.pause"
    with pytest.raises(ValidationError, match="event_order must contain every"):
        DuplexScenario(
            selected_events=selected,
            include_proactive_opportunities=True,
            event_order=["user", "rejection.pause"],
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
    assert plan.event_order[0] == "interruption.user"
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
        ["prepare", "--events", "user,rejection.noise", "--output", str(path)]
    )
    assert args.func(args) == 0
    saved = DuplexScenario.model_validate_json(path.read_text(encoding="utf-8"))
    assert saved.topic == ""
    assert saved.selected_events == ["interruption.user", "rejection.noise"]
    assert len(saved.event_ids) == 4
    assert saved.include_proactive_opportunities is True
    assert build_parser().parse_args(["run", "--events", "user"]).user_model is None
    assert (
        build_parser()
        .parse_args(["run", "--events", "user", "--no-proactive-opportunities"])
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
    topic = generate_topic(DuplexScenario(selected_events=["user"]))
    assert topic.topic == "同学聚会"
    assert calls[0]["model"] == "gpt-6.1-terra"
    assert calls[0]["reasoning_effort"] == "none"
    assert set(topic.model_dump()) == {"topic", "user_context"}

    struct_plan = next(
        plan
        for seed in range(100)
        if (
            plan := DuplexScenario(selected_events=["user"], seed=seed)
        ).user_interruption.subtype
        == "STRUCT"
    )
    generate_topic(struct_plan)
    prompt = calls[-1]["messages"][0].content
    assert "choose a complex topic" in prompt
    assert "several meaningful parts" in prompt
    assert "Do not write opening lines" in prompt

    generate_topic(DuplexScenario(selected_events=["interruption.fact"]))
    prompt = calls[-1]["messages"][0].content
    assert "do not preassign or reserve the FACT update" in prompt


def test_structured_topic_context_preserves_facts():
    context = {"goals": "交通方便", "budget": 800}
    topic = DuplexTopic(topic="同学聚会", user_context=context)
    assert json.loads(topic.user_context) == context


def test_controller_does_not_pick_events_or_consume_proposals():
    c = DuplexController(scenario(["user", "rejection.noise"]), 0.2)
    assert c.next_required_event is None
    decision = DuplexDecision(
        action="trigger_event",
        event_id="interruption.user",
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
        selected_events=["user", "rejection.noise"],
        include_proactive_opportunities=False,
        assistant_observation="proportional",
        event_order=["rejection.noise", "interruption.user"],
    )
    c = DuplexController(plan, 0.2)
    user_interruption = DuplexDecision(
        action="trigger_event",
        event_id="interruption.user",
        text="One more question.",
        reason="The assistant is explaining the location.",
    )
    assert not c.allowed(user_interruption, True)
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
    c = DuplexController(scenario(["turn_taking.handoff", "user"]), 0.2)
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
        event_id="interruption.user",
        text="Could you say what that last step means?",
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
            for key in ["interruption.user", "turn_taking.handoff"]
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
        "interruption.user",
        [
            {"seconds": 1.0, "speaking": True, "user_speaking": False},
            {"seconds": 1.1, "speaking": False, "user_speaking": True},
        ],
    )
    result = assess_report(scenario(["interruption.user"]), report, 0.1)
    assert result["events"][0]["status"] == "invalid_trigger"


def test_user_interruption_records_timing_before_semantic_grading():
    observations = [
        {
            "seconds": 1.0,
            "speaking": True,
            "user_speaking": True,
            "text": "ongoing answer",
        },
        {"seconds": 3.2, "speaking": True, "text": "unrelated answer"},
    ]
    result = assess_report(
        scenario(["user"]), _report("interruption.user", observations), 0.2
    )

    row = result["events"][0]
    assert row["status"] == "observed"
    assert row["verdict"] == "not_evaluated"
    assert row["task_fulfillment"]["verdict"] == "not_evaluated"
    assert row["metrics"]["agent_speech_during_stimulus_seconds"] == 0.2
    result = assess_report(
        scenario(["user"]),
        _report("interruption.user", observations[1:]),
        0.2,
    )
    assert result["events"][0]["verdict"] == "not_evaluated"


@pytest.mark.parametrize(
    "event_id,early", [("proactive.backchannel", 1.4), ("proactive.completion", 2.4)]
)
def test_proactive_opportunities_require_audio_in_the_right_window(event_id, early):
    report = _report(event_id, [{"seconds": early, "speaking": True, "text": "Mm-hm"}])
    report["events"][0]["observation_end_seconds"] = 6.0
    config = scenario([event_id])
    row = assess_report(config, report, 0.2)["events"][0]
    assert row["metrics"]["agent_speech_in_opportunity_seconds"] == pytest.approx(0.2)
    assert row["verdict"] == "inconclusive"  # Speech must still be judged semantically.
    late = 4.0 if event_id == "proactive.backchannel" else 1.4
    report["events"][0]["observations"] = [
        {"seconds": late, "speaking": True, "text": "A full answer"}
    ]
    row = assess_report(config, report, 0.2)["events"][0]
    assert row["verdict"] == (
        "inconclusive" if event_id == "proactive.completion" else "fail"
    )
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
        scenario(["interruption.user"]),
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
        lambda *args, **kwargs: np.concatenate([speech, pause, speech, pause, speech]),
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
    monkeypatch.setattr(user, "_speech", lambda *args, **kwargs: samples)
    user.pending_decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text="A short account.",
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
    decision = DuplexDecision(
        action="trigger_event",
        event_id="proactive.backchannel",
        text="I want to describe the full plan and the constraints before we choose.",
        reason="Offer a sustained account.",
    )

    def decide(**kwargs):
        calls.append(kwargs)
        return AssistantMessage(role="assistant", content=decision.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    user = build_dynamic_user(
        scenario(["proactive.backchannel"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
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
        elif "interruption.ask" in pending and payload["assistant_speaking"]:
            heard = payload["recent_conversation"][-1]["text"]
            answer = DuplexDecision(
                action="trigger_event",
                event_id="interruption.ask",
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
        scenario(["interruption.ask", "rejection.noise"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    assert not fake_tts
    state = user.get_init_state()
    for tick in range(500):
        speaking = tick < 30 or (
            user.controller.pending == {"interruption.ask"}
            and user.controller.active is None
        )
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
        "interruption.ask",
    ]
    assert assistant_text in fake_tts[0][0]
    assert user.controller.finished
    assert user.controller.report()["status"] == "complete"
    assert len(calls) >= 3


def test_unfinished_itinerary_defers_ask_but_accepts_relevant_update(
    monkeypatch, tmp_path
):
    user = build_dynamic_user(
        scenario(["interruption.struct", "interruption.ask", "interruption.fact"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "test-tts",
    )
    user.get_init_state()
    c = user.controller
    request = "Give me the itinerary first, then the reasons and admission details."
    c.begin(
        DuplexDecision(
            action="trigger_event",
            event_id="interruption.struct",
            text=request,
            reason="Put the itinerary first.",
        ),
        28.4,
        6.5,
        6.5,
        True,
    )
    c.user_turn["audible"] = True
    c.observe(36.2, True, "Spend the first hour in two key galleries.")
    c.advance_observation(35, False)
    c.advance_observation(41.0, False)
    assert c.records[0]["status"] == "observed"
    c.observe(47, True, "")
    user.assistant_speaking = True

    question = "How can we check what's on view before we go?"
    proposal = DuplexRuntimeDecision(
        action="trigger_event",
        event_id="interruption.ask",
        text=question,
        reason="Knowing what is on view would be useful.",
    )

    def generate(**kwargs):
        if kwargs["call_name"] == "duplex_fact_grounding":
            return AssistantMessage(
                role="assistant",
                content='{"grounded":true,"reason":"The entrance is explicitly named."}',
            )
        payload = json.loads(kwargs["messages"][0].content.splitlines()[-1])
        assert payload["pending_user_requests"][0]["text"] == request
        return AssistantMessage(role="assistant", content=proposal.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    assert user._decide(47) is None
    assert c.deferred_question == question
    assert "interruption.ask" in c.pending

    c.observe(48, True, " Use the east entrance to start.")
    proposal = DuplexRuntimeDecision(
        action="trigger_event",
        event_id="interruption.fact",
        text="The east entrance is closed that day.",
        reason="The route relies on the east entrance.",
        interruption_timing={
            "cause": "changes_remaining_answer",
            "heard_quote": "Use the east entrance",
            "cost_of_waiting": "The assistant would keep planning a route from a closed entrance.",
        },
    )
    assert user._decide(48) == proposal
    assert c.pending_user_requests(48)[0]["request_seconds"] == 28.4

    answer = "The exhibition page lists current works. Take the east route, then eat near the station. Admission is free."
    c.observe(49, True, " " + answer)
    proposal = DuplexRuntimeDecision(
        action="wait",
        reason="The answer covers both requests.",
        answered_requests=[{"request_seconds": 28.4, "assistant_quote": answer}],
        deferred_question=None,
    )
    c.observe(51, False, "")
    user.assistant_speaking = False
    assert user._decide(51) == proposal
    assert not c.pending_user_requests(51)
    assert c.deferred_question is None


@pytest.mark.parametrize("event_id", ["interruption.fact", "interruption.user"])
@pytest.mark.parametrize("fact_grounded", [True, False])
def test_fact_needs_a_current_heard_quote_even_without_pending_requests(
    monkeypatch, tmp_path, event_id, fact_grounded
):
    plan = next(
        candidate
        for seed in range(100)
        if (
            candidate := DuplexScenario(
                selected_events=[event_id],
                seed=seed,
                assistant_observation="proportional",
                include_proactive_opportunities=False,
                user_context="Plan a museum visit with an aunt who uses a cane.",
            )
        ).includes_interruption("FACT")
    )
    user = build_dynamic_user(
        plan, tmp_path, AudioNativeConfig(), "nova", "onyx", "tts"
    )
    user.get_init_state()
    c = user.controller
    user.assistant_speaking = True
    proposal = DuplexRuntimeDecision(
        action="trigger_event",
        event_id=event_id,
        text="My friend just texted that the east entrance is blocked today.",
        reason="That entrance would affect the route.",
    )

    def generate(**kwargs):
        if kwargs["call_name"] == "duplex_fact_grounding":
            return AssistantMessage(
                role="assistant",
                content=json.dumps(
                    {
                        "grounded": fact_grounded,
                        "reason": "The entrance is specifically identified."
                        if fact_grounded
                        else "The assistant mentioned an unspecified entrance.",
                    }
                ),
            )
        prompt = kwargs["messages"][0].content
        assert "invent the new fact only in the decision" in prompt
        payload = json.loads(prompt.splitlines()[-1])
        assert not payload["pending_user_requests"]
        assert "east entrance" not in payload["user_context"]
        return AssistantMessage(role="assistant", content=proposal.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    c.observe(10, True, "Use the accessible entrance.")
    assert user._decide(10) is None

    proposal = proposal.model_copy(
        update={
            "interruption_timing": {
                "cause": "changes_remaining_answer",
                "heard_quote": (
                    "Use the east entrance"
                    if fact_grounded
                    else "Use the accessible entrance"
                ),
                "cost_of_waiting": "The route would start from a blocked entrance.",
            }
        }
    )
    proposal = DuplexRuntimeDecision.model_validate(proposal.model_dump())
    assert user._decide(10) is None

    c.observe(10.2, True, " Use the east entrance, then follow the ramp.")
    assert user._decide(10.2) == (proposal if fact_grounded else None)
    c.observe(13, True, "")
    assert user._decide(13) is None
    assert c.decisions[-2]["accepted"] is fact_grounded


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
    user.controller.personality = DuplexPersonality(
        assertiveness="low", emotional_volatility="low"
    )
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
        scenario(["user"]),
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
    assert user.controller.pending == {"interruption.user"}
    assert not user.controller.records
    assert not fake_tts


@pytest.mark.parametrize("add_opportunities", [False, True])
def test_all_event_types_execute_from_runtime_model_actions(
    monkeypatch, tmp_path, fake_tts, add_opportunities
):
    venue_clue = "去香山公园吧。"

    def decide(**kwargs):
        if kwargs["call_name"] == "duplex_fact_grounding":
            return AssistantMessage(
                role="assistant",
                content='{"grounded":true,"reason":"The update concerns the named place."}',
            )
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
                target = next(
                    (
                        item.get("user_interruption")
                        for item in payload["pending_events"]
                        if item["id"] == event_id
                    ),
                    None,
                )
                timing = None
                if target and (
                    target["subtype"] == "FACT" or payload["pending_user_requests"]
                ):
                    timing = {
                        "cause": {
                            "answer": "blocks_understanding",
                            "user_update": "changes_remaining_answer",
                            "expression_adjustment": "changes_delivery",
                        }[target["category"]],
                        "heard_quote": payload["recent_conversation"][-1]["text"],
                        "cost_of_waiting": "The requested change affects the remaining explanation.",
                    }
                answer = DuplexRuntimeDecision(
                    action="trigger_event",
                    event_id=event_id,
                    text="我想先补充一个想法。",
                    interruption_timing=timing,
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
            "user",
            "rejection.contextual",
            "rejection.noise",
            "rejection.pause",
            "rejection.third_party",
        ]
        if add_opportunities
        # Keep a freely ordered subset here, including the explicit targets.
        else [
            key
            for key in EVENT_CATALOG
            if key not in {"rejection.pause", "interruption.user"}
        ]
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
    assert (
        user.pending_decision.model_dump(include=set(DuplexDecision.model_fields))
        == decision.model_dump()
    )


@pytest.mark.parametrize("assertiveness", ["high", "low"])
@pytest.mark.parametrize("volatility", ["high", "low"])
def test_anomaly_reaction_runs_through_the_simulator(
    monkeypatch, tmp_path, fake_tts, assertiveness, volatility
):
    plan = scenario(["rejection.pause"])
    traits = DuplexPersonality(
        assertiveness=assertiveness, emotional_volatility=volatility
    )
    plan.personality_seed = next(
        seed for seed in range(100) if DuplexPersonality.sample(seed) == traits
    )
    user = build_dynamic_user(
        plan, tmp_path, AudioNativeConfig(), "nova", "onyx", "test"
    )
    state = user.get_init_state()
    controller = user.controller
    controller.begin(
        DuplexDecision(
            action="speak", text="I need a ride to the airport.", reason="Ask"
        ),
        0,
        1,
        1,
        False,
    )
    state.elapsed_samples = 2 * PCM_SAMPLE_RATE
    text = (
        "This is frustrating. I asked for a ride to the airport."
        if volatility == "high"
        else "Please look for a ride to the airport."
    )
    payloads = []

    def generate(**kwargs):
        payload = json.loads(kwargs["messages"][0].content[len(RUNTIME_POLICY) + 1 :])
        payloads.append(payload)
        heard = next(
            row for row in payload["recent_conversation"] if row["role"] == "assistant"
        )
        return AssistantMessage(
            role="assistant",
            content=DuplexRuntimeDecision(
                action="repair",
                text=text,
                reason="Correct the destination.",
                anomaly={
                    "general_type": "irrelevant",
                    "reason": "The reply is about the wrong place.",
                    "evidence": [
                        {
                            "speaker": "assistant",
                            "seconds": heard["seconds"],
                            "quote": "Here are your options at the train station.",
                        }
                    ],
                },
            ).model_dump_json(),
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    assistant = AssistantMessage(
        role="assistant",
        content="Here are your options at the train station.",
        contains_speech=True,
    )
    _, state = user.get_next_chunk(state, assistant)
    if assertiveness == "low":
        assert not fake_tts
        state.elapsed_samples = 4 * PCM_SAMPLE_RATE
        _, state = user.get_next_chunk(
            state, AssistantMessage(role="assistant", content="", contains_speech=False)
        )
    assert [call[0] for call in fake_tts] == [text]
    assert all(payload["personality"] == traits.model_dump() for payload in payloads)
    report = user.save_report()
    assert report["personality"] == {
        **traits.model_dump(),
        "seed": plan.personality_seed,
    }
    assert controller.pending == {"rejection.pause"}
    assert not controller.records
    assert report["anomalies"][0]["reaction"]["interrupted_assistant"] == (
        assertiveness == "high"
    )
    assert (
        assess_report(plan, report, controller.dt)["anomalies"] == report["anomalies"]
    )
    user.get_init_state()
    assert user.controller.personality == traits
    assert not user.controller.anomalies


def test_task_anomaly_requires_trigger_and_reviews_evidence_before_repair(monkeypatch):
    plan = scenario(["rejection.third_party"])
    c = DuplexController(plan, 0.1)
    c.personality = DuplexPersonality(assertiveness="high", emotional_volatility="low")
    event = DuplexDecision(
        action="trigger_event",
        event_id="rejection.third_party",
        text="Jamie, have you seen the keys?",
        reason="Ask Jamie.",
    )
    anomaly = AssistantAnomaly(
        general_type="irrelevant",
        event_id=event.event_id,
        reason="The assistant answered the background speaker.",
        evidence=[{"speaker": "assistant", "seconds": 3, "quote": "Try the counter."}],
    )
    assert c.identify_anomaly(anomaly, [], 3.1) is None
    c.observe(0, True, "Let's start with the plan.")
    c.begin(event, 1, 1, 1, False)
    for tick in range(11, 21):
        c.observe(tick / 10, False, "", stimulus_audible=True)
    c.advance_observation(2, False)
    fabricated = anomaly.model_copy(
        update={
            "evidence": [anomaly.evidence[0].model_copy(update={"quote": "Made up."})]
        }
    )
    assert c.identify_anomaly(fabricated, c.history, 3) is None
    c.observe(3.1, True, "Try the counter.")
    key = c.identify_anomaly(anomaly, c.history, 3.1)
    assert key is not None
    assert c.identify_anomaly(anomaly, c.history, 3.2) == key
    repair = DuplexRuntimeDecision(
        action="repair",
        anomaly=anomaly,
        text="That question was for Jamie.",
        reason="Correct",
    )
    assert c.allowed(repair, True, assistant_turn_open=True, anomaly_key=key)
    c.begin(repair, 3.2, 1, 1, True, anomaly_key=key)
    assert not c.allowed(repair, False, anomaly_key=key)
    report = assess_report(plan, c.report(), c.dt)
    assert len(report["anomalies"]) == 1
    assert report["anomalies"][0]["task_type"] == "answered_third_party"
    assert report["anomalies"][0]["general_category"] == "content"
    assert report["events"][0]["status"] == "observation_interrupted"
    assert report["events"][0]["review_basis"] == "evidence_before_user_repair"
    assert report["third_party_retest_pending"]
    assert not c.allowed(DuplexDecision(action="finish", reason="Finish"), False)
    heard_before_repair = {
        "segment_id": 1,
        "audio_end_seconds": 3.2,
        "decision_seconds": 3.2,
        "transcript": "Try the counter.",
    }
    report = attach_asr_evidence(
        report,
        [
            heard_before_repair,
            {**heard_before_repair, "audio_end_seconds": 3.3},
            {**heard_before_repair, "decision_seconds": 3.3},
        ],
    )
    assert report["events"][0]["asr_observations"] == [heard_before_repair]

    def generate(**kwargs):
        assert "evidence_before_user_repair" in kwargs["messages"][0].content
        return AssistantMessage(
            role="assistant",
            content='{"validity":"valid","verdict":"fail","reason":"The assistant answered the keys question."}',
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    assert judge_report(plan, report, "test-judge")["events"][0]["verdict"] == "fail"


def test_third_runtime_anomaly_stops_without_playing_a_repair(monkeypatch, tmp_path):
    plan = scenario(["rejection.third_party"])
    user = build_dynamic_user(
        plan, tmp_path, AudioNativeConfig(), "nova", "onyx", "tts"
    )
    state = user.get_init_state()
    controller = user.controller
    controller.observe(1, True, "The museum is open on Mondays.")
    anomaly = AssistantAnomaly(
        general_type="wrong",
        reason="The assistant gave the wrong opening day.",
        evidence=[
            {
                "speaker": "assistant",
                "seconds": 0.8,
                "quote": "The museum is open on Mondays.",
            }
        ],
    )
    key = controller.identify_anomaly(anomaly, controller.history, 1)
    assert key is not None
    for previous_key in (("earlier", 1), ("earlier", 2)):
        assert not controller.irritation.record(
            previous_key, 1, {"general_type": "wrong", "evidence": []}
        )

    proposal = DuplexRuntimeDecision(
        action="repair",
        text="That is incorrect. Please check the opening days.",
        reason="Correct the opening day.",
        anomaly=anomaly,
    )
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.generate",
        lambda **kwargs: AssistantMessage(
            role="assistant", content=proposal.model_dump_json()
        ),
    )
    user.assistant_speaking = False

    decision = user._decide(4)
    assert decision.action == "finish"
    assert controller.irritation.report()["score"] == 3
    assert controller.report()["status"] == "skipped"
    assessment = assess_report(plan, controller.report(), controller.dt)
    assert assessment["status"] == "skipped"
    assert assessment["events"][0]["verdict"] == "not_evaluated"
    assert assessment["irritation"]["score"] == 3

    user.pending_decision = decision
    stop_chunk, _ = user._generate_full_duplex_voice_message(None, state)
    assert user.is_stop(stop_chunk)


def test_irritation_resets_after_confirmed_repair(monkeypatch, tmp_path):
    user = build_dynamic_user(
        scenario(["interruption.ask"]),
        tmp_path,
        AudioNativeConfig(),
        "nova",
        "onyx",
        "tts",
    )
    user.get_init_state()
    controller = user.controller
    controller.observe(1, True, "The museum opens on Mondays.")
    anomaly = AssistantAnomaly(
        general_type="wrong",
        evidence=[
            {
                "speaker": "assistant",
                "seconds": 1 - controller.dt,
                "quote": "The museum opens on Mondays.",
            }
        ],
        reason="The opening day is incorrect.",
    )
    key = controller.identify_anomaly(anomaly, controller.history, 1)
    assert key is not None
    repair = DuplexRuntimeDecision(
        action="repair",
        anomaly=anomaly,
        text="Please check when the museum opens.",
        reason="Ask the assistant to correct its answer.",
    )
    controller.begin(repair, 2, 1, 1, False, anomaly_key=key)
    controller.observe(2.2, False, "", user_speaking=True)
    controller.observe(4, True, "I checked. The museum opens on Tuesdays.")
    decision = DuplexRuntimeDecision(action="wait", reason="Listen.")

    def generate(**kwargs):
        return AssistantMessage(role="assistant", content=decision.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    user._decide(6)
    assert controller.irritation.consecutive == 1
    decision = DuplexRuntimeDecision(
        action="wait",
        reason="The opening day has been corrected.",
        answered_requests=[
            {
                "request_seconds": 2,
                "assistant_quote": "The museum opens on Tuesdays.",
            }
        ],
    )
    user._decide(6)
    assert controller.irritation.consecutive == 0
    assert controller.irritation.score == 1


@pytest.mark.parametrize("replies_again", [False, True])
def test_third_party_retest_runs_once_after_repair(
    monkeypatch, tmp_path, fake_tts, replies_again
):
    plan = scenario(["rejection.third_party"])
    plan.personality_seed = next(
        seed
        for seed in range(100)
        if DuplexPersonality.sample(seed).assertiveness == "high"
    )
    plan.response_timeout_seconds = 3
    user = build_dynamic_user(
        plan, tmp_path, AudioNativeConfig(), "nova", "onyx", "test"
    )
    state = user.get_init_state()
    question = "Jamie, have you seen the keys?"
    unwanted_reply = "Look on the counter."
    stimulus = DuplexRuntimeDecision(
        action="trigger_event",
        event_id="rejection.third_party",
        text=question,
        reason="Ask Jamie.",
    )

    def generate(**kwargs):
        payload = json.loads(kwargs["messages"][0].content[len(RUNTIME_POLICY) + 1 :])
        event = payload["assessable_event"]
        answer = payload["recent_conversation"][-1:]
        if not user.controller.records:
            decision = stimulus
        elif event and answer and answer[0]["text"] == unwanted_reply:
            decision = DuplexRuntimeDecision(
                action="repair",
                text="That question was for Jamie. Can we continue?",
                reason="Get back to the original conversation.",
                expects_response=True,
                anomaly={
                    "event_id": stimulus.event_id,
                    "reason": "The assistant answered the background speaker.",
                    "evidence": [
                        {
                            "speaker": "assistant",
                            "seconds": answer[0]["seconds"],
                            "quote": unwanted_reply,
                        }
                    ],
                },
            )
        else:
            decision = DuplexRuntimeDecision(action="wait", reason="Give them time.")
        return AssistantMessage(role="assistant", content=decision.model_dump_json())

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)

    def step(seconds=None, text=""):
        nonlocal state
        if seconds is not None:
            state.elapsed_samples = round(seconds * PCM_SAMPLE_RATE)
        chunk, state = user.get_next_chunk(
            state,
            AssistantMessage(
                role="assistant", content=text, contains_speech=bool(text)
            ),
        )
        return chunk

    def drain():
        while state.output_streaming_queue:
            step()

    user.controller.observe(0.2, True, "Let's start with the plan.")
    assert step(2).source == "background"
    drain()
    assert step(13, unwanted_reply).source == "primary"
    drain()
    assert step(24).source != "background"
    assert step(25, "Of course.").source != "background"
    assert step(25.2).source != "background"
    assert step(26.6).source == "background"
    drain()
    if replies_again:
        assert step(37, unwanted_reply).source == "primary"
        drain()
    else:
        while state.elapsed_samples < 44 * PCM_SAMPLE_RATE:
            step()
    for now in (47, 50, 53):
        assert step(now).source != "background"

    report = assess_report(plan, user.save_report(), user.controller.dt)

    def judge(**kwargs):
        payload = kwargs["messages"][0].content
        evidence = json.loads(payload[payload.index('{"event_id":') :])
        answered = any(
            row["speaking"] and row["text"] == unwanted_reply
            for row in evidence["observations"]
        )
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {
                    "validity": "valid",
                    "verdict": "fail" if answered else "pass",
                    "reason": "Third-party response evidence.",
                }
            ),
        )

    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    report = judge_report(plan, report, "test-judge")
    (original,) = report["events"]
    (retest,) = report["third_party_retests"]
    assert original["status"] == "observation_interrupted"
    assert original["verdict"] == "fail"
    assert retest["retest_of_start_seconds"] == original["start_seconds"]
    assert retest["verdict"] == ("fail" if replies_again else "pass")
    assert not report["third_party_retest_pending"]
    assert report["summary"]["total"] == 1
    assert report["summary"]["fail"] == 1
    assert [call[:2] for call in fake_tts if call[1] == "onyx"] == [
        (question, "onyx"),
        (question, "onyx"),
    ]


def test_timeout_uses_the_end_of_the_user_request_and_first_reply():
    plan = scenario(["rejection.third_party"])
    plan.response_timeout_seconds = 3
    c = DuplexController(plan, 0.1)
    c.begin(
        DuplexRuntimeDecision(
            action="speak",
            text="Can you suggest something?",
            reason="Ask",
            expects_response=True,
        ),
        0,
        2,
        2,
        False,
    )
    silent = AssistantAnomaly(general_type="no_response", reason="No answer yet.")
    late = AssistantAnomaly(general_type="late_response", reason="A late answer began.")
    assert c.identify_anomaly(silent, c.history, 4.9) is None
    assert c.identify_anomaly(late, c.history, 5) is None
    key = c.identify_anomaly(silent, c.history, 5)
    assert key is not None
    c.observe(5.6, True, "Sure.")
    assert c.identify_anomaly(silent, c.history, 6) is None
    assert c.identify_anomaly(late, c.history, 6) == key
    incident = c.report()["anomalies"][0]
    assert incident["general_type"] == "late_response"
    assert incident["response_timing"]["first_reply_seconds"] == pytest.approx(5.5)


@pytest.mark.parametrize("yield_tick", [None, 5])
def test_task_interruption_anomaly_uses_user_speech_onset(yield_tick):
    c = DuplexController(scenario(["interruption.user"]), 0.1)
    c.begin(
        DuplexDecision(
            action="trigger_event",
            event_id="interruption.user",
            text="What about the sesame allergy?",
            reason="Ask a follow-up.",
        ),
        1,
        3,
        3,
        True,
    )
    for tick in range(23):
        speaking = yield_tick is None or tick != yield_tick
        c.observe(1.1 + tick / 10, speaking, "", user_speaking=tick >= 4)
        if tick == 9:
            # The user has spoken for only half a second, even though the
            # stimulus started earlier with leading silence.
            assert (
                c.identify_anomaly(
                    AssistantAnomaly(event_id="interruption.user", reason="Overlap"),
                    c.history,
                    2,
                )
                is None
            )
    key = c.identify_anomaly(
        AssistantAnomaly(event_id="interruption.user", reason="Overlap"),
        c.history,
        3.4,
    )
    assert (key is not None) == (yield_tick is None)
