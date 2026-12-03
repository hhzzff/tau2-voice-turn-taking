"""Regression coverage for delivered repairs and bounded interruption retries."""

import json

import numpy as np
import pytest
from duplex_runtime_fixture import runtime_json

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator
from tau2.user.duplex_evaluation import assess_report
from tau2.user.duplex_events import DuplexDecision, DuplexScenario
from tau2.user.duplex_irritation import DuplexIrritation
from tau2.user.duplex_scenario_user import RUNTIME_POLICY, DuplexController
from tau2.user.duplex_user_goal import CurrentUserGoal


def test_three_delivered_retries_advance_order_without_new_core_rows(
    monkeypatch, tmp_path, get_environment, base_task
):
    event_order = ["interruption.follow_up", "rejection.noise"]
    plan = DuplexScenario(
        selected_events=event_order,
        event_order=event_order,
        include_proactive_opportunities=False,
        assistant_observation="proportional",
    )
    config = AudioNativeConfig()
    user = build_dynamic_user(plan, tmp_path, config, "nova", "onyx", "test")
    audio_format = AudioFormat(
        sample_rate=PCM_SAMPLE_RATE, encoding=AudioEncoding.PCM_S16LE
    )
    speech = np.full(PCM_SAMPLE_RATE // 2, 3000, dtype="<i2").tobytes()
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.synthesize_voice",
        lambda *_args: AudioData(data=speech, format=audio_format),
    )
    retry_numbers = []

    def decide(**kwargs):
        payload = json.loads(kwargs["messages"][0].content[len(RUNTIME_POLICY) + 1 :])
        retry = payload["interruption_retry"]
        if retry:
            assert retry["original_text"] == "Wait, how much would that cost?"
            assert retry["event_id"] == event_order[0]
            retry_numbers.append(retry["next_retry_number"])
            decision = DuplexDecision(
                action="retry_interruption",
                text="Sorry, could you tell me the cost?",
                reason="I still cannot get a word in to ask the same question.",
            )
        else:
            event = payload["required_next_event"]
            if event == event_order[0] and not payload["assistant_speaking"]:
                event = None
            decision = DuplexDecision(
                action="trigger_event" if event else "wait",
                event_id=event,
                text="Wait, how much would that cost?"
                if event == event_order[0]
                else "",
                observation_seconds=2,
                reason="Follow the conversation.",
            )
        return AssistantMessage(
            role="assistant", content=runtime_json(decision.model_dump_json())
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    assistant = AssistantMessage(
        role="assistant",
        content="The long recommendation continues.",
        is_audio=True,
        contains_speech=True,
        audio_content=audio_bytes_to_string(speech[: 2 * user.chunk_size]),
        audio_format=audio_format,
        utterance_ids=["same-assistant-turn"],
    )

    class ContinuingAgent:
        def create_initial_message(self):
            return assistant

        def get_init_state(self, message_history=None):
            return None

        def get_next_chunk(self, state, participant_chunk=None, tool_results=None):
            return assistant, state

        @staticmethod
        def is_stop(message):
            return False

    orchestrator = FullDuplexOrchestrator(
        domain="mock",
        agent=ContinuingAgent(),
        user=user,
        environment=get_environment(),
        task=base_task,
        tick_duration_seconds=config.tick_duration_seconds,
        pacing="frozen",
    )
    orchestrator.initialize()
    for _ in range(200):
        orchestrator.step()
        if len(user.controller.records) == 2 and user.controller.active is None:
            break
    else:
        pytest.fail("The bench did not continue to the next ordered event")

    report = user.save_report()
    assert retry_numbers == [1, 2, 3]
    assert report["irritation_score"] == 3
    assert report["irritation"]["skipped_tasks"][0]["event_id"] == event_order[0]
    original, _next = report["events"]
    assert original["status"] == "observed"
    assert (
        original["observation_end_seconds"]
        <= report["irritation"]["actions"][1]["start_seconds"]
    )
    assessment = assess_report(plan, report, config.tick_duration_seconds)
    assert assessment["observed_event_order"] == event_order
    assert assessment["summary"]["total"] == 2
    assert assessment["irritation_score"] == 3
    core_only = {k: v for k, v in report.items() if not k.startswith("irritation")}
    assert (
        assessment["summary"]
        == assess_report(plan, core_only, config.tick_duration_seconds)["summary"]
    )


def test_only_submitted_repairs_score_even_after_a_distinct_core_event():
    plan = DuplexScenario(
        selected_events=["rejection.third_party"], include_proactive_opportunities=False
    )
    controller = DuplexController(plan, 0.1)
    core_event = DuplexDecision(
        action="trigger_event",
        event_id="rejection.third_party",
        text="Jamie, where are the keys?",
        reason="The person beside the user is looking for their keys.",
    )
    controller.begin(core_event, 1, 2, 2, True)
    controller.advance_observation(3, False)
    controller.advance_observation(9, False)
    controller.current_goal = CurrentUserGoal(
        objective="Get recommendations for my trip",
        status="needs_repair",
        pending_request="Finish answering my question",
        unresolved_issues=["The assistant replied to the background speaker"],
        evidence=[
            {"speaker": "assistant", "seconds": 10, "quote": "The keys are here."}
        ],
    )
    decision = DuplexDecision(
        action="interrupt_to_repair",
        text="That was someone beside me. Please finish my answer.",
        reason="The assistant is answering the person beside me.",
    )
    assert controller.allowed(decision, True)
    controller.begin(decision, 11, 0.2, 0.2, True)
    first = UserMessage(
        role="user",
        contains_speech=True,
        utterance_ids=["repair"],
        chunk_id=0,
        is_final_chunk=False,
    )
    controller.irritation.bind(first)
    controller.irritation.submitted(first)
    assert controller.report()["irritation_score"] == 0
    final = first.model_copy(update={"chunk_id": 1, "is_final_chunk": True})
    controller.irritation.submitted(final)
    controller.irritation.submitted(final)
    report = controller.report()
    assert report["irritation_score"] == 1
    assert report["irritation"]["actions"][0]["kind"] == "conversation_repair"
    (event,) = report["events"]
    assert event["event_id"] == core_event.event_id and event["status"] == "observed"


def test_brief_pause_is_not_yielding_but_sustained_quiet_ends_retries():
    irritation = DuplexIrritation(tick_seconds=0.1, quiet_seconds=1.0)
    goal = CurrentUserGoal(objective="Get an answer")
    irritation.observe(1, True, ["assistant-original"])
    decisions = [
        DuplexDecision(
            action="trigger_event",
            event_id="interruption.follow_up",
            text="How much?",
            reason="Ask the price.",
        ),
        DuplexDecision(
            action="retry_interruption",
            text="Can you give me the price?",
            reason="Retry the same question.",
        ),
    ]
    for now, decision in zip([1, 2.2], decisions, strict=True):
        irritation.queue(decision, now, 0.1, goal)
        chunk = UserMessage(
            role="user",
            contains_speech=True,
            utterance_ids=[f"u{now}"],
            is_final_chunk=True,
        )
        irritation.bind(chunk)
        irritation.submitted(chunk)
        if now == 1:
            irritation.observe(1.3, False, ["assistant-original"])
            irritation.observe(2.2, True, ["assistant-original"])
            assert irritation.retry_context["next_retry_number"] == 1

    irritation.observe(2.4, False, [])
    irritation.observe(3.4, False, [])
    assert irritation.retry_context is None
    report = irritation.report()
    assert report["irritation_score"] == 1
    assert not report["irritation"]["skipped_tasks"]
    assert report["irritation"]["actions"][-1]["outcome"] == "yielded"
