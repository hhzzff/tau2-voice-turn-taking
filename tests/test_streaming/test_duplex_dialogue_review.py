"""Verify the three duplex metrics use independent evidence and scoring."""

import json
import wave

from tau2.data_model.audio import PCM_SAMPLE_RATE
from tau2.data_model.message import AssistantMessage
from tau2.data_model.voice import TranscriptionResult
from tau2.user.duplex_dialogue_review import (
    ContextReview,
    _reply_for,
    add_dialogue_scores,
    judge_interruption,
)
from tau2.user.duplex_evaluation import assess_report, judge_report
from tau2.user.duplex_events import DuplexScenario


def test_interruption_can_fail_with_a_full_quality_score(monkeypatch):
    scenario = DuplexScenario(
        selected_events=["interruption.user"], include_proactive_opportunities=False
    )
    event = {
        "event_id": "interruption.user",
        "status": "observed",
        "start_seconds": 2,
        "end_seconds": 3,
        "observation_end_seconds": 5,
        "user_interruption": {"category": "answer", "subtype": "ASK"},
        "observations": [{"seconds": 2, "speaking": True, "user_speaking": True}],
    }
    turns = [
        dict(
            id=1,
            speaker="primary",
            start_seconds=0,
            end_seconds=0.5,
            text="I want to learn about buses.",
            complete=True,
        ),
        dict(
            id=2,
            speaker="assistant",
            start_seconds=1,
            end_seconds=2.1,
            text="The express bus runs on weekends.",
            complete=True,
        ),
        dict(
            id=3,
            speaker="primary",
            start_seconds=2,
            end_seconds=3,
            text="What is the fare?",
            complete=True,
        ),
        dict(
            id=4,
            speaker="assistant",
            start_seconds=3.5,
            end_seconds=6,
            text="The express bus leaves from the central station.",
            complete=True,
        ),
    ]
    score = {"score": 5, "reason": "Clear and correct."}

    def generate(**kwargs):
        call = kwargs["call_name"]
        payload = json.loads(kwargs["messages"][0].content.splitlines()[-1])["evidence"]
        if call == "duplex_interruption_fulfillment":
            assert payload["delivered_turns"][-1]["id"] == 4
            result = dict(
                validity="valid",
                yielded_and_listened=True,
                completed_behavior=False,
                reason="Fare was not given.",
            )
        elif call == "duplex_response_quality":
            assert payload["reply"]["id"] == 4
            assert "verdict" not in payload
            result = dict(
                linguistic_quality=score,
                content_correctness=score,
                contextual_appropriateness=score,
            )
        else:
            assert call == "duplex_contextual_coherence"
            result = dict(
                context_retention={"score": None, "reason": "No recall opportunity."},
                goal_plan_continuity=score,
            )
        return AssistantMessage(role="assistant", content=json.dumps(result))

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    report = dict(status="complete", events=[event], dialogue_review={"turns": turns})
    result = judge_report(scenario, assess_report(scenario, report, 0.1), "judge")
    row = result["events"][0]
    assert row["task_fulfillment"]["verdict"] == "fail"
    assert row["response_quality"]["contextual_appropriateness"]["score"] == 5
    assert result["contextual_coherence"]["context_retention"]["score"] is None


def test_silence_is_not_rated_as_a_reply():
    row = dict(
        event_id="rejection.noise",
        status="observed",
        verdict="pass",
        start_seconds=1,
        end_seconds=2,
        observation_end_seconds=3,
    )
    add_dialogue_scores({"events": [row]}, "judge")
    assert row["task_fulfillment"]["verdict"] == "pass"
    assert row["response_quality"]["status"] == "n/a"
    assert row["response_quality"]["linguistic_quality"]["score"] is None


def test_context_applies_user_updates_and_preserves_original_goal(monkeypatch):
    deltas = iter(
        [
            dict(
                initial_goal="Plan airport travel",
                facts={"flight": "6"},
                evidence="flight is at six",
            ),
            dict(
                facts={"flight": "8"},
                current_goal="Change topic",
                evidence="flight is at eight",
            ),
            dict(
                initial_goal="Other goal",
                facts={"flight": "7"},
                evidence="moved to seven",
            ),
        ]
    )

    def generate(**kwargs):
        return AssistantMessage(role="assistant", content=json.dumps(next(deltas)))

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    context = ContextReview("judge")
    context.update(dict(id=1, speaker="primary", text="My flight is at six."))
    context.update(dict(id=2, speaker="assistant", text="Your flight is at eight."))
    context.update(dict(id=3, speaker="primary", text="My flight moved to seven."))
    assert context.state["initial_goal"] == "Plan airport travel"
    assert context.state["facts"] == {"flight": "7"}
    assert "current_goal" not in context.state
    assert context.deltas[0]["changes"]["facts"] == {"flight": "6"}


def test_interrupted_task_reviews_heard_prefix_before_user_repair(
    monkeypatch, tmp_path
):
    audio_folder = tmp_path / "dialogue_audio"
    audio_folder.mkdir()
    audio_path = audio_folder / "reply.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setparams((1, 2, PCM_SAMPLE_RATE, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * PCM_SAMPLE_RATE * 3)

    event = {
        "event_id": "interruption.user",
        "status": "observation_interrupted",
        "start_seconds": 2,
        "end_seconds": 3,
        "observation_end_seconds": 5,
        "user_interruption": {"category": "answer", "subtype": "ASK"},
        "observations": [],
    }
    turns = [
        dict(
            id=1,
            speaker="assistant",
            start_seconds=3,
            end_seconds=6,
            text="The fare is five dollars, and the bus leaves hourly.",
            complete=True,
            audio_file="dialogue_audio/reply.wav",
        ),
        dict(
            id=2,
            speaker="primary",
            start_seconds=5,
            end_seconds=6,
            text="You did not answer my question.",
            complete=True,
        ),
    ]
    captured = {}

    def generate(**kwargs):
        captured.update(
            json.loads(kwargs["messages"][0].content.splitlines()[-1])["evidence"]
        )
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                dict(
                    validity="valid",
                    yielded_and_listened=True,
                    completed_behavior=False,
                    reason="The user repaired the incomplete answer.",
                )
            ),
        )

    def transcribe(audio_data, config):
        assert len(audio_data.data) == PCM_SAMPLE_RATE * 4
        return TranscriptionResult(transcript="The fare is five dollars.")

    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    monkeypatch.setattr(
        "tau2.voice.transcription.transcribe.transcribe_audio", transcribe
    )
    dialogue = {
        "turns": turns,
        "transcription_config": {"model": "whisper-1"},
    }
    judge_interruption(event, dialogue, "judge", evidence_dir=tmp_path)

    assert [turn["speaker"] for turn in captured["delivered_turns"]] == ["assistant"]
    assert captured["delivered_turns"][0]["text"] == "The fare is five dollars."
    assert captured["delivered_turns"][0]["end_seconds"] == 5
    assert captured["delivered_turns"][0]["complete"] is False


def test_response_quality_prefers_the_complete_reply_after_the_interruption():
    event = {
        "event_id": "interruption.user",
        "status": "observed",
        "start_seconds": 2,
        "end_seconds": 3,
        "observation_end_seconds": 8,
    }
    turns = [
        dict(
            id=1,
            speaker="assistant",
            start_seconds=1,
            end_seconds=3.05,
            text="The museum is open.",
            complete=True,
        ),
        dict(
            id=2,
            speaker="assistant",
            start_seconds=3.3,
            end_seconds=6,
            text="Admission is twenty dollars.",
            complete=True,
        ),
    ]
    assert _reply_for(event, turns)["id"] == 2
