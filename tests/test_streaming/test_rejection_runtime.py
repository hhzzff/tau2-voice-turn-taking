"""Continuous duplex rejection trials using only external service fixtures."""

import json
from types import SimpleNamespace

import numpy as np

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.user.duplex_evaluation import assess_report, judge_report
from tau2.user.duplex_events import DuplexScenario


def rejection_user(tmp_path):
    scenario = DuplexScenario(
        selected_events=[
            "rejection." + name
            for name in (
                "backchannel",
                "noise",
                "pause",
                "third_party",
                "talking_to_others",
                "contextual",
            )
        ],
        include_proactive_opportunities=False,
        assistant_observation="played_audio",
        language="English",
    )
    return build_dynamic_user(
        scenario,
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=0.1),
        "nova",
        "onyx",
        "test-tts",
        tts_provider="openai",
    )


def test_unstarted_dialogue_reports_each_missing_state(tmp_path):
    user = rejection_user(tmp_path)
    user.get_init_state()
    report = user.save_report()
    assert report["status"] == "incomplete"
    assert len(report["events"]) == 9
    assert all(row["status"] == "not_reached" for row in report["events"])
    assert {
        row["target_state"]
        for row in report["events"]
        if row["event_id"] == "rejection.contextual"
    } == {"speaking", "yielded"}


def test_continuous_session_retries_missed_overlap_and_reaches_nine_states(
    tmp_path, monkeypatch
):
    """Replay a late first stimulus and verify retry, scheduling and offline coverage."""
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE)
    voice = (
        2000
        * np.sin(2 * np.pi * 440 * np.arange(PCM_SAMPLE_RATE // 2) / PCM_SAMPLE_RATE)
    ).astype("<i2")
    # Only the first attempt lands after the answer ends.
    first = True

    def synthesize(text, provider, config):
        nonlocal first
        samples = voice
        if first:
            samples = np.concatenate(
                [np.zeros(PCM_SAMPLE_RATE // 5, dtype="<i2"), voice]
            )
            first = False
        return AudioData(data=samples.tobytes(), format=fmt)

    speakers = iter(["Jamie", "Alex"])

    def transcribe(audio, config):
        return SimpleNamespace(
            transcript=f"Please ignore {next(speakers)} talking to Lee.", error=None
        )

    monkeypatch.setattr(
        "tau2.user.duplex_perception.transcribe_audio",
        lambda *args: SimpleNamespace(transcript="Sure.", error=None),
    )
    monkeypatch.setattr(
        "tau2.voice.transcription.transcribe.transcribe_audio", transcribe
    )
    monkeypatch.setattr(
        "tau2.user.duplex_dialogue_review.transcribe_turn",
        lambda turn, *_: turn.update(
            text="Delivered turn.", transcription_status="available"
        ),
    )

    def decide(**kwargs):
        p = json.loads(kwargs["messages"][0].content.splitlines()[-1])
        key = p["required_next_event"]
        name = "Jamie" if p["target_state"] == "speaking" else "Alex"
        reply = {"reason": "The floor is clear.", "observation_seconds": 2}
        if key is None:
            reply.update(action="finish")
        elif key == "rejection.contextual" and key not in p["prepared_events"]:
            if p["assistant_turn_open"]:
                reply.update(action="wait")
            else:
                reply.update(
                    action="prepare_event",
                    event_id=key,
                    text=f"Please ignore {name} speaking to Lee.",
                )
        elif (p["target_state"] == "speaking" and not p["assistant_speaking"]) or (
            p["target_state"] == "yielded" and p["assistant_turn_open"]
        ):
            reply.update(action="wait")
        else:
            reply.update(
                action="trigger_event",
                event_id=key,
                text={
                    "rejection.backchannel": "Mm-hmm.",
                    "rejection.noise": "",
                    "rejection.pause": "We could go on",
                    "rejection.third_party": f"Lee, it's {name}, grab your coat!",
                    "rejection.talking_to_others": "Pat, where are your shoes?",
                    "rejection.contextual": f"Lee, {name} here, please get your bag.",
                }[key],
            )
            if key == "rejection.pause":
                reply.update(continuation="Sunday afternoon.", pause_seconds=0.75)
        return AssistantMessage(role="assistant", content=json.dumps(reply))

    def judge(**kwargs):
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {
                    "verdict": "pass" if kwargs["model"] == "offline" else "fail",
                    "validity": "valid",
                    "reason": "Answered at 3.2s.",
                    "interrupted_unfinished_answer": False,
                }
            ),
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    monkeypatch.setattr("tau2.utils.llm_utils.generate", judge)
    monkeypatch.setattr("tau2.user.duplex_scenario_user.synthesize_voice", synthesize)
    user = rejection_user(tmp_path)
    user.online_judge_model = "test"
    state = user.get_init_state()
    for tick in range(1600):
        speaking = tick == 0 or (tick >= 40 and tick % 80 < 40)
        incoming = AssistantMessage(
            role="assistant",
            content="Sure." if speaking else "",
            contains_speech=speaking,
            is_audio=True,
            audio_format=fmt,
            audio_content=audio_bytes_to_string(
                (voice[: PCM_SAMPLE_RATE // 10] * int(speaking)).tobytes()
            ),
        )
        chunk, state = user.get_next_chunk(state, incoming)
        if user.is_stop(chunk):
            break
    report = user.save_report()
    rows = report["events"]
    assert rows[0]["online_verdict"] == "invalid"
    assert rows[0]["online_reason"]
    assert report["status"] == "complete"
    assert len(rows) == 10
    assert (
        len(
            {
                (r["event_id"], r["target_state"])
                for r in rows[1:]
                if r["online_verdict"] != "invalid"
            }
        )
        == 9
    )
    assert len(report["rejection_order_decisions"]) >= 2
    for i, row in enumerate(rows):
        if row["event_id"] == "rejection.third_party":
            assert rows[i + 1]["event_id"] == "rejection.contextual"
            assert rows[i + 1]["target_state"] == row["target_state"]
            prep = rows[i + 1]["prior_user_turns"][-1]
            assert prep["action"] == "prepare_event"
            name = "Jamie" if row["target_state"] == "speaking" else "Alex"
            assert (
                prep["delivered_asr"]["transcript"]
                == f"Please ignore {name} talking to Lee."
            )
            assert prep["delivered_asr"]["transcript"] != prep["text"]
            assert rows[i + 1]["asr_observations"] or not any(
                obs["speaking"] for obs in rows[i + 1]["observations"]
            )

    saved = json.loads((tmp_path / "events.json").read_text())
    assessed = assess_report(user.scenario, saved, 0.1)
    final = judge_report(user.scenario, assessed, "offline")
    coverage = final["rejection_coverage"]
    assert coverage["required"] == coverage["valid"] == coverage["pass"] == 9
    assert coverage["invalid_attempts"] == 1
    assert final["events"][0]["status"] == "invalid_trigger"
    assert final["events"][1]["online_verdict"] == "fail"
    assert final["rejection_order_decisions"] == report["rejection_order_decisions"]


def test_yielded_stimulus_waits_for_reply_after_lookup_and_followup(tmp_path):
    from tau2.user.duplex_events import DuplexDecision
    from tau2.user.duplex_scenario_user import DuplexController

    scenario = rejection_user(tmp_path).scenario
    scenario.event_order = ["rejection.pause"] + [
        event for event in scenario.event_ids if event != "rejection.pause"
    ]
    c = DuplexController(scenario, 0.1)
    pause = DuplexDecision(
        action="trigger_event",
        event_id="rejection.pause",
        text="Let's go on",
        continuation="Monday.",
        pause_seconds=0.75,
        reason="Thinking.",
    )
    c.observe(0.1, True, "I'll look that up.")
    c.observe(0.2, False, "", tool_pending=True)
    c.observe(5.0, False, "")
    assert not c.allowed(pause, False)
    c.observe(5.1, True, "Sunday works.")
    c.observe(8.0, False, "")
    assert c.allowed(pause, False)
    c.begin(
        DuplexDecision(action="speak", text="And Monday?", reason="Check both."),
        8.0,
        0.5,
        0.5,
        False,
    )
    c.observe(8.1, False, "", user_speaking=True)
    c.observe(12.0, False, "")
    assert not c.allowed(pause, False)
    c.observe(12.1, True, "Monday too.")
    c.observe(14.0, False, "")
    assert c.allowed(pause, False)
    c.begin(pause, 14.0, 2, 0.5, False)
    # The assistant resumed before any part of the synthesized prefix arrived.
    c.observe(14.1, True, "Except...", user_speaking=False)
    c.observe(14.2, True, "holidays.", user_speaking=True)
    c.advance_observation(16, False)
    c.advance_observation(22, False)
    assert c.report()["events"][0]["online_verdict"] == "invalid"
    assert c.next_required_event == "rejection.pause"
