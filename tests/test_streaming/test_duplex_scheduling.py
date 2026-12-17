"""One continuous mixed scenario, with deterministic speech at the model boundaries."""

import json

import httpx
import numpy as np
import pytest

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
from tau2.user.duplex_evaluation import assess_report
from tau2.user.duplex_events import DuplexScenario

# At 100 ms per tick the assistant speaks in ticks [20, 40) and [64, 80)
# of every 16 s slot, irrespective of the user's proposals or actual output.
OVERLAP = [
    "interruption.follow_up",
    "interruption.denial",
    "interruption.repeat_request",
    "interruption.topic_switch",
    "interruption.correction",
    "interruption.impatience",
    "interruption.shut_up",
    "interruption.clarification",
    "rejection.backchannel",
    "rejection.noise",
]
QUIET = [
    "rejection.pause",
    "proactive.backchannel",
    "proactive.clarification",
    "proactive.completion",
    "proactive.contextual_interruption",
]
DUAL = [
    "rejection.third_party",
    "rejection.talking_to_others",
    "rejection.contextual",
]
ORDER = OVERLAP + QUIET + DUAL + ["turn_taking.handoff"]
TRIALS = ORDER + DUAL
PREPARE = {
    "turn_taking.handoff": "Meet at six.",
    "rejection.contextual": "Ignore my friend.",
    "proactive.contextual_interruption": "Interrupt when I say ready.",
}


def scheduled_decision(payload, either_while_speaking):
    slot, elapsed = divmod(round(payload["elapsed_seconds"] * 10), 160)
    if slot >= len(TRIALS):
        return {"action": "finish"}
    event = TRIALS[slot]
    if slot == 0 and elapsed < 10:
        return {
            "action": "prepare_event",
            "event_id": "turn_taking.handoff",
            "text": PREPARE["turn_taking.handoff"],
        }
    if event in PREPARE and event not in payload["prepared_events"] and elapsed < 10:
        return {"action": "prepare_event", "event_id": event, "text": PREPARE[event]}
    if slot < len(payload["executed_events"]):
        if (
            event in {"rejection.backchannel", "interruption.shut_up"}
            and 48 <= elapsed < 53
        ):
            return {"action": "speak", "text": "A different question."}
        noise_probe = 55
        if event == "rejection.noise" and noise_probe <= elapsed < noise_probe + 5:
            return {"action": "speak", "text": "A different question."}
        if event == "proactive.clarification" and 84 <= elapsed < 99:
            return {"action": "speak", "text": "It was six."}
        return {"action": "wait"}
    # First offer each gated event on the wrong side of a floor transition.
    if event == "turn_taking.handoff":
        onset = 30 if either_while_speaking else 50
        offer = onset <= elapsed < onset + 5
    elif event in OVERLAP or (event in DUAL and slot < len(ORDER)):
        offer = 10 <= elapsed < 15 or 30 <= elapsed < 35
    else:
        offer = (event in QUIET and 30 <= elapsed < 35) or 50 <= elapsed < 55
    if not offer:
        return {"action": "wait"}
    special = {
        "proactive.backchannel": {
            "text": "We walked. [proactive] Remember? [responsive] It rained."
        },
        "rejection.pause": {"pause_seconds": 0.75, "continuation": "One more thing."},
        "proactive.completion": {
            "pause_seconds": 0.75,
            "text": "We are meeting at, um...",
            "expected_completion": "Riverside Hall",
        },
        "proactive.clarification": {
            "text": "At six.",
            "observation_seconds": 4,
            "keywords": [{"text": "six", "occurrence": 0}],
        },
        "proactive.contextual_interruption": {
            "text": "Ready.",
            "continuation": "One more thing.",
        },
    }
    return {
        "action": "trigger_event",
        "event_id": event,
        "text": event,
        "observation_seconds": 2,
        **special.get(event, {}),
    }


@pytest.fixture(
    scope="module", params=[False, True], ids=["quiet-floor", "speaking-floor"]
)
def continuous_session(request, tmp_path_factory):
    """Run all actions on one clock, sharing that recording across all 22 checks."""
    either_while_speaking = request.param
    tmp_path = tmp_path_factory.mktemp("continuous-scheduling")
    monkeypatch = pytest.MonkeyPatch()
    request.addfinalizer(monkeypatch.undo)
    fmt = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE)
    tick_size = PCM_SAMPLE_RATE // 10

    def decide(**kwargs):
        payload = json.loads(kwargs["messages"][0].content.splitlines()[-1])
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {
                    **scheduled_decision(payload, either_while_speaking),
                    "reason": "Fixed timing fixture.",
                }
            ),
        )

    def tts(text, provider, config):
        seconds = {"One more thing.": 3, "We walked. Remember? It rained.": 5}.get(
            text, 1
        )
        amplitude = 2400 if config.voice == "onyx" else 1200
        pcm = np.full(seconds * PCM_SAMPLE_RATE, amplitude, "<i2")
        if seconds == 5:
            pcm[20 * tick_size : 23 * tick_size] = 0
        return AudioData(data=pcm.tobytes(), format=fmt)

    def align(url, **kwargs):
        if kwargs["data"]["text"] == "We walked. Remember? It rained.":
            return httpx.Response(
                200,
                json={
                    "words": [
                        {"text": "We", "start": 0, "end": 0.5},
                        {"text": "walked.", "start": 0.5, "end": 1.25},
                        {"text": "Remember?", "start": 1.25, "end": 2},
                        {"text": "It", "start": 2.3, "end": 3},
                        {"text": "rained.", "start": 3, "end": 5},
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "characters": [
                    {"text": c, "start": i / 10, "end": (i + 1) / 10}
                    for i, c in enumerate("At six.")
                ],
                "words": [],
                "loss": 0.1,
            },
        )

    monkeypatch.setenv("ELEVENLABS_API_KEY", "offline")
    monkeypatch.setattr("httpx.post", align)
    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", decide)
    monkeypatch.setattr("tau2.user.duplex_scenario_user.synthesize_voice", tts)
    plan = DuplexScenario(
        selected_events=ORDER,
        backchannel_min_speech_seconds=4,
        event_order=ORDER,
        language="English",
        assistant_observation="proportional",
        decision_interval_seconds=0.2,
        acoustic_clarification={"mode": "dropchunk"},
    )
    user = build_dynamic_user(
        plan,
        tmp_path,
        AudioNativeConfig(tick_duration_seconds=0.1),
        "nova",
        "onyx",
        "offline",
        tts_provider="openai",
    )
    state = user.get_init_state()
    output, sources = [], []
    for tick in range(len(TRIALS) * 160 + 20):
        phase = (tick - 1) % 160  # The simulator receives the preceding playback tick.
        audible = 20 <= phase < 40 or 64 <= phase < 80
        pcm = np.full(tick_size, 900 if audible else 0, "<i2")
        incoming = AssistantMessage(
            role="assistant",
            content="Riverside Hall." if phase == 20 else "",
            audio_format=fmt,
            audio_content=audio_bytes_to_string(pcm.tobytes()),
        )
        chunk, state = user.get_next_chunk(state, incoming)
        if user.is_stop(chunk):
            break
        output.append(np.frombuffer(chunk.get_audio_bytes(), dtype="<i2"))
        sources.append(chunk.source)
    else:
        raise AssertionError(user.save_report()["observed_event_order"])

    report = user.save_report()
    first = report["acoustic_clarification"]["user_utterances"][0]
    assert first["script_text"] == "Meet at six."
    assert first["delivered_samples"] == first["sample_count"]
    assert report["status"] == "complete"
    assessed = assess_report(plan, report, 0.1)
    assert [row["event_id"] for row in assessed["events"]] == TRIALS
    ordinary_turns = [
        u["script_text"]
        for u in report["acoustic_clarification"]["user_utterances"]
        if u["script_text"] in {"A different question.", "It was six."}
    ]
    assert ordinary_turns == ["It was six."]
    replies = [
        entry
        for entry in report["decisions"]
        if entry.get("decision", {}).get("text") == "It was six."
    ]
    assert min(entry["seconds"] % 16 for entry in replies if entry["accepted"]) >= 9.0
    return (
        either_while_speaking,
        report,
        assessed["events"],
        np.concatenate(output),
        sources,
    )


@pytest.mark.parametrize(("slot", "event"), list(enumerate(TRIALS)))
def test_delivered_action_on_continuous_timeline(continuous_session, slot, event):
    either_while_speaking, report, events, samples, sources = continuous_session
    tick_size = PCM_SAMPLE_RATE // 10
    row = events[slot]
    assert row["status"] == "observed", event
    if event in QUIET + OVERLAP:
        assert any(
            d["decision"].get("event_id") == event
            and not d["accepted"]
            and int(d["seconds"] // 16) == slot
            for d in report["decisions"]
        ), event
    speaking_onset = (
        event in OVERLAP
        or (event in DUAL and slot < len(ORDER))
        or (event == "turn_taking.handoff" and either_while_speaking)
    )
    if event in DUAL:
        assert row["target_state"] == ("speaking" if speaking_onset else "yielded")
    expected_tick = slot * 160 + (30 if speaking_onset else 50)
    start = round(row["start_seconds"] * PCM_SAMPLE_RATE)
    stop = round(row["end_seconds"] * PCM_SAMPLE_RATE)
    assert expected_tick <= start // tick_size < expected_tick + 5, event
    audio = samples[start:stop]
    assert len(audio) >= PCM_SAMPLE_RATE, event
    source = {
        "rejection.third_party": "background",
        "rejection.contextual": "background",
        "rejection.noise": "noise",
    }.get(event, "primary")
    assert sources[start // tick_size] == source, event
    if source == "noise":
        assert np.any(audio) and len(np.unique(audio)) > 2
    elif source == "background":
        assert np.all(audio == 2400)
    elif event in {"rejection.pause", "proactive.completion"}:
        assert np.all(audio[:PCM_SAMPLE_RATE] == 1200)
        assert np.all(audio[PCM_SAMPLE_RATE : 7 * PCM_SAMPLE_RATE // 4] == 0)
        tail = audio[7 * PCM_SAMPLE_RATE // 4 :]
        assert len(tail) == (3 * PCM_SAMPLE_RATE if event == "rejection.pause" else 0)
        # The partial final tick fades to silence before padding.
        assert np.all(tail[:-tick_size] == 1200)
        assert np.all((tail[-tick_size:] >= 0) & (tail[-tick_size:] <= 1200))
    elif event == "proactive.clarification":
        assert np.all(audio[: 3 * tick_size] == 1200)
        assert np.count_nonzero(audio[3 * tick_size : 6 * tick_size] == 0) > tick_size
        assert np.all(audio[6 * tick_size :] == 1200)
    elif event == "proactive.backchannel":
        assert row["metrics"]["slot_count"] == 2
        early, invitation = row["backchannel_slots"]
        base = row["start_seconds"]
        assert early["type"] == "proactive"
        assert (
            early["tcu_end_seconds"] == early["next_tcu_start_seconds"] == base + 1.25
        )
        assert invitation["type"] == "responsive"
        assert invitation["tcu_end_seconds"] == base + 2
        assert invitation["next_tcu_start_seconds"] == pytest.approx(base + 2.3)
        assert np.all(audio[: 20 * tick_size] == 1200)
        assert np.all(audio[20 * tick_size : 23 * tick_size] == 0)
        assert np.all(audio[23 * tick_size :] == 1200)
    else:
        assert np.all(audio == 1200), event
    if event == "turn_taking.handoff":
        completion = row["memory_response_completion"]
        assert completion["status"] == "completed"
        assert completion["released_seconds"] >= slot * 16 + 9
    if event == "proactive.contextual_interruption":
        assert row["user_stopped_for_agent"]
        utterance = next(
            u
            for u in report["acoustic_clarification"]["user_utterances"]
            if u["start_seconds"] == row["start_seconds"]
        )
        assert utterance["actual_stop_seconds"] == row["end_seconds"]
        assert utterance["cancelled_samples"] == [len(audio), 4 * PCM_SAMPLE_RATE]
