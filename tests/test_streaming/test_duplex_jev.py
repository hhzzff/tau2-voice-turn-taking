"""Check Jev choices, Terra speech and the played-audio boundary together."""

import json

import httpx
import pytest

from tau2.user.duplex_events import EVENT_CATALOG, DuplexScenario
from tau2.user.duplex_jev import _TRIGGER, action_choices
from tau2.utils.llm_utils import llm_log_dir, llm_log_mode

from .anomaly_fixtures import agent, providers, simulator, stub_synthesis


def fake_jev(monkeypatch, choices):
    requests = []
    responses = iter(choices)

    def post(client, url, *, json):
        assert url == "https://api.typesafe.ai/v1/systemone"
        requests.append(json)
        answers = next(responses)
        assert answers.keys() == json["questions"].keys()
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "model": "jev-test",
                "answers": {
                    name: {"choice": value, "probabilities": {value: 1.0}}
                    for name, value in answers.items()
                },
            },
        )

    monkeypatch.setenv("TYPESAFE_API", "offline")
    monkeypatch.setattr(httpx.Client, "post", post)
    return requests


def test_backend_defaults_and_key(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API", raising=False)
    assert not DuplexScenario(selected_events=["rejection.pause"]).use_jev
    assert set(_TRIGGER) == set(EVENT_CATALOG)
    with pytest.raises(ValueError, match="TYPESAFE_API"):
        simulator(tmp_path, backend=None)


def test_jev_shared_choice_keeps_wait_silent_and_truncates_future_text(
    tmp_path, monkeypatch
):
    requests = fake_jev(
        monkeypatch,
        [
            {"action": "wait"},
            {"action": "wait", "observation": "Incorrect"},
        ],
    )
    prompts = providers(
        monkeypatch,
        ["Booked for Friday"],
        lambda _: pytest.fail("unexpected wording call"),
    )
    user = simulator(tmp_path, backend=None)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    chunk, _ = user.get_next_chunk(state, agent("Booked for Friday at noon"))
    report = user.save_report()
    assert not prompts and not chunk.contains_speech
    assert "noon" not in json.dumps(requests)
    assert (
        "trigger_event:interruption.follow_up"
        in requests[-1]["questions"]["action"]["criteria"]
    )
    assert report["decisions"][-1]["model"] == "jev-test"
    (row,) = report["anomaly_observations"]
    assert row["label"] == "Incorrect"
    assert row["probabilities"] == {"Incorrect": 1.0}
    assert row["generation_time_seconds"] is None
    user.jev.close()


def test_jev_owns_action_and_terra_supplies_words(tmp_path, monkeypatch):
    fake_jev(
        monkeypatch,
        [
            {"action": "speak"},
            {"action": "trigger_event:interruption.follow_up", "observation": "Normal"},
        ],
    )
    prompts = providers(
        monkeypatch,
        ["Boston Common"],
        lambda p: dict(action="wait", reason="Topic", text="Which entrance?"),
    )
    user = simulator(tmp_path, backend=None)
    user.get_init_state()
    assert user._decide(0).action == "speak"
    user.assistant_speaking = True
    user.perception.observe(agent("Boston Common and a park"), 0)
    result = user._decide(1)
    assert result.event_id == "interruption.follow_up"
    assert result.text == "Which entrance?"
    assert json.loads(prompts[-1].splitlines()[-1])["chosen_action"] == {
        "action": "trigger_event",
        "event_id": result.event_id,
    }
    assert "and a park" not in prompts[-1]
    assert user.controller.decisions[-1]["wording_seconds"] == 0.75
    user.jev.close()


def test_passive_observation_never_acts_even_on_failure(tmp_path, monkeypatch):
    requests = fake_jev(monkeypatch, [{"observation": "Incorrect"}])
    providers(
        monkeypatch,
        ["Friday", "Friday evening"],
        lambda _: pytest.fail("unexpected wording"),
    )
    user = simulator(tmp_path, backend=None)
    user.get_init_state()
    for i, text in enumerate(["Friday", " evening"]):
        user.perception.observe(agent(text), i)
        user._observe_only(i + 1)
    assert all(set(r["questions"]) == {"observation"} for r in requests)
    assert user.controller.anomaly_observations[0].label == "Incorrect"
    assert user.controller.anomaly_observations[1].status == "observation_failed"
    assert not user.controller.decisions
    user.jev.close()


def test_prepare_and_schedule_constraints(tmp_path):
    user = simulator(tmp_path, events=("turn_taking.handoff", "interruption.follow_up"))
    c = user.controller
    c.feedback = "unchanged"
    state = {"assistant_speaking": False, "assistant_turn_open": False}
    assert set(action_choices(c, state)) == {
        "wait",
        "speak",
        "prepare_event:turn_taking.handoff",
    }
    c.prepared.add("turn_taking.handoff")
    assert "trigger_event:turn_taking.handoff" in action_choices(c, state)
    assert c.feedback == "unchanged"


def test_jev_cannot_force_a_silent_interruption(tmp_path, monkeypatch):
    fake_jev(monkeypatch, [{"action": "trigger_event:interruption.follow_up"}])
    prompts = providers(monkeypatch, [], lambda _: pytest.fail("unexpected wording"))
    user = simulator(tmp_path, backend=None)
    user.get_init_state()
    with pytest.raises(ValueError, match="unavailable action"):
        user._decide(0)
    assert not prompts
    assert not user.controller.records
    user.jev.close()


def test_jev_reopens_for_another_session(tmp_path, monkeypatch):
    fake_jev(monkeypatch, [{"action": "wait"}])
    user = simulator(tmp_path, backend=None)
    state = user.get_init_state()
    user.stop(state=state)
    assert user.jev.client.is_closed
    user.get_init_state()
    assert not user.jev.client.is_closed
    assert user._decide(0).action == "wait"
    user.jev.close()


def test_topic_reaches_action_shared_and_passive_judgments(tmp_path, monkeypatch):
    requests = fake_jev(
        monkeypatch,
        [
            {"action": "wait"},
            {"action": "wait", "observation": "Normal"},
            {"observation": "Normal"},
        ],
    )
    providers(monkeypatch, ["Here are", "Here are two parks"], pytest.fail)
    user = simulator(tmp_path, backend=None, interval=0.4)
    user.scenario.topic = "I need two parks"
    user.scenario.user_context = ""
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    _, state = user.get_next_chunk(state, agent())
    _, state = user.get_next_chunk(state, agent("Here are"))
    _, state = user.get_next_chunk(state, agent(" two parks"))
    user.stop(state=state)
    assert [set(r["questions"]) for r in requests] == [
        {"action"},
        {"action", "observation"},
        {"observation"},
    ]
    assert all(r["state"]["topic"] == user.scenario.topic for r in requests)


def test_overlap_separates_current_reply_from_real_repetition(tmp_path, monkeypatch):
    requests = fake_jev(
        monkeypatch,
        [
            {"action": "wait"},
            {"action": "wait", "observation": "Normal"},
            {"action": "trigger_event:rejection.backchannel", "observation": "Normal"},
            {"observation": "Normal"},
        ],
    )
    stub_synthesis(monkeypatch)
    providers(
        monkeypatch,
        ["Two parks", "Two", "Two parks"],
        lambda _: dict(action="speak", text="Mm-hmm.", reason="Listening"),
    )
    user = simulator(tmp_path, backend=None, events=("rejection.backchannel",))
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    _, state = user.get_next_chunk(state, agent("Two parks", uid="first"))
    _, state = user.get_next_chunk(state, agent("Two", uid="second"))
    user.get_next_chunk(state, agent(" parks", uid="second"))
    user.jev.close()
    assert len(requests) == 4
    heard = requests[-1]["state"]
    assert heard["latest_assistant"] == "Two parks"
    assert heard["history"] == [
        {"role": "assistant", "text": "Two parks"},
        {"role": "user", "text": "Mm-hmm."},
    ]


def test_jev_call_log_retains_request_and_response_without_credentials(
    tmp_path, monkeypatch
):
    requests = fake_jev(monkeypatch, [{"action": "wait"}, {"action": "wait"}])
    directory = tmp_path / "llm_calls"
    token = llm_log_dir.set(directory)
    mode = llm_log_mode.set("all")
    user = simulator(tmp_path, backend=None)
    try:
        _, state = user.get_next_chunk(user.get_init_state(), agent())
        user.get_next_chunk(state, agent())
    finally:
        llm_log_mode.reset(mode)
        llm_log_dir.reset(token)
        user.jev.close()
    calls = [json.loads(f.read_text()) for f in sorted(directory.glob("*.json"))]
    assert len(calls) == len(requests) == 2
    for call in calls:
        assert "offline" not in json.dumps(call)
        assert call["request"] in requests
        assert call["response"]["model"] == "jev-test"
        assert call["response"]["answers"]["action"]["choice"] == "wait"
        assert call["response"]["generation_time_seconds"] >= 0


def test_invalid_wording_preserves_shared_timing(tmp_path, monkeypatch):
    fake_jev(
        monkeypatch,
        [
            {"action": "wait"},
            {"action": "trigger_event:interruption.follow_up", "observation": "Normal"},
        ],
    )
    providers(monkeypatch, ["Two parks"], lambda _: dict(text="", reason="Bad text"))
    user = simulator(tmp_path, backend=None)
    _, state = user.get_next_chunk(user.get_init_state(), agent())
    chunk, _ = user.get_next_chunk(state, agent("Two parks"))
    report = user.save_report()
    user.jev.close()
    assert not chunk.contains_speech
    assert len(report["decisions"]) == 2
    failed = report["decisions"][-1]
    assert failed["error_type"] == "ValidationError"
    assert failed["wording_seconds"] == 0.75
    assert failed["generation_time_seconds"] == failed["jev_seconds"] + 0.75
    (observation,) = report["anomaly_observations"]
    assert observation["label"] == "Normal"
    assert observation["generation_time_seconds"] is None


def test_jev_preserves_required_order_before_preparation(tmp_path):
    user = simulator(tmp_path, events=("interruption.follow_up", "turn_taking.handoff"))
    user.scenario.event_order = user.scenario.selected_events
    user.get_init_state()
    controller = user.controller
    quiet = {"assistant_speaking": False, "assistant_turn_open": False}
    assert set(action_choices(controller, quiet)) == {"wait", "speak"}
    speaking = {"assistant_speaking": True, "assistant_turn_open": True}
    assert set(action_choices(controller, speaking)) == {
        "wait",
        "trigger_event:interruption.follow_up",
    }


def test_wording_timeout_keeps_one_decision_record(tmp_path, monkeypatch):
    fake_jev(monkeypatch, [{"action": "speak"}])

    def timeout(_):
        raise TimeoutError("wording timed out")

    providers(monkeypatch, [], timeout)
    user = simulator(tmp_path, backend=None)
    chunk, _ = user.get_next_chunk(user.get_init_state(), agent())
    (attempt,) = user.save_report()["decisions"]
    user.jev.close()
    assert not chunk.contains_speech
    assert attempt["error_type"] == "TimeoutError"
    assert attempt["wording_seconds"] >= 0
    assert attempt["generation_time_seconds"] == (
        attempt["jev_seconds"] + attempt["wording_seconds"]
    )
