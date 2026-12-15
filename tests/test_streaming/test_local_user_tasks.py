"""Behavior is conditional on task, delivered facts and observation status."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.tau_voice.local_user.config import LocalUserConfig
from experiments.tau_voice.local_user.task_prompt import (
    TaskPrompt,
    add_review,
    bind_tasks,
    eligible,
    layers,
    reaction,
    resolve_missing,
)
from tau2.user.duplex_events import UserPersonality


@pytest.fixture
def scene():
    cfg = LocalUserConfig(
        global_prompt="听完再问",
        personality=UserPersonality(assertiveness="high", emotional_volatility="low"),
    )
    frames = [dict(id=x, kind="question") for x in ("open", "next", "other")]
    prompts = {
        "ride": TaskPrompt(
            prompt="地铁出行",
            stages=["open", "next"],
            checks=["missing", "conflict"],
            requested={"duration": "车程", "last": "末班时间"},
        ),
        "stay": TaskPrompt(prompt="找住宿", stages=["other"]),
    }
    bind_tasks(frames, prompts)
    p = SimpleNamespace(
        active=frames[1],
        frames=frames,
        prompts=prompts,
        last_sent=dict(
            stage=frames[0], turn=2, text="车程多久？末班时间是几点？", complete=True
        ),
    )
    s = SimpleNamespace(progress=p, cfg=cfg)
    state = dict(
        current_reply_text="全程四十分钟。",
        observation_final=True,
        current_main_turn=2,
        observation_source="native",
        floor_permission={"kind": "RESPOND"},
        audio_state={"normal_end": True, "response_open": False},
    )
    return s, state


def test_scope_and_personality(scene):
    s, state = scene
    p = s.progress
    assert layers(s, p.frames[0]) == layers(s, p.frames[1])
    payload = {}
    add_review(s, state, payload, dict(required=[], properties={}))
    assert (
        payload["task_prompt"] == "地铁出行"
        and "conflict" in payload["possible_errors"]
    )
    p.active = p.frames[-1]
    assert not eligible(s, state)
    d = layers(s, p.active)
    assert d["task_prompt"] == "找住宿" and d["personality"]["assertiveness"] == "high"
    assert "地铁" not in str(d) and d["global"] == "听完再问"


def test_missing_and_no_duplicate_repair(scene):
    s, state = scene
    wire = {"met": {"duration": True, "last": False}}
    resolve_missing(s, state, wire)
    repair = reaction(s, state, wire)
    assert repair["required"] == ["末班时间"]
    assert s.progress.active["id"] == "next"
    assert "task_prompt" not in layers(s, repair, expression=True)
    assert "平静" in layers(s, repair, expression=True)["style"]
    s.progress.last_sent["stage"] = repair
    assert not eligible(s, state)


@pytest.mark.parametrize(
    "case",
    [
        "truncated",
        "partial",
        "absent",
        "wrong_turn",
        "never_asked",
        "answered",
        "all_false",
        "incomplete",
    ],
)
def test_no_false_omission(scene, case):
    s, state = scene
    wire = {"met": {"duration": case != "all_false", "last": False}}
    if case == "truncated":
        state["audio_state"]["normal_end"] = False
    if case == "partial":
        state["observation_final"] = False
    if case == "absent":
        state["current_reply_text"] = ""
    if case == "wrong_turn":
        state["current_main_turn"] = 3
    if case == "never_asked":
        s.progress.last_sent["text"] = "车程多久？"
    if case == "answered":
        state["current_reply_text"] = "车程四十分钟，末班时间晚上十点"
    if case == "incomplete":
        s.progress.last_sent["complete"] = False
    resolve_missing(s, state, wire)
    assert not reaction(s, state, wire)


def test_timed_and_untimed_interruption(scene):
    s, state = scene
    state.update(
        observation_final=False,
        observation_source="proportional",
        floor_permission={"kind": "LISTEN"},
    )
    assert not eligible(s, state)
    state["observation_source"] = "timestamped"
    assert eligible(s, state) == ["conflict"]
    wire = dict(anomaly="conflict", user_quote="无依据", assistant_quote="全程四十分钟")
    assert reaction(s, state, wire) is None
    s.cfg.personality = UserPersonality(
        assertiveness="low", emotional_volatility="high"
    )
    assert not eligible(s, state)


def test_example_and_limits():
    cfg = LocalUserConfig.model_validate_json(
        Path("src/experiments/tau_voice/examples/local_user_tasks.json").read_text()
    )
    assert cfg.task_prompts["I08"]["understand"].requested["example"] == "例子"
    with pytest.raises(ValueError):
        TaskPrompt(prompt="x" * 161)
    with pytest.raises(ValueError):
        bind_tasks(
            [{"id": "q"}],
            {
                "a": TaskPrompt(prompt="a", stages=["q"]),
                "b": TaskPrompt(prompt="b", stages=["q"]),
            },
        )


def test_budget_keeps_exact_evidence():
    from experiments.tau_voice.local_user.task_prompt import compact_review

    answer = "现在开始比较。" * 50
    payload = dict(
        agenda={"review_task": dict(heard_reply=answer, actually_said="车程多久")},
        latest_agent_text=answer,
        recent_exchanges=[
            dict(role="agent", content="之前" * 160),
            dict(role="user", content="车程多久"),
            dict(role="agent", content=answer),
        ],
    )
    payload["floor"] = {"kind": "LISTEN"}
    compact_review(payload)
    assert len(payload["recent_exchanges"]) == 3
    payload["floor"] = {"kind": "RESPOND"}
    compact_review(payload)
    assert payload["latest_agent_text"] == answer
    assert str(payload).count(answer) == 1
    assert len(payload["recent_exchanges"][0]["content"]) == 97
