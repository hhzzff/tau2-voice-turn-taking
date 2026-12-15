"""Compose only the active task and adjudicate a bounded reaction on delivered evidence."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskPrompt(BaseModel):
    """An offline instruction shared across one or more stages."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    prompt: str = Field(min_length=1, max_length=160)
    checks: tuple[Literal["missing", "conflict", "irrelevant"], ...] = Field(
        default=(), max_length=3
    )
    stages: tuple[str, ...] = ()
    # Keys are existing review criteria. Values are literal request anchors.
    requested: dict[str, str] = Field(default_factory=dict, max_length=6)


RULES = {
    "missing": (
        "用户明确问多项且已答一部分，若对应met有真有假则标missing。user_quote只摘漏项。",
        "只追问尚未回答的那一项。",
    ),
    "conflict": (
        "对方明确说反我已说的条件。确认、改口、猜测都不算。",
        "只纠正被说错的条件。",
    ),
    "irrelevant": ("完整回答与原请求完全无关。", "简短重提原请求。"),
}


def bind_tasks(frames, tasks):
    """Resolve offline stage membership once, keeping task rules out of history."""
    by_id = {s["id"]: s for s in frames}
    for name, spec in tasks.items():
        for ident in spec.stages:
            if ident not in by_id or by_id[ident].get("task_id", name) != name:
                raise ValueError(f"Unknown or conflicting task stage: {ident}")
            by_id[ident]["task_id"] = name
    for s in frames:
        if s.get("task_id") and s["task_id"] not in tasks:
            raise ValueError(f"Unknown task: {s['task_id']}")


def layers(session, stage, *, expression=False):
    """Global rules and persona are stable. Task prompts follow agenda membership."""
    cfg = session.cfg
    data = {}
    if cfg.global_prompt:
        data["global"] = cfg.global_prompt
    personality = cfg.personality
    if personality:
        data["personality"] = personality.model_dump()
        data["style"] = "人格维度优先于卡片。" + (
            "明确冲突可及时打断。"
            if personality.assertiveness == "high"
            else "等对方说完再纠正。"
        )
        if expression and stage.get("reaction"):
            data["style"] += (
                "直接表达不满，针对具体错误。"
                if personality.tone == "angry"
                else "平静礼貌地说明。"
            )
    task = getattr(session.progress, "prompts", {}).get(stage.get("task_id"))
    if task and not stage.get("reaction"):
        data["task_prompt"] = task.prompt
    return data


def eligible(session, state):
    """Only the prior fully delivered request can be the subject of this repair."""
    progress = session.progress
    stage = progress.active
    prev = progress.last_sent
    task = getattr(progress, "prompts", {}).get(stage.get("task_id"))
    if (
        not task
        or not task.checks
        or not prev
        or not prev["complete"]
        or prev["stage"].get("reaction")
    ):
        return []
    if (
        prev["stage"].get("task_id") != stage.get("task_id")
        or stage["kind"] not in {"question", "closing"}
        or stage.get("variants")
        or not state.get("current_reply_text")
        or prev["turn"] != state.get("current_main_turn")
    ):
        return []
    floor = state["floor_permission"]["kind"]
    audio = state["audio_state"]
    if (
        floor == "RESPOND"
        and audio["normal_end"]
        and state.get("observation_final")
        and not audio.get("response_open")
    ):
        return list(task.checks)
    if (
        floor == "LISTEN"
        and session.cfg.personality
        and session.cfg.personality.assertiveness == "high"
        and state.get("observation_source") == "timestamped"
        and "conflict" in task.checks
    ):
        return ["conflict"]
    return []


def add_review(session, state, payload, schema):
    payload.update(layers(session, session.progress.active))
    if "task_prompt" in payload and "agenda" in payload:
        compact_review(payload)
    choices = eligible(session, state)
    if (
        "missing" in choices
        and session.progress.prompts[session.progress.active["task_id"]].requested
    ):
        choices.remove("missing")
    if not choices:
        return
    payload["possible_errors"] = {key: RULES[key][0] for key in choices}
    payload["judgment"] = (
        "核对actually_said与heard_reply。无异常填none，引用留空。有异常必须原样摘录双方各一句。"
    )
    schema["properties"].update(
        anomaly={"type": "string", "enum": ["none", *choices]},
        user_quote={"type": "string", "maxLength": 36},
        assistant_quote={"type": "string", "maxLength": 48},
    )
    schema["required"].extend(["anomaly", "user_quote", "assistant_quote"])


def resolve_missing(session, state, wire):
    """Use the existing per-field review once. Never guess an unspoken request."""
    if "missing" not in eligible(session, state):
        return
    p = session.progress
    anchors = p.prompts[p.active["task_id"]].requested
    if not anchors:
        return
    met = wire["met"]
    asked = {
        key: value
        for key, value in anchors.items()
        if key in met and 2 <= len(value) <= 36 and value in p.last_sent["text"]
    }
    if not any(met[k] for k in asked):
        return
    for k, value in asked.items():
        if not met[k] and value not in state["current_reply_text"]:
            wire.update(
                anomaly="missing",
                user_quote=value,
                assistant_quote=state["current_reply_text"][:48],
                derived_from=k,
            )
            return


def reaction(session, state, wire):
    """Never consume the planned task when repairing a previous question."""
    error = wire.get("anomaly", "none")
    if error == "none" or error not in eligible(session, state):
        return None
    prev = session.progress.last_sent
    asked = wire.get("user_quote", "")
    heard = wire.get("assistant_quote", "")
    reply = state["current_reply_text"]
    if not all(isinstance(x, str) and len(x.strip()) >= 2 for x in (asked, heard)):
        return None
    if asked not in prev["text"] or heard not in reply or asked in reply:
        return None
    if error == "missing" and (
        not any(wire["met"].values()) or all(wire["met"].values())
    ):
        return None
    if error == "conflict" and (heard in prev["text"] or asked in heard):
        return None
    return dict(
        id=f"repair-{prev['turn']}",
        kind="question",
        task_id=prev["stage"]["task_id"],
        reaction=error,
        need=RULES[error][1],
        required=[asked],
        example="",
        criteria={},
        trigger="handoff",
    )


def compact_review(payload):
    """Retain current evidence verbatim once and bound older task history."""
    # Preserve the live insertion context: prefix-only decisions are sensitive
    # to which words are repeated in the current observation.
    if payload.get("floor", {}).get("kind") == "LISTEN":
        return
    review = payload["agenda"]["review_task"]
    known = {
        review["heard_reply"],
        review["actually_said"],
        payload["latest_agent_text"],
    }
    rows = [row for row in payload["recent_exchanges"] if row["content"] not in known]
    payload["recent_exchanges"] = [
        {
            **r,
            "content": r["content"]
            if len(r["content"]) <= 96
            else r["content"][:48] + "…" + r["content"][-48:],
        }
        for r in rows[-2:]
    ]
    if review["heard_reply"] and review["heard_reply"] == payload["latest_agent_text"]:
        review["heard_reply"] = "同 latest_agent_text"
