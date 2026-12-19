"""Offline task descriptions and the current user-side view of a duplex session."""

from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

if TYPE_CHECKING:
    from tau2.user.duplex_events import DuplexDecision, DuplexScenario

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AgendaStep(BaseModel):
    """One ordinary turn or a prerequisite, with facts private to this step."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    goal: Text
    facts: tuple[Text, ...] = ()
    prepare_for: Text | None = None


class AgendaTask(BaseModel):
    """An event goal with optional earlier turns. No fixed lines or timestamps."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    goal: Text
    facts: tuple[Text, ...] = ()
    steps: tuple[AgendaStep, ...] = ()


class TaskAgenda(BaseModel):
    """An optional one-time opening and the private tasks for a scenario."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    opening: AgendaStep | None = None
    tasks: dict[str, AgendaTask]

    def validate_events(self, events: list[str]) -> None:
        """Reject inaccessible steps before starting the audio session."""
        if not events or set(self.tasks) != set(events):
            raise ValueError("task_agenda must cover all and only the scenario events")
        if self.opening and self.opening.prepare_for:
            key = self.opening.prepare_for
            if key not in events or key == "rejection.contextual":
                raise ValueError(
                    "opening must prepare a selected, non-contextual event"
                )
        for key, task in self.tasks.items():
            if any(step.prepare_for not in (None, key) for step in task.steps):
                raise ValueError("a task step can only prepare its own event")


def compile_agenda(scenario: "DuplexScenario") -> TaskAgenda:
    """Seed editable tasks from existing guidance without interpreting free prose."""
    from tau2.user.duplex_events import EVENT_CATALOG

    order = scenario.event_order or scenario.event_ids
    tasks = {}
    for key in order:
        steps = []
        if key in {"rejection.contextual", "proactive.contextual_interruption"}:
            steps.append(
                AgendaStep(
                    goal="Establish the prerequisite for this event.", prepare_for=key
                )
            )
        tasks[key] = AgendaTask(
            goal=scenario.event_guidance.get(key) or EVENT_CATALOG[key].label,
            steps=tuple(steps),
        )
    return TaskAgenda(
        opening=AgendaStep(
            goal="Introduce your request naturally and ask for relevant options.",
            prepare_for="turn_taking.handoff"
            if "turn_taking.handoff" in order
            else None,
        ),
        tasks=tasks,
    )


class AgendaProgress:
    """Follow the live event scheduler, including retries and reordered trials."""

    def __init__(self, agenda: TaskAgenda, prepared: set[str]):
        self.prepared = prepared
        self.agenda = agenda
        self.delivered: list[dict] = []
        self._positions: dict[tuple[str, str | None], int] = {}
        self._in_flight = None
        self._audible = False

    def current(self, event_id: str, target: str | None) -> dict:
        """Return just one task step, never the rest of the private agenda."""
        task = self.agenda.tasks[event_id]
        index = self._positions.get((event_id, target), 0)
        if self.agenda.opening and not self.delivered:
            event_id, target, step = "opening", None, self.agenda.opening
        elif index < len(task.steps):
            step = task.steps[index]
        else:
            step = None
        if step:
            event = step.prepare_for
            action = "prepare_event" if event else "speak"
        else:
            action, event = "trigger_event", event_id
        instruction = step or task
        return {
            "task_id": event_id,
            "target_state": target,
            "step": index,
            "action": action,
            "event_id": event,
            "goal": instruction.goal,
            "facts": list(instruction.facts),
        }

    def begin(self, stage: dict | None, decision: "DuplexDecision") -> None:
        """A proposal is not evidence that the user finished speaking."""
        self._in_flight = None
        self._audible = False
        if (
            decision.action == "prepare_event"
            and stage
            and stage["action"] == "trigger_event"
        ):
            self._in_flight = {"action": "prerequisite", "event_id": decision.event_id}
            return
        if (
            stage
            and stage["action"] != "trigger_event"
            and (
                decision.action != "speak" or getattr(decision, "advances_step", False)
            )
            and (decision.action, decision.event_id)
            == (stage["action"], stage["event_id"])
        ):
            self._in_flight = stage

    def cancel(self) -> None:
        """Drop a truncated attempt while keeping the same step eligible."""
        self._in_flight = None

    def frame(self, *, audible: bool, last: bool) -> None:
        """Advance once on the last delivered chunk of a non-silent user turn."""
        stage = self._in_flight
        if stage is None:
            return
        self._audible |= audible
        if last:
            self._in_flight = None
            if self._audible:
                if stage["action"] in {"prepare_event", "prerequisite"}:
                    self.prepared.add(stage["event_id"])
                if stage["action"] == "prerequisite":
                    return
                key = (stage["task_id"], stage["target_state"])
                self._positions[key] = stage["step"] + 1
                self.delivered.append(
                    {k: v for k, v in stage.items() if k not in {"goal", "facts"}}
                )


def generate_agenda(
    scenario: "DuplexScenario", model: str, *, no_thinking: bool = False
) -> TaskAgenda:
    """Ask the selected planner for structured stages once, outside the live call."""
    import json

    from tau2.user.duplex_events import request_duplex_json

    session = {
        "language": scenario.language,
        "topic": scenario.topic,
        "user_context": scenario.user_context,
        "conversation_outline": scenario.conversation_outline,
        "event_order": scenario.event_order or scenario.event_ids,
        "event_guidance": scenario.event_guidance,
    }
    template = compile_agenda(
        scenario.model_copy(update={"event_guidance": {}})
    ).model_dump(mode="json")
    if "turn_taking.handoff" in template["tasks"]:
        template["tasks"]["turn_taking.handoff"]["steps"] = [
            AgendaStep(
                goal="Ask one intervening question from the outline before recall."
            ).model_dump(mode="json")
        ]
    prompt = (
        'Convert this private session into JSON with two required keys: "opening" '
        'and "tasks". Write opening FIRST. Its goal is the initial user request. '
        "Extract all initial user constraints and values from user_context into "
        "opening.facts, one short string per fact. Reserve later revelations "
        "for the steps where they belong. "
        "Use every event ID in event_order as a tasks key exactly once. "
        "Summarize each event instruction in one or two short sentences. "
        "Fill the template. Each tasks value must contain ONLY goal, facts and steps. "
        "prepare_for is valid only on opening and inside steps, never on a task. "
        "Use opening for the initial request and prepare_for=turn_taking.handoff "
        "there if selected. Keep the event and all listening conditions in goal. "
        "Preserve the template's empty steps arrays unless the outline explicitly "
        "requires a separate earlier user request. For the handoff step ask one "
        "specific intervening question on the subject given by the outline. "
        "Keep the recall request in goal only. Never split a single event into "
        "steps. Never put waiting, listening, pauses or the event itself in steps. "
        "Each step has only goal, facts and prepare_for. Never nest steps. "
        "Set prepare_for only to prepare its own event. "
        "Prepare rejection.contextual within its own task. Do not script exact lines, "
        "timing, future assistant answers, or evaluation outcomes. "
        + json.dumps(
            {
                "session": session,
                "template": template,
            },
            ensure_ascii=False,
        )
    )
    options = {}
    if no_thinking:
        options = {
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            "temperature": 0,
        }
    agenda = TaskAgenda.model_validate_json(
        request_duplex_json(model, prompt, call_name="duplex_task_agenda", **options)
    )
    agenda.validate_events(scenario.event_ids)
    if not agenda.opening or (
        "turn_taking.handoff" in scenario.event_ids
        and agenda.opening.prepare_for != "turn_taking.handoff"
    ):
        raise ValueError("Planner omitted the opening or its handoff preparation")
    return agenda
