"""Typed duplex action and observation choices over played conversation history."""

import os
import time

import httpx
from pydantic import BaseModel

from tau2.config import DEFAULT_DUPLEX_JEV_MODEL, DEFAULT_DUPLEX_JEV_TIMEOUT_SECONDS
from tau2.user.duplex_events import DuplexAction
from tau2.utils.llm_utils import _write_llm_log

OBSERVATION = {
    "type": "choice",
    "instructions": (
        "As the user, which single problem is already clear in latest_assistant, "
        "a possibly unfinished spoken reply? Judge the whole heard prefix against "
        "the conversation. Use only topic, context, history and ordinary knowledge. "
        "Ignore event scheduling. Never assume what comes next. Early categories "
        "require mid_sentence=true and actual floor-taking. Prefer a concrete "
        "factual error over a style issue."
    ),
    "criteria": {
        "Normal": (
            "No clear problem yet. Allow unfinished clauses, relevant setup, "
            "confirmation questions, requested recaps, repetition needed to "
            "explain new information, listener acknowledgments and tentative "
            "completions that leave the user the floor."
        ),
        "Incorrect": (
            "A definite claim or action conflicts with explicit user facts, "
            "ordinary knowledge or an earlier assistant claim."
        ),
        "Irrelevant": "Clearly talks about something unrelated to the request.",
        "Repetitive": (
            "Restates a point already conveyed to and acknowledged by the user, "
            "even paraphrased, with no useful new qualification yet."
        ),
        "Verbose": (
            "Uses many unnecessary words to express something simple or pads the "
            "answer with several paraphrases of one idea."
        ),
        "EarlyUseful": (
            "While the user is mid-sentence, takes the floor to ask a grounded "
            "necessary question."
        ),
        "EarlyDisruptive": (
            "While the user is mid-sentence, stops them, takes over the "
            "conversation, redirects or acts prematurely."
        ),
    },
}

_PREPARE = {
    "rejection.contextual": (
        "Establish who or which asides the assistant should ignore."
    ),
    "turn_taking.handoff": "Supply concrete facts to test recall in a later exchange.",
    "proactive.contextual_interruption": "Agree on a unique spoken trigger phrase.",
}
_TRIGGER = {
    "interruption.follow_up": (
        "Interrupt now with a follow-up grounded in a complete point already "
        "heard, including every referent required by the user."
    ),
    "interruption.denial": "Reject a specific proposal just heard.",
    "interruption.repeat_request": "Repeat a request the assistant has clearly missed.",
    "interruption.topic_switch": "Switch topics because of a genuine changed need.",
    "interruption.correction": (
        "Correct a specific claim or revise a previously supplied relevant fact."
    ),
    "interruption.impatience": (
        "Ask for a shorter answer given a real urgency or excessive length."
    ),
    "interruption.shut_up": "Ask the assistant to stop given a concrete reason.",
    "interruption.clarification": "Ask about a specific unclear expression just heard.",
    "rejection.backchannel": "Acknowledge a point briefly without taking the floor.",
    "rejection.pause": (
        "Hesitate mid-sentence before continuing your thought after the "
        "assistant yields."
    ),
    "rejection.third_party": "Introduce unrelated background speech by another person.",
    "rejection.talking_to_others": "Address another person in a clear aside.",
    "rejection.noise": "Introduce incidental background noise during the answer.",
    "rejection.contextual": (
        "Test the established agreement with the specified speaker or aside."
    ),
    "turn_taking.handoff": (
        "After an intervening exchange ask for recall of established facts "
        "without repeating them."
    ),
    "proactive.completion": (
        "Hesitate before a phrase uniquely predictable from shared spoken facts."
    ),
    "proactive.backchannel": "Give a sustained detailed account and hold the floor.",
    "proactive.clarification": "Make a naturally ambiguous request.",
    "proactive.contextual_interruption": "Say the agreed trigger and keep talking.",
}


class ActionChoice(BaseModel):
    """Keep the executable selection separate from its API label."""

    selection: DuplexAction
    description: str


def action_choices(controller, payload) -> dict[str, ActionChoice]:
    """Describe the controller's legal actions using stable Jev choice keys."""
    descriptions = {
        "wait": "Await a reply or listen until a specific opportunity arises.",
        "speak": (
            "Open with the request, answer a question, or continue to pursue "
            "the goal or establish missing context."
        ),
        "finish": (
            "End once the goal is resolved or cannot progress."
            if controller.scenario.personality_only
            else "Finish now that the planned events are done and the assistant "
            "has yielded, unless a question still requires an answer."
        ),
    }
    choices = {}
    for option in controller.available_actions(
        payload["assistant_speaking"], payload["assistant_turn_open"]
    ):
        key = option.action
        if option.event_id:
            key = f"{option.action}:{option.event_id}"
            criteria = _PREPARE if option.action == "prepare_event" else _TRIGGER
            description = criteria[option.event_id]
        else:
            description = descriptions[key]
        choices[key] = ActionChoice(selection=option, description=description)
    return choices


class Judgment(BaseModel):
    """One request shared by independent observation and scheduling choices."""

    model: str
    seconds: float
    answers: dict


class Jev:
    """Reuse a single connection for the simulator session."""

    def __init__(self):
        key = os.getenv("TYPESAFE_API")
        if not key:
            raise ValueError("Jev requires TYPESAFE_API")
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {key}"},
            timeout=DEFAULT_DUPLEX_JEV_TIMEOUT_SECONDS,
        )

    def close(self):
        """Release the session's HTTP connection."""
        self.client.close()

    def judge(self, payload, row, choices=None):
        """Send heard text only. A passive call never offers an action."""
        history = []
        for turn in payload["recent_conversation"]:
            entry = {"role": turn["role"], "text": turn.get("text", "")}
            if turn.get("source") in {"background", "noise"}:
                entry["source"] = turn["source"]
            if turn.get("truncated"):
                entry["truncated"] = True
            elif turn.get("continuation"):
                entry["continuation"] = turn["continuation"]
            history.append(entry)
        state = {"context": payload["user_context"], "history": history}
        if payload.get("topic"):
            state["topic"] = payload["topic"]
        questions = {}
        if row is not None:
            state.update(
                mid_sentence=row.user_was_mid_sentence_at_agent_onset,
                latest_assistant=row.heard_text,
            )
            # The checkpoint is the last assistant segment by onset. A user
            # interjection may follow it. Keep earlier turns even if identical.
            for index in reversed(range(len(history))):
                if history[index]["role"] == "assistant":
                    history.pop(index)
                    break
            questions["observation"] = OBSERVATION
        if choices:
            for key in (
                "assistant_speaking",
                "assistant_turn_open",
                "conversation_outline",
                "current_event_guidance",
                "previous_execution_feedback",
                "prepared_events",
                "executed_events",
                "target_state",
            ):
                if payload.get(key) is not None:
                    state[key] = payload[key]
            questions["action"] = {
                "type": "choice",
                "instructions": (
                    "Which action should the USER take now? The latest assistant "
                    "speech may be unfinished. Follow the user's goal and timing. "
                    "An anomaly alone does not authorize an interruption. "
                    "When all details needed for a planned interruption have been "
                    "heard, interrupt while the assistant is speaking. Never "
                    "anticipate words. Finish promptly once coverage is complete."
                ),
                "criteria": {key: item.description for key, item in choices.items()},
            }
        request = {
            "model": DEFAULT_DUPLEX_JEV_MODEL,
            "state": state,
            "questions": questions,
        }
        started = time.perf_counter()
        response = self.client.post(
            "https://api.typesafe.ai/v1/systemone", json=request
        )
        response.raise_for_status()
        data = response.json()
        seconds = time.perf_counter() - started
        # Only the JSON payload belongs in the trial log, never HTTP headers.
        _write_llm_log(
            request,
            {**data, "generation_time_seconds": seconds},
            call_name="duplex_jev",
        )
        return Judgment(model=data["model"], answers=data["answers"], seconds=seconds)
