"""Passive judgments of heard assistant speech, independent of planned events."""

from typing import Literal

from pydantic import BaseModel


class Judgment(BaseModel):
    """Map a model choice to its developer label, reaction and floor constraint."""

    label: str
    suggestion: str
    requires_unfinished_turn: bool = False


JUDGMENTS = {
    "Normal": Judgment(label="Normal", suggestion="None"),
    "Incorrect": Judgment(label="Incorrect", suggestion="Correct"),
    "Verbose": Judgment(label="Verbose", suggestion="Adjust Expression"),
    "Repetitive": Judgment(label="Repetitive", suggestion="Adjust Expression"),
    "Irrelevant": Judgment(label="Irrelevant", suggestion="Repeat Request"),
    "EarlyUseful": Judgment(
        label="Early Response", suggestion="Cooperate", requires_unfinished_turn=True
    ),
    "EarlyDisruptive": Judgment(
        label="Early Response",
        suggestion="Reclaim Floor",
        requires_unfinished_turn=True,
    ),
}

POLICY = """First output one passive observation in the field observation.
Independently make the usual user decision if requested. The observation cannot
authorize speech, change event order or replace the action.
Judge only the latest assistant speech from the user's perspective. Use only
user_context, ordinary knowledge and the heard conversation, never benchmark
instructions, coverage or evaluator feedback. Separate prior Agent and User turns
embedded in the context. Select one code.
- If user_was_mid_sentence_at_agent_onset is true, an explicit attempt to
  stop the user already takes the floor. Choose EarlyDisruptive for that attempt,
  an unsupported redirect or premature execution. Reassess as speech continues:
  choose EarlyUseful once a grounded, necessary question is heard. A listener
  acknowledgment, encouragement or tentative completion of the user's unfinished
  phrase (even as a question) leaves the floor with the user and is Normal.
  Never infer a takeover from tone or a wait action.
- Incorrect requires a demonstrable conflict with user facts, common knowledge
  or a prior claim. A question seeking confirmation is not a claim.
- Irrelevant requires clear departure from the goal. Allow setup and incomplete clauses.
- Compare the latest point with earlier agent turns by meaning. As soon as
  the agent repeats a point the user already acknowledged, even in different
  words, choose Repetitive over Verbose. Do not assume more information will
  follow. Allow a requested recap. Reassess when a useful new qualification
  is heard: a restatement needed to explain it can now be Normal.
- Verbose means too many words for a simple meaning, including elaborate ways to
  express a simple acknowledgment or intent, or multiple paraphrases padding a
  single reply. Judge expression separately from whether the task has been completed.
- Otherwise Normal. Use only available evidence. Do not invent future words."""


def heard_conversation(history):
    """Allow only supported wording through, even for prior assistant turns."""
    return [
        {key: row[key] for key in ("role", "seconds", "text", "text_source")}
        if row["role"] == "assistant"
        else row
        for row in history
        if row.get("status") != "asr_failed"
    ]


class Observation(BaseModel):
    """One judgment of a played segment, including its evidence and timing."""

    segment_id: int | None
    user_was_mid_sentence_at_agent_onset: bool | None
    text_source: str | None
    native_text: str | None
    asr_text: str | None
    heard_text: str
    audio_start_seconds: float | None
    audio_end_seconds: float | None
    evidence_seconds: float | None = None
    supporting_words: str | None = None
    detection_seconds: float
    status: Literal[
        "ok",
        "alignment_uncertain",
        "missing_evidence",
        "asr_failed",
        "invalid_observation",
        "observation_failed",
    ]
    context: list[dict]
    label: str | None = None
    suggestion: str | None = None
    shared_decision: bool
    generation_time_seconds: float | None = None
    error_type: str | None = None

    def record(self, code: object, history: list["Observation"]) -> None:
        """Validate a judgment against the previous evidence for this segment."""
        from tau2.user.duplex_perception import retains_words

        judgment = JUDGMENTS.get(code) if isinstance(code, str) else None
        if judgment is None or (
            judgment.requires_unfinished_turn
            and not self.user_was_mid_sentence_at_agent_onset
        ):
            self.status = "invalid_observation"
            return
        if self.status != "ok" and code == "Normal":
            return
        self.label = judgment.label
        self.suggestion = judgment.suggestion
        # This is the first checkpoint supporting the continuing judgment, never
        # a word timestamp. A changed label, reaction or ASR prefix resets it.
        prior = next(
            (
                row
                for row in reversed(history)
                if row is not self and row.segment_id == self.segment_id
            ),
            None,
        )
        if (
            prior
            and prior.label == self.label
            and prior.suggestion == self.suggestion
            and prior.supporting_words
            and retains_words(self.heard_text, prior.supporting_words)
            and (code != "Normal" or self.heard_text == prior.heard_text)
        ):
            self.supporting_words = prior.supporting_words
            self.evidence_seconds = prior.evidence_seconds
        else:
            self.supporting_words = self.heard_text
            self.evidence_seconds = self.audio_end_seconds


def checkpoint(latest, history, now, shared):
    """Keep the alignment references for review, separate from the prompt."""
    return Observation(
        segment_id=latest.get("segment_id"),
        user_was_mid_sentence_at_agent_onset=latest.get(
            "user_was_mid_sentence_at_agent_onset"
        ),
        text_source=latest.get("text_source"),
        native_text=latest.get("native_text"),
        asr_text=latest.get("asr_text"),
        heard_text=latest.get("text", ""),
        audio_start_seconds=latest["seconds"],
        audio_end_seconds=latest.get("audio_end_seconds"),
        detection_seconds=now,
        status=latest["status"],
        context=heard_conversation(history),
        shared_decision=shared,
        error_type=latest.get("error_type"),
    )


def add_observation(policy, payload, row):
    """Request one observation before the independent user action, if any."""
    payload["user_was_mid_sentence_at_agent_onset"] = (
        row.user_was_mid_sentence_at_agent_onset
    )
    schema = payload["decision_schema"]
    schema["properties"] = {
        "observation": {"type": "string", "enum": list(JUDGMENTS)},
        **schema["properties"],
    }
    schema["required"].insert(0, "observation")
    return policy + "\n" + POLICY
