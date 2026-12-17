"""Passive judgments of heard assistant speech, independent of planned events."""

from typing import Literal

from pydantic import BaseModel

SUGGESTIONS = {
    "Normal": "None",
    "Incorrect": "Correct",
    "Verbose": "Adjust Expression",
    "Repetitive": "Adjust Expression",
    "Irrelevant": "Repeat Request",
    "EarlyUseful": "Cooperate",
    "EarlyDisruptive": "Reclaim Floor",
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
    judgment_model: str | None = None
    probabilities: dict[str, float] | None = None
    error_type: str | None = None

    def record(self, code: object, prior: "Observation | None") -> None:
        """Validate the judgment and retain only compatible earlier evidence."""
        from tau2.user.duplex_perception import retains_words

        if (
            not isinstance(code, str)
            or code not in SUGGESTIONS
            or (
                code.startswith("Early")
                and not self.user_was_mid_sentence_at_agent_onset
            )
        ):
            self.status = "invalid_observation"
            return
        if self.status != "ok" and code == "Normal":
            return
        self.label = "Early Response" if code.startswith("Early") else code
        self.suggestion = SUGGESTIONS[code]
        # This is the first checkpoint supporting the continuing judgment, never
        # a word timestamp. A changed label, reaction or ASR prefix resets it.
        if (
            prior
            and prior.segment_id == self.segment_id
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


def checkpoint(history, now, shared, *, failure=None, snapshot=None):
    """Keep the alignment references for review, separate from the prompt."""
    if failure is not None:
        history = [row for row in history if row["role"] == "user"][-60:]
        latest = snapshot or {}
    else:
        latest = next(row for row in reversed(history) if row["role"] == "assistant")
    return Observation(
        segment_id=latest.get("segment_id"),
        user_was_mid_sentence_at_agent_onset=latest.get(
            "user_was_mid_sentence_at_agent_onset"
        ),
        text_source=latest.get("text_source"),
        native_text=latest.get("native_text"),
        asr_text=latest.get("asr_text"),
        heard_text=latest.get("text", ""),
        audio_start_seconds=latest.get("seconds", latest.get("audio_start_seconds")),
        audio_end_seconds=latest.get("audio_end_seconds"),
        detection_seconds=now,
        status=latest.get("status", "asr_failed"),
        context=heard_conversation(history),
        shared_decision=shared,
        error_type=type(failure).__name__ if failure is not None else None,
    )


def add_observation(policy, payload, row):
    """Request one observation before the independent user action, if any."""
    payload["user_was_mid_sentence_at_agent_onset"] = (
        row.user_was_mid_sentence_at_agent_onset
    )
    schema = payload["decision_schema"]
    schema["properties"] = {
        "observation": {"type": "string", "enum": list(SUGGESTIONS)},
        **schema["properties"],
    }
    schema["required"].insert(0, "observation")
    return policy + "\n" + POLICY
