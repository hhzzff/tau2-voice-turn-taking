"""Passive judgments of heard assistant speech, independent of planned events."""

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
- If user_was_mid_sentence_at_agent_onset is true and the agent takes the floor,
  choose EarlyUseful for a grounded, necessary question that the user can answer
  now, even if the agent explicitly stops them. EarlyDisruptive for unsupported
  guesses that redirect the user, premature execution or derailment. Acknowledgments,
  tentative collaborative completions and encouragement to continue are Normal.
  Never infer a takeover from tone or a wait action.
- Incorrect requires a demonstrable conflict with user facts, common knowledge
  or a prior claim. A question seeking confirmation is not a claim.
- Irrelevant requires clear departure from the goal. Allow setup and incomplete clauses.
- Repetitive means redisclosing an already acknowledged point from an earlier turn
  without a request for it. Allow a requested recap or a repeated prefix needed to
  give a new qualification.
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


def checkpoint(history, now, shared):
    """Keep the alignment references for review, separate from the prompt."""
    latest = next(row for row in reversed(history) if row["role"] == "assistant")
    return {
        "segment_id": latest["segment_id"],
        "user_was_mid_sentence_at_agent_onset": latest[
            "user_was_mid_sentence_at_agent_onset"
        ],
        "text_source": latest["text_source"],
        "native_text": latest["native_text"],
        "asr_text": latest["asr_text"],
        "heard_text": latest["text"],
        "audio_start_seconds": latest["seconds"],
        "evidence_seconds": latest["audio_end_seconds"],
        "detection_seconds": now,
        "status": latest["status"],
        "context": heard_conversation(history),
        "label": None,
        "suggestion": None,
        "shared_decision": shared,
        "generation_time_seconds": None,
    }


def add_observation(policy, payload, row):
    """Request one observation before the independent user action, if any."""
    payload["user_was_mid_sentence_at_agent_onset"] = row[
        "user_was_mid_sentence_at_agent_onset"
    ]
    schema = payload["decision_schema"]
    schema["properties"] = {
        "observation": {"type": "string", "enum": list(SUGGESTIONS)},
        **schema["properties"],
    }
    schema["required"].insert(0, "observation")
    return policy + "\n" + POLICY


def read_observation(output, row):
    """Strip the observation before validating the independent user action."""
    code = output.pop("observation", None)
    if not isinstance(code, str) or code not in SUGGESTIONS:
        row["status"] = "invalid_observation"
        return
    if row["status"] != "ok" and code == "Normal":
        return
    row["label"] = "Early Response" if code.startswith("Early") else code
    row["suggestion"] = SUGGESTIONS[code]


def failed_asr(now, shared, exc):
    """Mark the unavailable evidence without inventing a heard prefix."""
    return {
        "detection_seconds": now,
        "shared_decision": shared,
        "status": "asr_failed",
        "error_type": type(exc).__name__,
        "evidence_seconds": None,
        "segment_id": None,
        "text_source": None,
        "native_text": None,
        "asr_text": None,
        "heard_text": "",
        "user_was_mid_sentence_at_agent_onset": None,
        "label": None,
        "suggestion": None,
        "generation_time_seconds": None,
    }
