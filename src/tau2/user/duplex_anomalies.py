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


def checkpoint(history, now, shared, *, failure=None, snapshot=None):
    """Keep the alignment references for review, separate from the prompt."""
    if failure is not None:
        history = [row for row in history if row["role"] == "user"][-60:]
        latest = snapshot or {}
    else:
        latest = next(row for row in reversed(history) if row["role"] == "assistant")
    row = {
        "segment_id": latest.get("segment_id"),
        "user_was_mid_sentence_at_agent_onset": latest.get(
            "user_was_mid_sentence_at_agent_onset"
        ),
        "text_source": latest.get("text_source"),
        "native_text": latest.get("native_text"),
        "asr_text": latest.get("asr_text"),
        "heard_text": latest.get("text", ""),
        "audio_start_seconds": latest.get("seconds", latest.get("audio_start_seconds")),
        "audio_end_seconds": latest.get("audio_end_seconds"),
        "evidence_seconds": None,
        "supporting_words": None,
        "detection_seconds": now,
        "status": latest.get("status", "asr_failed"),
        "context": heard_conversation(history),
        "label": None,
        "suggestion": None,
        "shared_decision": shared,
        "generation_time_seconds": None,
    }
    if failure is not None:
        row["error_type"] = type(failure).__name__
    return row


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


def read_observation(output, observations):
    """Strip the observation before validating the independent user action."""
    row = observations[-1]
    code = output.pop("observation", None)
    if not isinstance(code, str) or code not in SUGGESTIONS:
        row["status"] = "invalid_observation"
        return
    if row["status"] != "ok" and code == "Normal":
        return
    row["label"] = "Early Response" if code.startswith("Early") else code
    row["suggestion"] = SUGGESTIONS[code]
    # This is the first checkpoint supporting the continuing judgment, never
    # a word timestamp. A changed label, reaction or ASR prefix resets it.
    prior = observations[-2] if len(observations) > 1 else None
    if (
        prior
        and prior["segment_id"] == row["segment_id"]
        and prior["label"] == row["label"]
        and prior["suggestion"] == row["suggestion"]
        and prior["supporting_words"]
        and row["heard_text"].startswith(prior["supporting_words"])
        and (code != "Normal" or row["heard_text"] == prior["heard_text"])
    ):
        row["supporting_words"] = prior["supporting_words"]
        row["evidence_seconds"] = prior["evidence_seconds"]
    else:
        row["supporting_words"] = row["heard_text"]
        row["evidence_seconds"] = row["audio_end_seconds"]
