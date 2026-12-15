# Task-scoped prompts for the continuous user

See [the opt-in I08 configuration](../src/experiments/tau_voice/examples/local_user_tasks.json).
Pass this JSON as the local runner's `--config` or copy its prompt fields into a
deployment config. The target never receives the simulator's private agenda.

* `global_prompt` adds up to 200 characters to the built-in policy for the session.
* `personality` reuses the cloud UserPersonality model. Its assertiveness and
  emotional_volatility override conflicting style hints on the Markdown card.
  Delivery style changes for a verified correction. The TTS voice stays fixed.
* `task_prompts[scene_id][task_id]` holds a prompt of at most 160 characters,
  stage IDs and up to three checks. Inline scene definitions can also use
  `scenario_runtime.task_prompts` and stage `task_id`. Config overrides by task ID.
  Only the active task is included. The old task is excluded when the agenda moves.
  Keep future facts in the appropriate private stage, outside shared task prose.

No extra detector call runs. The review model judges the delivered question and
the observed response. The controller checks quotes against both speakers before
a repair, then passes the verified point to the existing expression model.
A repair leaves the cursor unchanged. The next review cannot repair a repair.

For `missing`, prefer the optional `requested` map from an existing review criterion
to literal words in the question. Only fully delivered words participate. A
mixture of answered and unanswered fields after normal completion permits one
focused follow-up. The literal check trades recall on paraphrases for precision.
Without anchors, a model-proposed omission needs mixed criteria and both quotes.
`irrelevant` requires a completed reply. `conflict` can also interrupt at an
allowed opportunity with a high-assertiveness persona and timestamped evidence.
Quote checks cannot prove a semantic contradiction. Evaluate false positives
before enabling a rule on new tasks.

Controlled playback, recall probes, variant selection and private field templates
keep their existing protections. Anomaly reactions only apply before eligible
question or closing stages in the same task. Without task configuration the
existing scene agenda is unchanged. Audit `local_request`, `local_result` and
`anomaly_review` alongside delivery receipts.
