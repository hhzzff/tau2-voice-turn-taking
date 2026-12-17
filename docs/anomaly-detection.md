# Streaming anomaly detection

Turn on passive observation when running an English duplex scenario.

```bash
python -m experiments.tau_voice.duplex_bench run \
  --scenario scenario.json --assistant-observation played_audio \
  --anomaly-detection --output data/simulations/observed
```

The flag also works with `prepare`. A saved scenario can set
`"anomaly_detection": true`. Omitting the run flag inherits the scenario.
Detection defaults to off. With detection enabled, the simulator uses Jev
for anomaly judgments and runtime action selection by default. Set
`TYPESAFE_API` in the environment. The TypeSafe request includes the
topic, user context, heard dialogue and, for action selection, relevant
scheduling information. Audio stays with the configured speech providers. With detection
disabled, the configured user model makes the decisions by default.

Use `--decision-backend jev` on both arms of an on/off comparison to hold
the decision model fixed. Use `--decision-backend user_model` on both arms
to reproduce the original workflow. The same `decision_backend` values
work in scenario JSON. The configured user model (Terra by default)
writes spoken turns, including externally requested corrections. The
controller still enforces scheduling and overlap constraints. Passive
observations never request speech. Jev uses its native Choice output
without fitted thresholds. Missing credentials fail explicitly.
The proportional-only mode lacks played-audio evidence and cannot enable it.

Read `events.json` → `anomaly_observations` in time order. Each entry
describes a checkpoint, including those during user speech, protected
listening or the last answer. No observation adds a Duplex Event or invokes
`notify_anomaly`. The ordinary simulator can still mention a mistake in its
own words. Only a validated and allowed user decision can produce audio.

| Label | Suggested User Reaction |
|---|---|
| Normal | None |
| Incorrect | Correct |
| Irrelevant | Repeat Request |
| Verbose | Adjust Expression |
| Repetitive | Adjust Expression |
| Early Response | Cooperate for a useful grounded question, Reclaim Floor for a disruptive takeover |

## Reading a trace

1. Check `status`, `label` and `suggestion` together. A null label means the
   judgment is unavailable. A conflict beyond the verified prefix can leave
   a supported anomaly on that prefix, with the tail marked uncertain.
2. Compare `native_text` with `asr_text` and `heard_text`. Model transcript
   deltas arrive through the existing agent chunk interface. Proportional
   distribution alone cannot establish playback. Only the matching prefix
   is exposed. A substitution can temporarily hide later words. A revised
   ASR hypothesis may move that boundary. With no usable agent transcript,
   inspect the ASR fallback and its source explicitly.
3. Use `segment_id` to look up `perception.json` and the WAV in
   `heard_audio/`. Each snapshot corresponds to the first `audio_bytes`
   bytes of PCM samples in the file. Check the evidence against the right
   channel of `audio/both.wav`, especially after an interruption.
4. Read the current observation at `detection_seconds`. Keep earlier
   observations when the judgment changes. An earlier Repetitive and a
   later Normal can both be appropriate. The report has no reaction queue.
5. For wall cost, count the standard calls in `decisions`, shared
   observations once with those calls, and standalone observation calls
   separately. Count ASR calls in `perception.json`. Model and ASR durations
   are wall-clock seconds. They do not advance the simulation clock.
   Jev decisions include `jev_seconds`, `action_probabilities` and, for
   spoken turns, `wording_model` and `wording_seconds`. Their combined
   duration is already included in `generation_time_seconds`. Monetary
   cost, when available, covers wording only. If wording fails, the decision
   retains the two durations and the error type. When no wording duration
   comes back, the simulator measures the elapsed time locally.
6. Inspect `llm_calls/*_duplex_jev_*.json` for each successful Jev call.
   The log includes the request body, returned fields and measured duration.
   HTTP headers are excluded. The current assistant segment appears only in
   `latest_assistant` during observation, even when a user interjects. Earlier
   segments remain in history. Jev observations include `judgment_model`
   and `probabilities` in the session report.

The default cadence is one second of simulation time. A fresh sample can
share an ordinary decision. When a decision is suppressed, a separate call
returns only the observation. The scheduler waits for evaluation. Detection
does not request a new turn. See [ADR 0003](adr/0003-anomaly-detection.md).

## English replay

The [development set](../labels/anomoly-detection/README.md) contains 100 cases.
The replay utility pins `user_model` for compatibility with recorded prompts.
This command makes paid model calls using `OPENAI_API_KEY`.

```bash
python scripts/replay_anomalies.py --output /tmp/english-run
```

For an offline check, supply a saved run with its per-case calls. The script
compares the actual requests to the saved requests. Use a fresh output path.

```bash
python scripts/replay_anomalies.py --recordings /tmp/english-run --output /tmp/english-recheck
```

This replay controls ASR, synthesis and the action that reaches playback.
The original proposals remain in `calls.json`. Synthetic PCM markers establish
checkpoint order only. The fixtures include development labels, so the
results describe calibration on seen cases.

## Evidence timing

`audio_end_seconds` marks the latest audible frame included in this
checkpoint. `supporting_words` retains the first heard prefix supporting a
continuing positive judgment, and `evidence_seconds` retains that prefix's
audio cutoff. A changed segment, label, suggestion or incompatible revision
starts fresh. These fields provide a checkpoint estimate. To measure true
word-to-detection delay, align the critical word independently against the
recording and subtract its end time from `detection_seconds`.

When a user speaks over the same identified reply, the observer preserves
the original floor status and native transcript. Without an utterance ID,
continuous playback is the only cue available across that overlap. A silent
gap may split the reply. Different spelling, unsupported number formats and
ASR substitutions can limit the common prefix. Check `alignment_uncertain`
and `missing_evidence` separately from confident Normal judgments.

See the [acceptance report](anomaly-detection-acceptance.md) and
[review findings](anomaly-detection-review.md).

## Multiple segments and revisions

If two assistant segments arrive before a check, the report can contain
two rows with the same detection time. Each row covers one changed segment.
An earlier segment receives an observation-only call without the later
reply in context. The latest segment can share the ordinary decision. This
can add calls, but never adds a user action.

An anonymous transcript can arrive before speech. The detector keeps it
pending until audio plays, ignoring the scheduler's initial silent greeting.
A cancellation clears pending text. If recognition changes an amount from
5 to 50, the new amount gets its own evidence time even if both judgments
are Incorrect.

A user backchannel leaves the floor with the assistant. If the model
proposes Early Response without an unfinished user turn at onset, the
report records `invalid_observation` with no suggestion. The ordinary
user action is validated independently.
