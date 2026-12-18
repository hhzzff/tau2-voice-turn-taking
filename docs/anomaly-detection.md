# Streaming anomaly detection

Turn on passive observation when running an English duplex scenario.

```bash
python -m experiments.tau_voice.duplex_bench run \
  --scenario scenario.json --assistant-observation played_audio \
  --anomaly-detection --output data/simulations/observed
```

The flag also works with `prepare`. A saved scenario can set
`"anomaly_detection": true`. Omitting the run flag inherits the scenario.
Use `--no-anomaly-detection` for a matched control. Detection defaults to off.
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

The default cadence is one second of simulation time. A fresh sample can
share an ordinary decision. When a decision is suppressed, a separate call
returns only the observation. The scheduler waits for evaluation. Detection
does not request a new turn. See [ADR 0003](adr/0003-anomaly-detection.md).

## English replay

The [development set](../labels/anomoly-detection/README.md) contains 100 cases.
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

A transcription failure leaves a separate `asr_failed` row with the known
transcript and floor status. The failed segment stays out of the prompt.
Other segments are still checked, including at the end of the conversation.
If transcription recovers during a requested correction, the detector
evaluates the recovered segment separately from the private correction.

An anonymous transcript can arrive before speech. The detector keeps it
pending until audio plays, ignoring the scheduler's initial silent greeting.
If the first audio carries an ID, a transcript matching that ID takes
precedence over pending anonymous text. Cancellation clears pending text.

When the adapter already knows the rest of a word, it marks the unfinished
part of a proportional transcript with `incomplete_transcript_chars`.
For example, hearing only `$9` cannot confirm an amount that the adapter
knows continues to `$9,500`. A provider that has yet to send the rest of the
word cannot supply that boundary. Contractions, signed currency amounts
and percentages are checked as complete units. If recognition changes
an amount from 5 to 50, the new amount gets its own evidence time even
if both judgments are Incorrect.

A user backchannel leaves the floor with the assistant. If the model
proposes Early Response without an unfinished user turn at onset, the
report records `invalid_observation` with no suggestion. The ordinary
user action is validated independently.

A provider can finish sending audio before its transcript arrives.
On a later tick, `late_transcripts` carries the updated text by audio item ID.
Only a matching played segment can use that text, and the same ASR alignment
rule still applies. The simulator keeps earlier observations for comparison.
A change to the known word boundary can also arrive with no new letters.
Canceled items cannot supply late text to a replacement.

If a model call times out, the report records the elapsed wall time at
failure. Count a shared call once in `decisions`. A standalone call records
its duration in `anomaly_observations`. When a scenario supplies only a
topic, both shared and standalone observations use it as the user's goal.

When a single tick spans several audio items, observation separates them
at the played byte boundaries. Delayed words are matched to each item in
playback order. Canceling an item preserves the IDs of earlier completed
items. Silent padding before or after a user utterance does not hold the
floor. An internal pause with more speech queued or an explicit completion
pause can still count as an unfinished user turn. The simulator checks the
first audible sample of the assistant against the user's speech. Starts in
the same initial 10 ms frame count as overlap. Overlap alone does not
establish Early Response.

The backchannel evaluator separates speech across a pause. If both parts
belong to one audio item, the later part may have no new transcript or
may start midway through an amount. In that case the report preserves the
native wording and marks the disputed segment as `alignment_uncertain`.
A partial amount such as the last three digits of `$9,500` cannot justify a
correction. Comparison signs and attached suffixes such as `5+` and `C++`
also require matching evidence.

During silence, proportional transcript updates cannot confirm an ASR
guess. The observer waits for more audible speech from the same item.
This can leave a final word unconfirmed even if it was audible, when
its last letters were distributed over trailing silence.

A full transcript arriving after cancellation may include an unheard
continuation. An item that resumes after another item may have a single
transcript spanning both parts. Keep the previously attributed deltas in
these cases. If no such words were available, retain the delayed text in
the report, mark alignment uncertain and withhold the disputed ASR words.
The runtime field `assistant_text_source` describes the playback mode.
Inspect each entry's `text_source` for its wording source.
