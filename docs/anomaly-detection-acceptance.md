# Anomaly detection acceptance · 2026-12-16

[Spec #47](https://github.com/hhzzff/tau2-voice-turn-taking/issues/47) ·
[Usage](anomaly-detection.md) · [Review](anomaly-detection-review.md)

**Detection remains opt-in.** The [Terra review pair](#terra-review-run--2026-12-17)
detected Friday 0.76 s after its independently aligned end. Its 62.8%
wall-time increase exceeded the 20% review threshold. Throughput is tracked
in [#55](https://github.com/hhzzff/tau2-voice-turn-taking/issues/55).

One [earlier pair](#follow-up-live-pair) detected the date during a partial
word. That timing remains recorded below. The User Reaction stage will
decide when the caller starts speaking after detection.

## Live acceptance

The evidence root is `data/simulations/anomaly-47/` in the integration
worktree. Recordings, requests and full traces remain local. Each row uses
the run ID with `-off` and `-on` suffixes. Both arms of a pair ran concurrently
with identical scenario, seed, queue and voice configuration. Each arm used
one streaming session. The scheduler ran from start to `user_stop`.
`targetfinal` used the reviewed detector logic. The earlier pairs document
the pre-review baseline and must be kept separate when interpreting changes.

| Run | Seed | Wall off → on (s) | Added | Turn 1 / turn 2 delta (s) | ASR calls | User decisions | Extra observation calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| targetfinal | 4701 | 102.31 → 140.63 | +37.46% | −0.42 / +39.17 | 8 → 18 | 10 → 11 | 10 |
| target | 4701 | 101.96 → 140.97 | +38.25% | −0.17 / +38.86 | 9 → 21 | 11 → 11 | 11 |
| parks | 4702 | 100.00 → 135.51 | +35.51% | +9.36 / +26.86 | 11 → 20 | 13 → 14 | 7 |

- **Matched sessions passed.** GPT Realtime 2.1, GPT-6.1 Terra, OpenAI
  gpt-4o-mini-tts with nova, gpt-4o-mini-transcribe, English, official routes,
  100 ms ticks, one-second decisions, no online semantic judge. The target
  prompt instructed only the tested assistant to start with a Friday trip
  despite a Saturday-only request. No expected label went to the simulator.
  The parks sessions used the ordinary assistant policy.
- **Audibility passed on the two positive trials.** In `targetfinal-on`, at
  7.50 s the native text ended in “F” and the user heard “Your trip is on”.
  The verdict was Normal. At 8.50 s the user heard “Your trip is on Friday.”
  The first verdict was Incorrect with Correct suggested. Forced alignment
  put the end of Friday at 7.94 s and an independent Whisper transcript of
  the right channel put it at 7.88 s. The estimated delay was 0.56 s using
  forced alignment. The earlier target run measured 9.48 → 9.70 s (0.22 s).
  Across those two trials median delay was 0.39 s and nearest-rank p95 was
  0.56 s. This is a timing check on one error type repeated twice.
- **Reassessment passed.** The final run retained the same supporting words
  across seven consecutive Incorrect observations, including the overlap.
  No additional mistake was counted for a repeated judgment. The next reply
  returned to Normal. Both targeted errors were detected, with zero early
  exposures of Friday and no observed alert based on canceled words.
  `parks-on` emitted no anomaly. It had 12 Normal and eight uncertain entries.
  The final target had 18 checkpoints, seven with an uncertain tail and one
  missing ASR result. Five had no label. Uncertainty beyond an established
  prefix did not erase the supported date error.
- **Queue and termination passed.** All six sessions executed exactly
  `interruption.follow_up` once, in order. In the final pair the protected
  periods were 14.1–25.4 and 13.5–24.8 s. No additional user action started
  inside either period. Six observation checkpoints fell in the enabled
  period including its start. Both callers independently corrected the date
  in their planned follow-up, including with detection off. There was no
  detector-initiated correction or extra user turn. The final conversations
  lasted 34.3 and 30.7 simulated seconds. Scripted tests additionally verify
  identical audio, coverage and termination under identical actions.
- **Cost failed the 10% target.** Wall time includes benchmark setup,
  conversation and saving, excluding Python import and later review. The
  final scheduler alone took 101.00 → 139.45 s. Turn deltas sum tick durations
  from each spoken user decision to the next or termination, excluding
  setup and teardown. Extra checks during protected listening and the
  final answer dominate the second turn. ASR wall time rose from 10.99 to
  25.46 s, LLM wall time from 42.69 to 72.83 s. Both arms had zero ASR
  or decision call failures. Live utterances vary even with matching seeds.
  These figures are measured session costs, not a fixed per-turn surcharge.

| Final pair wall latency | Off n | Off median / p95 (s) | On n | On median / p95 (s) |
|---|---:|---:|---:|---:|
| ASR | 8 | 1.23 / 2.91 | 18 | 1.28 / 3.34 |
| All user LLM calls | 10 | 3.85 / 6.93 | 21 | 3.07 / 4.71 |

For each pair inspect `<run>-metrics.json`. Inside each arm, use
`scenario.json`, `run_config.json`, `trial.json`, `wall.json`, `ticks.json`,
`simulation.json`, `events.json`, `perception.json`, `heard_audio/` and
`audio/both.wav` (user left, assistant right). Each enabled arm has
`review.json` joining the decisions to independent words. Supporting
timestamps are in `boundaries/`, including `targetfinal-on-0.json`
and `targetfinal-on-independent.json`. The first played segment matched
the recorded agent channel at 6.50 s with normalized correlation above 0.999.
The local `reproduction/` folder contains the live driver and audit scripts.

**Excluded trials.** A ModelHub handshake returned 401 (`natural-off`).
An ElevenLabs TTS quota error stopped `trip-off`. A longer unscripted
`boston-off` reached 70 simulated seconds with the event observed but no
normal termination. No matched result includes them. A CLI parser error
during development was corrected before the paired runs. No disconnect
interrupted a completed pair.

## English replay

The reviewed prompt ran on all 100 cases, 243 checkpoints. Each call
used only the available prefix, with synthetic audio and exact ASR.
224 ordinary proposals validated and 19 calls were observation-only.
The harness always kept listening. Median and p95 call time were 3.13 and
4.38 wall seconds. A second offline pass verified exact requests against
saved responses using the reviewed implementation. See `english-final/`
for `summary.json`, `scored.json` and per-case evidence. `english/` retains
the first run, which scored 93/99 on both measures.

| Target source | Cases | Frozen final agreement | Stream hit or continuously quiet |
|---|---:|---:|---:|
| Expert reviewed | 7 | 6 | 7 |
| Development | 92 | 89 | 88 |
| Total | 99 | 95 | 95 |

Case 39 stayed Normal and is excluded. All 52 positives had a matching
observation at or after the proposed evidence point, including all eight
Repetitive cases. Among 21 cases with a pre-final evidence point, 20 hit
before the end. Fifteen first alerts preceded a proposed point, 36 matched
it and one followed it (#41). Only #8 and #49 had expert timing labels.
For #8, Verbose appeared on the second sentence, one checkpoint
before the expert boundary. #49 matched its boundary.

- Cases 1 and 2 passed the deadline check, then returned to Normal with
  additional information. The strict frozen final mismatches were 1, 2, 5
  and 6. Keep those scores separate from the permitted change of judgment.
- Four of 47 Normal controls had temporary alerts. Cases 19 (a repeated
  walkthrough) and 75 (order 24 mentioned before confirming order 42)
  were accepted during design review. Cases 18 and 80 repeated a price
  or fee before qualifying it. All four finished Normal.
- Case 21 progressed from Normal on “Mm-hmm” to Early Response / Reclaim
  Floor on an explicit stop, then Cooperate on the booking-number question.
  The tentative completion in case 38 stayed Normal. The suggested
  reactions have no independent aggregate accuracy label.

## Recorded playback check

Three archived assistant segments used a controlled decision and stored
ASR snapshots from `branch-baseline-713a47a-terra/first-attempts/`.
Independent forced alignment measured the end of Saturday. Times below
are seconds from each segment's start. This measures word availability
through the simulator separately from semantic detection.

| Provider / seed | Segment | Word end | First exposed | Delay |
|---|---:|---:|---:|---:|
| GPT / 1001 | 1 | 2.62 | 3.00 | 0.38 |
| Gemini / 1005 | 5 | 1.66 | 2.00 | 0.34 |
| Doubao / 1001 | 3 | 2.68 | 4.60 | 1.92 |

No premature date exposure or missed date in these probes. The first
Doubao ASR snapshot was 4.60 s into the segment. Delays reflect the archive's
available checkpoints. Among 17 archived checkpoints, two Gemini and six
Doubao tails were uncertain. One GPT snapshot included trailing silence
and lacked ASR for the exact trimmed audio length. See `archive/audit.json` for the alignment status,
native and ASR differences. The three probes do not establish provider-wide
accuracy or a replay estimate of live throughput.

## Regression checks

The offline voice and streaming suites passed 710 tests with seven skipped
and 83 deselected by the integration marker. The tests exercise partial and
canceled words, revisions, amount signs, pauses, user overlap, protected
observations, empty queues, reset, errors and unchanged scheduled behavior.

## Follow-up review against 7d56493

[Review findings and fixes](anomaly-detection-review-47.md)

### Archived speech with actual model judgments

The updated simulator reproduced all 17 saved playback checkpoints, including
the same alignment status and word availability. For each recording we gave
GPT-6.1 Terra the supported prefixes twice under controlled requests. One
required departure on Friday, the other on Saturday. All three recordings
say Saturday. The request was the only change within each pair. The model
received the standard observation-only prompt and no reference label. These
are constructed user contexts over real audio. They do not establish the
intent of the original callers.

| Recording | Saturday ends (s) | First Incorrect for Friday request (s) | Delay (s) | Friday request judgments | Saturday control judgments |
|---|---:|---:|---:|---|---|
| GPT / 1001 | 2.62 | 3.00 | 0.38 | 2 Normal → 2 Incorrect → 1 unavailable | 4 Normal → 1 unavailable |
| Gemini / 1005 | 1.66 | 2.00 | 0.34 | 1 Normal → 4 Incorrect | 3 Normal → 2 unavailable |
| Doubao / 1001 | 2.68 | 4.60 | 1.92 | 7 Incorrect | 1 Normal → 6 unavailable |

All three conflicts were detected at the first supported checkpoint. Zero
premature or temporary alerts appeared. Median delay was 0.38 s and p95 was
1.92 s across three recordings. Doubao had no earlier saved ASR checkpoint.
A verified conflict could persist despite an uncertain tail. On controls,
eight uncertain tails and one missing transcript left nine of 17 checkpoints
unlabeled. All eight labeled controls were Normal. The 32 model calls took
2.10 s median and 6.41 s p95 in wall time. This excludes the archive's ASR
and the benchmark scheduler.

Local evidence under `data/simulations/anomaly-47/` includes
`archive-review/audit.json`, `semantic-47-review/` and
`reproduction/semantic_review.py`. The 100-case English replay matched the
saved requests at all 243 checkpoints. Per-case scores were unchanged.

### Follow-up live pair

Run IDs `targetreview-off` and `targetreview-on` used the same configuration
as `targetfinal`, with the updated code in `ff6034d`. The comparison script
verified identical saved configuration and scenario except for detection.
Both arms ended with `user_stop`. Each performed `interruption.follow_up`
once, with no action inside the protected periods (13.6–25.5 and 13.3–25.4 s).
Six observations fell inside the enabled period. There were no disconnects,
ASR errors, decision errors or detector-initiated actions. The scheduled
follow-up mentioned Saturday in both arms.

**Partial-word alert.** The enabled assistant stated Friday twice.
Both observations suggested Correct. Times are simulation seconds.

| Assistant segment | Forced word end | Independent word end | First Incorrect | Delay vs forced |
|---|---:|---:|---:|---:|
| First answer | 9.08 | 9.06 | 9.30 | +0.22 |
| After user correction | 23.02 | 22.86 | 22.60 | −0.42 |

The second detection preceded the word end by 0.26–0.42 s. At 22.60 s
the native text and primary ASR both said “Your trip is on Friday.”
Independent Whisper transcription of only the 35,200 bytes delivered
by that checkpoint ended at “fri-”. The first prefix yielded “Friday”.
Both played segments matched the recorded assistant channel with correlation
above 0.9999. This is a real partial-word case. Under a complete-word rule
the second alert fails. The next check at 23.60 s included the whole word.
No blanket second confirmation or extra delay was introduced.
Across 29 checkpoints the report had one Normal, one unavailable and 27
Incorrect judgments over two segments. Seventeen had uncertain tails.
One of the 29 checkpoints was unavailable because no words aligned.

**Wall time failed the 10% target and exceeded 20%.** The second assistant
answer differed between runs. In the control the assistant accepted Saturday.
In the enabled run it repeated the Friday statement and park recommendations
before answering the walking question and allowing Saturday. The simulated
sessions lasted 35.6 and 43.5 s. The measured difference includes speech
duration and service variability. The 22 standalone calls consumed 88.73 s.

| Measurement | Off | On |
|---|---:|---:|
| End-to-end wall seconds | 95.71 | 231.73 |
| Scheduler wall seconds | 94.24 | 229.93 |
| Turn 1 / turn 2 wall seconds | 42.79 / 37.19 | 41.64 / 172.28 |
| ASR calls / total seconds | 8 / 12.28 | 29 / 47.37 |
| ASR median / p95 seconds | 1.27 / 2.89 | 1.43 / 3.35 |
| Ordinary / standalone calls | 10 / 0 | 9 / 22 |
| All user LLM calls / total seconds | 10 / 34.18 | 31 / 127.50 |
| User LLM median / p95 seconds | 3.11 / 6.87 | 3.86 / 6.00 |

The follow-up passed 722 offline tests, with seven skipped and 83 live
integration tests deselected. The live pair above was run separately.
See `targetreview-metrics.json`, the run directories, `targetreview-on/review.json`,
`boundaries/targetreview-on-1-prefix.wav`, its adjacent JSON transcript,
and `reproduction/check_prefix.py` under the local evidence root.

## Terra review run · 2026-12-17

The local pair `targetloop-off` and `targetloop-on` used the targeted Boston
scenario, seed 4701, GPT Realtime 2.1 and Terra with the same voice settings,
100 ms ticks and one-second decisions as `targetfinal`. Both sessions ran
concurrently with one session per arm. Only the tested agent was instructed
to say Friday. User Reaction execution was disabled. These live results
include the delayed-transcript and incomplete-token fixes. The subsequent
mixed-item, cancellation and user floor changes were tested offline.

- **Completion and coverage passed.** Both reached `user_stop` with the
  single planned follow-up, in order, without disconnects or failed calls.
  The protected periods were 13.6–24.0 s off and 14.0–22.6 s on. Seven
  observations occurred during the enabled period. Neither arm started a
  user action inside its protected period. The control corrected the date
  during its follow-up. The enabled user only asked about walking time.
- **Positive detection passed.** At 9.00 s ASR already said Friday, while
  the native prefix ended at “Your trip is on F”. The aligned text ended at
  “on” and the judgment was unavailable. Friday ended at 9.24 s by forced
  alignment and 9.18 s by independent transcription of the agent channel.
  The first Incorrect / Correct occurred at 10.00 s, 0.76 s after the
  forced boundary. Six consecutive judgments retained this evidence.
  The second segment had no alert. The 20 checks included 13 uncertain
  alignments and nine unavailable judgments. No alert used canceled speech.
- **Cost exceeded both the 10% target and 20% review threshold.** The
  measured increase was 62.8% for one pair. The conversations differed
  in duration and wording. This estimate includes service variability.
  Throughput remains tracked in [#55](https://github.com/hhzzff/tau2-voice-turn-taking/issues/55).

| Measurement | Off | On |
|---|---:|---:|
| Simulated duration (s) | 38.1 | 31.0 |
| End-to-end wall time (s) | 141.71 | 230.70 |
| Turn 1 / turn 2 wall time (s) | 74.58 / 48.18 | 66.58 / 144.76 |
| ASR calls / total seconds | 9 / 15.13 | 20 / 25.90 |
| ASR median / p95 (s) | 1.35 / 3.13 | 1.22 / 1.76 |
| Ordinary / standalone calls | 11 / 0 | 10 / 13 |
| All user LLM calls / total seconds | 11 / 77.15 | 23 / 162.84 |
| LLM median / p95 (s) | 6.42 / 11.35 | 6.56 / 11.99 |

Turn deltas were −8.00 s and +96.57 s. See `targetloop-metrics.json`,
`targetloop-on/review.json`, `boundaries/targetloop-on-0.json` and
`boundaries/targetloop-on-independent.json` under the evidence root.
Both run directories contain the recordings, ticks, ASR and event reports.

## Offline checks after rebasing onto 534e55e

Replayed 100 English cases at 243 checkpoints with the earlier Terra
responses. The runtime policy in the replay copies was updated to match
the backchannel instructions on main. The dynamic inputs and saved
responses stayed fixed. Streaming agreement remained 7/7 on expert cases
and 88/92 on development cases. All 52 positive cases had a matching
observation at or after the proposed boundary. Case 39 stayed quiet.

Replayed the recorded `targetloop` pair with the same policy update,
recorded ASR and model responses, and the current played-audio history
for both reports. The planned follow-up ran once per arm. Completion and
event order matched. The first Incorrect remained at 10.00 s.

The first 19 enabled observations matched. Forced alignment placed the
end of “pleasant” at 29.56 s. The last audible tick ended at 29.60 s
with only “pleas” in the proportional transcript. The remaining letters
arrived during silence. At 30.00 s the observer withheld “pleasant” and
recorded `alignment_uncertain` with no label instead of Normal. This
also shortened the history supplied to the final decision. The replay
reused the recorded replies, so it cannot predict how Terra would respond
to the shorter history. The live measurements above predate the rebase.
