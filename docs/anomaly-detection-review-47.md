# Anomaly detection review after live acceptance

Compared `ca86295...7d56493` on `integration/anomaly-detection-47`
with [issue 47](https://github.com/hhzzff/tau2-voice-turn-taking/issues/47).
The [first review](anomaly-detection-review.md) covered an earlier revision.

## Standards

Documented requirements

1. `duplex_anomalies.py` retained “costs 5” when ASR revised it to
   “costs 50”. This broke the evidence contract in ADR 0003. Complete
   token boundaries now govern retention, including decimal and percentage
   revisions.
2. `duplex_scenario_user.py` treated a user backchannel as taking the
   floor. The glossary and ADR 0003 require the assistant to retain it.
   The detector now shares the controller's floor rule. It also rejects
   a takeover judgment when the user had already yielded.
3. The nested replay generator now documents proposal recording and
   action substitution as required by AGENTS.md and CONTRIBUTING.md.
4. Shortened three lines in the replay, CLI and perception helper to the
   repository's 88-character limit.
5. Historical merge subjects used branch prefixes outside the patterns
   in CONTRIBUTING.md. Existing branch names and history are preserved.

Design judgments

1. Possible Feature Envy in the simulator's inspection of the latest
   ASR snapshot. Perception now selects its own failure snapshot.
2. Possible Primitive Obsession in the shared observation dictionary.
   A Pydantic model now owns the status and evidence revision rules.
3. Duplicated Code in the two simulator test modules. Both now use shared
   timing, PCM and provider helpers in `anomaly_fixtures.py`.

## Spec

1. “Never use an ASR substitution alone to declare a conflicting agent
   fact.” The anonymous Saturday transcript could disappear on a silent
   frame. The detector now retains it and withholds a conflicting Friday
   reported by ASR.
2. “Check new agent evidence” and record “supporting words”. A second
   segment could hide the first at the same checkpoint. Changed segments
   now have separate evidence, onset and labels at the same decision time.
3. “Report … temporary alerts, label changes … and evidence-to-detection
   delay by provider.” The archived playback check measured word availability
   using fixed decisions. The [acceptance report](anomaly-detection-acceptance.md)
   now also covers paired model judgments on the archived prefixes.
4. “Aim for at most 10% added wall time.” The original final pair measured
   +37.46%. The follow-up measured +142.11% with a longer second response.
   The evaluation cadence and opt-in default remain unchanged.
5. “Deliver detection only.” Cancellation markers could split the baseline
   ASR input with detection disabled. Both marker paths now respect the flag
   and have regression tests.

Standards had eight findings, led by incorrect evidence after an amount revision. Spec had five findings, led by false corrections from discarded anonymous text.
