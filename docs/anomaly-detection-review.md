# Review of the anomaly detection integration

The reviews compared `ca86295...f8d225a` against [#47](https://github.com/hhzzff/tau2-voice-turn-taking/issues/47). The fixes below follow that review.

## Standards

Three documented requirements needed attention.

1. ADR 0003 requires consistent evidence and source attribution. A minus sign was dropped in comparisons, and a punctuation-only model transcript could lead to ASR being attributed to the model. Sign-aware matching and explicit source selection address both.
2. The CLI and scenario duplicated the opt-in default. Both now use the configuration constant. The run override retains an unset state.
3. The perception helper handling transcript fragments and audio required a docstring. It now describes their association.

Three design observations concerned duplicate report shapes, repeated synthesized audio in tests and how to discover the replay utility. Success and failure records now share one constructor. Tests share the synthesis fixture. The standalone replay command stays in `scripts/` with instructions in [the guide](anomaly-detection.md).

## Spec

1. The highest-risk error reset alignment at a user interruption. An ASR substitution could become a new fact and the assistant's original floor status could change. Regression tests cover a continued item ID and uninterrupted anonymous playback. The opt-in path keeps the overlapping utterance.
2. A moving playback timestamp obscured the evidence for a continuing judgment. The report now retains the supporting prefix, the first associated cutoff and the latest cutoff. Independent word timestamps remain necessary to measure delay.
3. In the first replay, case 2 missed the repeated deadline, case 21 missed the initial takeover and case 38 misread a collaborative completion. The revised instructions address these distinctions. The second replay checks all 243 checkpoints.
4. A strict final-label score penalized a permitted change of judgment in case 1. The replay now reports the deadline check for cases 1 and 2 alongside frozen scores.

No direct execution of a User Reaction, queue manipulation, protocol change or additional conversation turn was found.

Standards had three documented findings and three design observations. The most consequential was signed amounts. Spec had four findings, led by the loss of evidence during overlap.
