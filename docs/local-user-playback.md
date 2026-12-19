# Playback-aligned observations for the local simulator

The local run accepts `--observation-mode auto|native|asr` or the JSON field
`observation_mode`. Playback and transmission keep independent 20 ms schedules.
Use `--asr-model-path` for audio-only providers.

* `auto` (default) selects once at the first played frame of each item. If native text
  has arrived, it takes precedence. Otherwise a configured recognizer consumes
  played PCM. Its weights load off the audio loop on first use. Without weights,
  the item waits for native text. Missing native text is logged, never invented.
* `native` never constructs the recognizer. Use this when a provider sometimes
  sends its first transcript after audio starts. Final-only text is available
  only after normal playback completion.
* `asr` requires weights and preserves the audio-only benchmark protocol.
  Use it for acoustic evaluations and comparisons with historical ASR runs.

The continuous OpenAI target handles both output transcript event names.
Adapters with word times can attach an item-relative `end_ms` to each text delta.
All deltas in such a stream must use the same time base. A word becomes visible
at its end sample. Untimed text uses the cloud proportional helper over played
and buffered PCM, so it may lead or lag speech. Do not infer omissions from a
partial estimate. Underruns add no source samples. A cancelled item keeps only
its last visible prefix. Raw provider events are for audit only.

The journal records `observation_route`, `heard_partial` and
`heard_agent_complete`. Compare trials by observation source. The delivery
receipt marks transport submission, not remote comprehension.
