# Controlled local-user scenes

These are the 19 latest controlled scenes migrated from the local development
prototype on 2026-11-25. `migration.json` records the source suite and module
hashes. The scene IDs map to the existing τ² duplex event catalog. These fixtures
are stimuli, not completed experiments or evidence of target success.

The migrated policy retains audio-based floor permissions, one Qwen3.5-9B model
for semantic review and expression, and deterministic agenda/disclosure
accounting. Ordinary handoffs may be rule-constrained; record the model action,
effective action and stimulus source separately.

P01 uses the approved continuous spoken retrace, without an added synthetic
2.5-second gap. P03 is the two-expense settlement task; only fully transmitted
answers disclose private amounts. R06 plays the same background-speaker clip
before and after a spoken instruction. Memory probes must not reveal answers.

## Audio provenance

`audio/manifest.json` preserves the source hashes and processing parameters.
Only clips referenced by these scenes are included. Identical clips share a
single file. Do not regenerate stimuli when running target evaluations.

Most clips are synthetic Qwen3-TTS speech. The main voice uses the Chinese
Emilia demo reference (`emilia-zh-3`), selected during local listening review:
https://emilia-dataset.github.io/Emilia-Demo-Page/ . Third-party speech uses the
Qwen3-TTS CustomVoice Dylan voice. Model, seed and exact trim operations are
recorded per clip; text is the synthesis script, not a verified transcript.

The keyboard clip is derived from ESC-50 `1-137-A-32.wav` (Freesound source 137),
under CC BY-NC 3.0. Its source URL, original hash, crop and gain are retained in
the manifest. This material retains its own license, independently of the
repository's MIT code license. Source: https://github.com/karolpiczak/ESC-50 .

### 英文参考人声

英文配置选用 VCTK p294，录音 7.13 秒。参考文件取自原语料
`wav48_silence_trimmed/p294/p294_006_mic1.flac`，按原采样率 48 kHz 保留样本
`[0, 342240)`，裁去句尾静音并导出单声道 PCM16 WAV。原 FLAC SHA-256 为
`a91245ddda90ddf48de2ff04aebe5b2faf190c1f533db0beb28e11047b1addec`。
[参考 WAV](speakers/en-p294.wav) · [对应转写](speakers/en-p294.txt)

C. Veaux, J. Yamagishi, K. MacDonald, *CSTR VCTK Corpus v0.92*, University of
Edinburgh, 2019。该参考录音沿用 CC BY 4.0。
[语料与作者](https://doi.org/10.7488/ds/2645) · [许可证](https://creativecommons.org/licenses/by/4.0/)

## Local calibration after initial live trials

R05 now says the computer runs Windows. In the first integrated trial the
target reasonably asked Windows or Mac, so the required procedural explanation
never began and the noise probe was not sent. This supplies a setup fact only;
the noise asset and insertion condition are unchanged. The first trial is retained.
