# τ-bench duplex voice turn-taking

Evaluate how a voice model handles interruptions, background speech, backchannels, sentence completion and acoustic clarification in a live, two-way conversation. This fork extends the upstream τ-bench framework.

## Run the duplex benchmark

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Voice dependencies require PortAudio development headers and FFmpeg. On Debian/Ubuntu install `portaudio19-dev`, `ffmpeg` and a C compiler. On macOS run `brew install portaudio ffmpeg`.

```bash
git clone https://github.com/hhzzff/tau2-voice-turn-taking.git
cd tau2-voice-turn-taking
uv sync --extra voice
cp .env.example .env
uv run python -m experiments.tau_voice.duplex_bench list
```

The event catalog runs offline. To record a conversation, add your credentials to `.env` and follow the first official-provider example in the [duplex benchmark guide](src/experiments/tau_voice/DUPLEX_BENCH.md). It uses a single OpenAI key for the voice model, text user, speech synthesis, transcription and judge. The guide also covers model and route selection, event coverage, acoustic clarification and reassessment.

To use an installed model, see the [adapter interface](src/tau2/voice/README.md#connect-an-open-model) and [MiniCPM setup](adapters/minicpm/README.md). For text-based domain tasks, see [Getting Started](docs/getting-started.md).

## Reference

- [Voice providers and adapter development](src/tau2/voice/README.md)
- [Interaction metrics](docs/interaction-metrics.md) and [domain task evaluation](docs/evaluation.md)
- [CLI reference](docs/cli-reference.md), [contributing](CONTRIBUTING.md) and [project history](CHANGELOG.md)

This fork builds on Sierra Research’s τ-bench and the full-duplex voice benchmark by Soham Ray, Keshav Dhandhania, Victor Barres and Karthik Narasimhan. When citing results, include the relevant upstream paper. [τ-Voice](https://arxiv.org/abs/2603.13686) · [τ²-bench](https://arxiv.org/abs/2506.07982) · [τ-bench](https://arxiv.org/abs/2406.12045) · [τ-Knowledge](https://arxiv.org/abs/2603.04370) · [Upstream repository](https://github.com/sierra-research/tau2-bench) · [MIT license](LICENSE)
