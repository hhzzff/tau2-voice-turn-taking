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

## Local User Simulator

本地模拟器用 X-ASR 听取已播放的助手语音，用同一个 Qwen3.5-9B 判断何时接话、生成用户台词，再用 Qwen3-TTS 流式发声。合作者可以用一份 UTF-8 Markdown 定义用户的接话偏好、说话方式和短附和。Python 管理场景事实、agenda 和话权，语言、音色及附和录音池由运行配置选择。

在本仓库根目录运行下面的命令，即可离线查看一条样例会用哪份人格、哪种声音和哪些附和。预览只读取配置和本地素材，无需模型或密钥。

```bash
uv sync --extra local-user
source .venv/bin/activate
cards=src/experiments/tau_voice/local_user/personas
examples=src/experiments/tau_voice/examples
python -m experiments.tau_voice.duplex_bench local --config "$examples/local_user_config.json" \
  --persona "$cards/impatient.md" --scenes I02 --preview
```

省略 `--persona` 默认使用普通用户。复制任一示例即可定制。已有中文配置包含 19 个场景和 13 段附和，英文配置使用已选的 VCTK p294 音色，可直接预览 6 个兼容场景。实际通话、启动本地服务、试听录音、换音色和添加附和的步骤见下方指南。

[合作者操作指南](src/experiments/tau_voice/local_user/README.md) · [普通用户](src/experiments/tau_voice/local_user/personas/normal.md) · [急性子用户](src/experiments/tau_voice/local_user/personas/impatient.md) · [英文配置](src/experiments/tau_voice/examples/local_user_english.json)

## Reference

- [Voice providers and adapter development](src/tau2/voice/README.md)
- [Interaction metrics](docs/interaction-metrics.md) and [domain task evaluation](docs/evaluation.md)
- [CLI reference](docs/cli-reference.md), [contributing](CONTRIBUTING.md) and [project history](CHANGELOG.md)

This fork builds on Sierra Research’s τ-bench and the full-duplex voice benchmark by Soham Ray, Keshav Dhandhania, Victor Barres and Karthik Narasimhan. When citing results, include the relevant upstream paper. [τ-Voice](https://arxiv.org/abs/2603.13686) · [τ²-bench](https://arxiv.org/abs/2506.07982) · [τ-bench](https://arxiv.org/abs/2406.12045) · [τ-Knowledge](https://arxiv.org/abs/2603.04370) · [Upstream repository](https://github.com/sierra-research/tau2-bench) · [MIT license](LICENSE)
