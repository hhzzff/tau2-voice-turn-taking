# Local User Simulator 合作者指南

在项目根目录执行命令。第一次使用先预览 I02（比较两家酒店，中途排除临街选项），有本地服务后再发起真实通话。

## 1. 先选人格，预览一条场景

```bash
uv sync --extra local-user
source .venv/bin/activate
examples=src/experiments/tau_voice/examples
cards=src/experiments/tau_voice/local_user/personas
python -m experiments.tau_voice.duplex_bench local --config "$examples/local_user_config.json" \
  --scenes I02 --persona "$cards/impatient.md" --preview
```

预览输出卡片原文和 SHA-256、语言、说话人、参考音频 SHA-256、可用附和 ID 和场景 ID。此时示例 JSON 中的 ASR 占位路径可以保留。省略 `--scenes` 查看整个可运行集合。显式选择与语言、音色或附和池不兼容的场景时，入口会给出原因。

| 人格卡 | 听到助手开始比较酒店 A 时 | 表达及附和 |
| --- | --- | --- |
| [普通](personas/normal.md)，默认 | 先听清一个要点，在自然短句边界说明自己排除 A | 简短承接，再给需求。倾向中性附和 |
| [急性子](personas/impatient.md) | 已听到足够证据且场景允许插话时，倾向于把握第一个机会 | 需求在前，句子较短。倾向最短的自然附和 |

这描述模型的偏好。实际能否插话，还取决于已播放的助手语音、ASR 可见的证据和本地计算所花的时间。

### 自定义一张卡

复制一个示例，编辑后通过 `--persona` 注入。它是普通 UTF-8 Markdown，整篇进入本地模型，标题供人阅读，无需 YAML 或注册 Python 类。

```bash
cp "$cards/normal.md" ./my-user.md
# 编辑 my-user.md 后执行
python -m experiments.tau_voice.duplex_bench local --config "$examples/local_user_config.json" \
  --persona ./my-user.md --scenes I02 --preview
```

建议分三段写。**接话**写清听到什么才开口、何时可以多等一句。**表达**写清优先说什么、句长和澄清习惯。**附和**写清倾听时偏好的长短、语气。卡里写跨场景偏好。航班日期、预算、私有答案和必须打出的刺激由场景提供。控制细节如下。

- 同一个本地 B 在有选择的时间窗中判断 `WAIT`、`INTERRUPT` 或 `BACKCHANNEL`，收到已播放语音的本地转写、当前 agenda、可选动作和人格。正常交接只允许 `RESPOND` 时会接话，Python 在发声前复核证据和话权。
- B 生成普通用户台词时再读同一张卡和指定的口语语言。Python 管理任务推进、私有事实披露、固定录音及指定模板。任务的 `met` 按场景证据判断。被测助手只收到自己的会话指令和用户发出的声音。
- 附和阶段把同一张卡、已听内容、短音频候选的文本和实测时长交给 B 选择。现有 19 个场景中，R01 明确测试用户附和。人格可以影响时机和选择，增加附和机会需要相应的场景阶段。
- 选择顺序为命令行 `--persona`、JSON 的 `persona_file`、内置 `normal.md`。配置里的 `persona_file` 和 `backchannel.manifest_path` 相对该 JSON 所在目录解析，命令行路径相对当前目录。ASR 权重建议用绝对路径。

历史场景 JSON 保留了迁移时的 `persona` 字段供核对。当前生效的卡以预览和每次运行的 `provenance.json` 为准。

## 2. 准备服务并完成第一次真实通话

需要本地 X-ASR 权重、本地 B 的 chat-completions 服务、绑定参考人声的流式 TTS，以及被测 Realtime 助手的 API key。已有服务时，改示例 JSON 的 `llm.base_url` 和 `tts.url` 即可。模拟器只向被测助手发送音频，实时播放和接收在本地模型推理期间继续。

| 组件 | 默认设置及检查 |
| --- | --- |
| ASR | `GilgameshWind/X-ASR-zh-en` 的 160 ms 版本，进程内 CPU 两线程。指定含有三个 `*-160ms.onnx` 和 `tokens.txt` 的目录 |
| 本地 B | `Qwen/Qwen3.5-9B`，`http://127.0.0.1:8778/v1`。服务需支持 JSON schema 决策、regex 候选约束和 SSE 表达，支持关闭 thinking |
| TTS | `Qwen/Qwen3-TTS-12Hz-1.7B-Base`，中文默认 `8793`，英文示例 `8797`。`GET /health` 报告加载的参考，`POST /synthesize` 返回 16 kHz 单声道小端 PCM16 流 |
| 被测助手 | `--model` 默认 `gpt-realtime-1.5`。将 `OPENAI_REALTIME_API_KEY` 写入仓库根目录的本地 `.env`，或导出到环境变量 |

```bash
# 安装了 hf CLI 时，可这样取得指定版本的中英文 ASR
hf download GilgameshWind/X-ASR-zh-en --revision 689ff18c584d29910da37b6fe904db0c1489c9d1 \
  --include 'deployment/models/chunk-160ms-model/*' --local-dir /tmp/x-asr
asr=/tmp/x-asr/deployment/models/chunk-160ms-model

# 中文 I02，使用默认普通用户。每次选新的输出目录
trial=data/simulations/my-I02-normal
python -m experiments.tau_voice.duplex_bench local --config "$examples/local_user_config.json" \
  --asr-model-path "$asr" --scenes I02 --output "$trial"
python -m experiments.tau_voice.local_user_report "$trial" --serve --port 8796
```

在运行服务的机器打开 `http://127.0.0.1:8796/`。远程机器可转发该端口，也可复制整个试验目录，在自己电脑上打开 `index.html`，保留旁边的场景子目录和 FLAC。左声道是用户，右声道是助手。只对照人格时，固定场景、语言、音色、附和池、目标模型和服务参数，第二次添加 `--persona "$cards/impatient.md"` 并换一个输出目录。每场的 `provenance.json` 保存卡片原文及 SHA-256，`events.jsonl` 保留 B 的输入、输出和最终执行的动作。

### 在自己的 GPU 上启动 B 和 TTS

在支持 Qwen3.5 的 SGLang 环境中启动 B，例如使用 0.5.22。已有服务可直接检查 `curl -fsS http://127.0.0.1:8778/v1/models`。下列两个服务分别在独立终端运行，按显存分配可见 GPU。

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.5-9B --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8778 --dtype bfloat16 --context-length 32768 --mem-fraction-static 0.8
```

英文参考 WAV 和逐字文本已附在仓库中。下面的 TTS 示例使用独立的 Python 3.11 CUDA 环境，模型下载一次，之后从本地目录加载。每个进程固定一个参考，输入一段文本即流式返回该段音频。

```bash
uv venv --python 3.11 .venv-tts
uv pip install --python .venv-tts/bin/python 'faster-qwen3-tts==0.5.4' fastapi uvicorn soxr
.venv-tts/bin/hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir /tmp/local-user-qwen3-tts
voice=data/voice/local_user/speakers/en-p294
.venv-tts/bin/python src/experiments/tau_voice/examples/serve_local_user_tts.py \
  --model /tmp/local-user-qwen3-tts --reference "$voice.wav" --transcript "$voice.txt" \
  --speaker en-p294 --language English --port 8797
```

准备好 ASR 和 B 后，用上面的通话命令换入 [英文配置](../examples/local_user_english.json) 即可听英文 I02。中英文都可以使用两份人格卡，`language` 控制用户生成、TTS 以及助手的会话语言。英文现阶段可选 I02、I03、I04、I05、I07、I08，添加匹配的英文附和池后还可选 R01。其余场景依赖固定中文音频、词面规则或中文记忆保护。这里复用原场景意图，英文台词由 B 现场生成，尚未构成经过双语校准的全量测试集。

## 3. 换音色

默认中文为 `emilia-zh-3`，英文为 `en-p294`（7.13 秒）。自定义时选一段约 5–10 秒、单个说话人、无音乐或重叠声的干净录音，提供参考 WAV 和对应转写。按上一节启动 TTS 时改 `--reference`、`--transcript`、`--speaker`、`--language`。将 `sha256sum reference.wav` 的结果写入模拟器 JSON 的 `tts.reference_sha256`，并填写同名 `tts.speaker` 和对应 `tts.url`。更换音色时可先设 `"backchannel": {"enabled": false}`，再接该音色的附和池。带有原用户固定录音的场景需要配套的同音色素材。[英文录音、来源和许可](../../../../data/voice/local_user/README.md#英文参考人声)

要复用现有中文 13 段附和，需精确复原原先的参考 WAV。以下从锁定版本的 Emilia 中文演示 MP3 完整解码，转写沿用原实验的 ASR 草稿。复制 TTS 启动命令，改用生成的两个文件、`--speaker emilia-zh-3 --language Chinese --port 8793`。[Emilia 来源页](https://emilia-dataset.github.io/Emilia-Demo-Page/)

```bash
curl -fL https://raw.githubusercontent.com/emilia-dataset/Emilia-Demo-Page/40d7af8f5b3b041625482ec342aff01e8a10c8fa/data/pipeline_egs/zh_3.mp3 -o /tmp/emilia-zh-3.mp3
python - <<'PY'
import hashlib
from pathlib import Path

import soundfile as sf

wav = Path("/tmp/emilia-zh-3.wav")
samples, rate = sf.read("/tmp/emilia-zh-3.mp3", dtype="float32")
sf.write(wav, samples, rate, subtype="PCM_16")
assert hashlib.sha256(wav.read_bytes()).hexdigest() == "7df4da8fc59d89e6f9a60f2b87218d02ff996d81d463a95e9d492d4a401889f8"
wav.with_suffix(".txt").write_text("嗯， 今天有一个新的新闻哈， 就是在十一月二十一日今天呢有一位新英雄登场了。这位英雄大家都知道是女娲", encoding="utf-8")
PY
```

## 4. 选用和定制 backchannel

默认中文池有 13 个经试听保留的片段。可用 `backchannel.excluded_clip_ids` 进一步排除不喜欢的 ID，用 `enabled: false` 完全关闭。英文已选定主音色，附和仍待听选，因此英文示例默认关闭。R01 需要启用相同语言、同一参考 WAV 的附和池。

1. 用与正式台词相同的参考和语言录制或合成几个简短倾听音，例如“嗯”“哦”或 “Mm-hm”。试听各个候选，将选中的片段保存为 **16 kHz、单声道、小端 PCM16 WAV**，默认每条最多 2200 ms。
2. 把 WAV 和清单放在同一目录。下面示例从实际 WAV 生成一个最小英文清单。在 `selected` 中逐条列出已听选的 ID、文本和文件名。清单里的 `pcm_sha256` 对解码后的 PCM 帧计算，`reference_sha256` 对完整参考 WAV 文件计算。
3. 在自己的配置里设 `"backchannel": {"enabled": true, "manifest_path": "feedback/manifest.json"}`。用 `--scenes R01 --preview` 核对候选 ID，然后按第 2 节发起通话。

```python
import hashlib
import json
import wave
from pathlib import Path

pool = Path("feedback")
ref = Path("data/voice/local_user/speakers/en-p294.wav")
selected = [("mm-01", "Mm-hm.", "mm-01.wav")]
clips = []
for clip_id, text, filename in selected:
    with wave.open(str(pool / filename), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        pcm = wav.readframes(wav.getnframes())
    clips.append(dict(id=clip_id, text=text, file=filename, pcm_sha256=hashlib.sha256(pcm).hexdigest()))
manifest = dict(language="English", speaker="en-p294", reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(), clips=clips)
(pool / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
```

默认对同一段助手发言最多附和 1 次，两次附和至少间隔 7000 ms，且当前发言已播放至少 1200 ms。检索最多给 B 四个候选，避开最近三个已用文本。对应字段为 `max_per_segment`、`min_interval_ms`、`min_played_ms`、`retrieval_limit`、`recent_avoid`。只有一个片段又希望反复使用时，可以设 `recent_avoid: 0`。原始中文清单给出了可选的 `context` 检索提示。[中文附和清单](../../../../data/voice/local_user/feedback/manifest.json)

## 5. 核对打断回放

本地用户选择 `INTERRUPT` 后，仍按实时钟上传语音。收到服务端的
`input_audio_buffer.speech_started` 时，播放器先清空所有待播助手音频，
再逐项同步已播位置。即使生成状态是 `completed`，客户端也可能还有待播音频。
已交付的帧保留在回放和本地 ASR 中，欠载补入的静音不推进截断位置。

听测页与 `metrics.json` 的 `playback_stops` 列出停播时刻、已播时长、
丢弃的队列时长和服务端回执。仅当后续 `conversation.item.truncated` 的
`item_id`、`content_index` 和 `audio_end_ms` 全部吻合时才记为 `confirmed`。
未见回执记为 `missing`，同项位置或内容序号不符记为 `mismatch`，旧日志缺少
截断参数时记为 `unknown`。

`summary.json` 和 `metrics.json` 中的 `timing_voiced_overlap_ms` 统计
`stereo-timing.flac` 中两轨归一化 RMS 均达到 0.005 的完整 10 ms 窗口总时长。
缺少测量时为 `null`。附和、环境声和旁人语音也可能计入，请结合回放判断打断效果。

## Implementation notes

This experiment preserves the local staged scenario format and its executor.
The 19 scenes exercise turn taking, interruptions, information disclosure and
listening behavior. They do not implement native tau domain tasks or rewards.

## Ownership and dependency direction

- `scenarios.py`, `agenda.py`, `policy.py`, `scenario.py`, `scene_audio.py` and
  `llm.py` own the frozen scene definitions, stage progression, triggers and
  private-fact disclosure. Stage completion is distinct from semantic success.
- `runtime.py`, `local_asr.py`, `backends.py`, `streaming.py` and `feedback.py`
  coordinate played-audio recognition and the local B/TTS services.
- `participant.py` implements tau's `FullDuplexUser`. The experiment entry point
  explicitly registers it with `tau2.registry`; importing core tau does not
  import or register this experiment.
- `driver.py` owns the real-time send/playback/receive tasks. `target.py` adapts
  provider events and queues unplayed audio. Both are specific to this experiment.
- `recording.py` preserves timing and delivery evidence. Shared provider API
  calls and PCM conversion remain in `tau2.voice.audio_native`.

Core tau does not import this package. Native tau tasks and the existing dynamic
duplex experiment keep their own task interpretation and progression rules.

`contracts.py` specifies the runtime/target callbacks and outgoing packet shape.
Observation, floor and ASR data use strict Pydantic models; frames, transcripts
and floor decisions are immutable snapshots. Playback counters retain shared
item identity. `OutputBuffer` is a runtime resource owner with a converter and
mutable byte buffer, rather than a serializable data model.

## Audio and lifecycle contract

1. `start()` initializes ASR before the live clock. `begin_live()` starts the
   scenario and ASR workers after the target session is acknowledged.
2. `begin_agent` / `agent_frame` / `end_agent` describe audio actually released at
   the playback clock. Server transcripts and unplayed audio are audit data only.
3. `poll_output()` returns one PCM16/16kHz frame (at most 20 ms of source audio).
   It does not imply delivery. A frame must be acknowledged by its exact sequence
   after successful transport submission before another can be polled.
4. `acknowledge_delivery()` advances spoken-text and private-fact accounting.
   It confirms client transport submission, not remote hearing.
5. The driver cancels and joins its clock/receiver tasks. The runner then ends
   played utterances, closes the runtime, disconnects the provider and closes
   the HTTP client. The runtime stops generation, drains already-played audio
   when possible and joins native ASR work before releasing handles. The recorder
   closes after partial tracks and the final summary have been exported.

The local runtime intentionally uses real elapsed time: model slowness can miss
an interruption window. It does not freeze time during B, ASR or TTS inference.

## Running and verifying

Install from this checkout with Python 3.12 and `uv sync --extra local-user --extra dev`.
Run `uv run python -m experiments.tau_voice.duplex_bench local --help` for the
experiment options. Model weights and model services are external. The initial
integration and its historical acceptance evidence are available in [PR #13](https://github.com/hhzzff/tau2-voice-turn-taking/pull/13).

```bash
uv run pytest tests/test_local_user_cli.py tests/test_streaming/test_local_user_*.py
make check-all
```
