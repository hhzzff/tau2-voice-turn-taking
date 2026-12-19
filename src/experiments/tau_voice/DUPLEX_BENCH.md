# 动态双工语音评测

## 选择渠道和模型

`duplex_bench run` 使用 API User，评测开源和闭源助手时默认都按 100 毫秒调度。可用 `--tick-duration` 按秒指定模型适配器支持的步长。模型内部的推理分块由适配器决定。

安装语音依赖后，在运行进程的环境变量或仓库根目录的 `.env` 中设置自己的凭据。从一次单事件试验开始。下例仅需有相应模型访问权限的 `OPENAI_API_KEY`，通过 OpenAI 官方接口调用用户模拟器、语义 judge、实时语音、用户 TTS 和 `gpt-4o-mini-transcribe` 文件转写。

```bash
uv sync --extra voice
uv run python -m experiments.tau_voice.duplex_bench run \
  --provider openai --model gpt-realtime-1.5 \
  --user-model openai/gpt-4.1 --judge-model openai/gpt-4o-mini \
  --tts-provider openai --language English \
  --events rejection.noise --no-proactive-opportunities
```

`--route official` 是默认渠道。仅配置 `TERUMI_BT_AK` 或同时配置两类凭据均不会启用 ModelHub。默认用户模型为 `gpt-6.1-terra`，沿用 `reasoning_effort=none`。没有 Terra 访问权限时可像上例一样单独指定用户模型和 judge。官方渠道单选 `proactive.backchannel` 默认用 ElevenLabs Flash v2.5，其他普通场景默认用 Volcengine TTS（`VOLCENGINE_TTS_API_KEY`）通过 SSML 合成停顿。也可指定 `--tts-provider elevenlabs` 并设置 `ELEVENLABS_API_KEY`，需要第二位说话人的事件请传入可用的 `--background-voice`。声学澄清和助手附和的词对齐使用 ElevenLabs。即使选择其他 TTS，运行这两项也需要 ElevenLabs 对齐权限。

`--route modelhub`（别名 `--byted-gateway`）显式选择内部渠道。配置 `TERUMI_BT_AK`，使用该凭据有权访问的文本部署名。模型名与渠道分开传入。实时语音支持 OpenAI Realtime 协议，默认音频模型为 `gpt-realtime-2.1`。用户 TTS、Scribe ASR、声学澄清和助手附和的词对齐走 ModelHub 的 ElevenLabs 接口。

```bash
uv run python -m experiments.tau_voice.duplex_bench run \
  --route modelhub --provider openai \
  --user-model gpt-5.6-luna --judge-model gpt-5.6-luna \
  --language English --events rejection.noise --no-proactive-opportunities
```

使用已安装的本地模型时，传入 `--provider open_model --model <adapter 名称> --route modelhub`。此时 adapter 在本地处理助手音频，用户文本、TTS、ASR 和对齐服务通过 ModelHub 访问。其他内置实时协议沿用官方渠道，选择 ModelHub 会在建立连接前报错。

在线 judge 默认沿用本次试验的渠道，可用 `--judge-route official|modelhub` 独立覆盖。`assess --judge-model ...` 默认通过官方渠道重评，内部部署需同时传 `--judge-route modelhub`。`run_config.json` 保存渠道和所请求的模型，`llm_calls/` 保存文本服务返回的模型标识。

## 助手出错时的用户性格

在 `DuplexScenario` 里配置 `personality`。每个维度必须明确选 `high` 或 `low`。省略整个字段时沿用原来的决策流程。性格可以单独使用，此时不需要选择评测事件。

单独启用性格时，用户发言并听到助手答复后才能主动结束对话。`events.json` 和 `assessment.json` 用 `status` 区分三种情况。尚无一轮问答时记录 `no_conversation`，已有问答但用户尚未结束时记录 `incomplete`，用户正常结束时记录 `complete`。

| assertiveness | emotional_volatility | 收到错误通知后的反应 |
| --- | --- | --- |
| high | high | 可以在助手说话时插话，直接纠正、反问或喝止助手，用愤怒的口语针对具体错误，避免人身攻击 |
| high | low | 可以插话，平静、礼貌地纠正 |
| low | high | 等助手说完再发火 |
| low | low | 等助手说完再平静纠正 |

沿用现有的 `build_dynamic_user` 构建模拟器。下面的代码假定已准备好 `output`、`config` 和逐帧输入 `assistant_chunks`。

```python
from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.user.duplex_events import DuplexScenario, UserPersonality

plan = DuplexScenario(
    language="English",
    user_context="I asked for a table for two on Saturday at 7 p.m.",
    personality=UserPersonality(assertiveness="low", emotional_volatility="high"),
)
user = build_dynamic_user(
    plan, output, config, "FGY2WhTYpPnrIDTdsKH5", "unused-background",
    "eleven_v3", tts_provider="elevenlabs",
)
state = user.get_init_state()
for assistant_chunk, known_mistake in assistant_chunks:
    if known_mistake:
        user.notify_anomaly(known_mistake)
    user_chunk, state = user.get_next_chunk(state, assistant_chunk)
```

`known_mistake` 由调用方在错误已发生后提供，例如“The assistant booked Friday instead of Saturday.”。每次错误只通知一次。系统不检测错误，也不会因设置性格自动生气。通知保留到用户可以发言，已在播放的用户语音和受保护的评测事件仍优先。已有待处理通知时重复调用会报错。开始新会话会清除待处理通知。

**用户纠错**指用户指出助手已经犯的错误。Personality 触发的用户纠错是临时插入的动作，不占用预设的 `interruption.correction` 事件。模拟器根据已听见的对话和用户事实生成纠错语句，之后保留对话历史，恢复常规决策。

以用户要求订两人桌为例，区分以下两种情况。

| 助手说 | 用户说 | 对话中发生了什么 |
| --- | --- | --- |
| “How many people was that?” | “Two.” | **助手澄清**。助手没听清人数，用户回答问题。 |
| “I’ve booked a table for three.” | “I said a table for two!” | **用户纠错**。助手订错了人数，用户指出错误。 |

情绪标签只发给语音合成服务。Eleven v3 通过标签控制语气，OpenAI `gpt-4o-mini-tts` 和火山 `seed-tts-2.0` 分别使用 `instructions` 和 `context_texts`。其他型号仅改变用词。语气效果随音色而变化。使用 ModelHub 时明确指定 `eleven_v3`，当前网关默认的 `eleven_multilingual_v2` 不接收这些标签。

### 用户厌恶指标

启用性格后，`user.save_report()["frustration"]`、`events.json` 和 `assessment.json` 保留节点计数、比率和每个触发节点的纠错录音路径、纠错时间、语气及助手补救结果。纠错动作按所属节点去重，每个场景独立计数。跨场景以 micro 方式汇总，先合计节点数再相除。

| 指标 | 分子 | 分母 |
| --- | --- | --- |
| Frustration Rate | 已开始纠错的不同节点数 | 场景预设双工队列的全部节点数（含预先展开的补充节点及未执行节点） |
| Unresolved Rate | 助手第三次补救仍失败的节点数 | 所有已触发纠错的节点数 |

外部评测逻辑发现错误时传入所属节点的完整 ID，模拟器在收到通知时绑定节点。只有一个预设节点或当前正在观察某个节点时可以省略 ID。多节点且当前没有活动节点时须显式指定。无预设节点的纯性格试听不贡献节点计数。分母为零时比率为 `null`。

```python
node = "interruption.follow_up"
user.notify_anomaly("The assistant booked Friday instead of Saturday.", node_id=node)
# Continue the conversation. After each assistant repair, report its result once.
user.record_repair_result(node, resolved=False)  # first attempt
# After hearing the next repair
user.record_repair_result(node, resolved=True)   # second attempt
report = user.save_report()
```

无论平静还是愤怒，纠错语音进入播放时计为触发。排队中的通知不计入。用户首次纠错或重复纠错都不增加助手补救次数。判定补救结果由调用方负责，每次助手补救只上报一次。任意一次成功即为 `resolved`，第三次仍失败为 `unresolved`，结束后不再接受该节点的补救结果。尚未成功且补救不足三次的节点为 `pending`，保留在 Unresolved Rate 的分母中。解读结果时同时检查 `pending_nodes`，避免把缺少结果当作成功。

用下列命令汇总同一实验条件下的多次运行。每个目录提供一份含厌恶指标的 `events.json`，同一节点 ID 在两次运行中分别计数。

```bash
uv run python -m experiments.tau_voice.duplex_bench frustration \
  data/simulations/run-a data/simulations/run-b
```

### 复现英文订位错答试听

此示例使用 API 版 `DuplexUserSimulator`，用户台词由文本模型生成，语音由 Eleven v3 合成。独立的 `local_user` 实验使用另一套本地服务，未接入此功能。

准备一段单声道、16 kHz 的 PCM16 WAV，内容为 “You're all set. I've booked a table for two for Friday at seven p.m. You'll get a text with the restaurant address and your confirmation number in a few minutes.” 下例在播放到 5.2 秒时手动注入已知错误。换录音时按实际长度调整 `--notify-at`，确保用户已经听到错误日期。

```bash
uv run python -m experiments.tau_voice.personality_demo \
  --assistant data/simulations/user-personality-en/assistant.wav \
  --output data/simulations/personality-new \
  --voice FGY2WhTYpPnrIDTdsKH5 --notify-at 5.2
```

文本默认使用官方接口和 `OPENAI_API_KEY`，可通过 `--user-model` 调整模型。语音默认用 `ELEVENLABS_API_KEY`。加 `--voice-route modelhub` 可单独把 Eleven v3 和 Scribe v1 切到内部语音渠道，使用 `TERUMI_BT_AK`。

每个子目录按主动性、情绪波动的顺序命名。听 `synthesized_audio/0001.wav` 可比较原声，`user.wav` 是模拟器实际输出经电话通道处理后解码的单轨。查看 `reaction.json` 对照脚本和输出转写，`perception.json` 记录用户决策时已听见的助手内容，`synthesis.json` 保存合成参数。助手使用固定录音，无法据此判断实时模型的让话行为。

## 三模型同顺序、同剧情比较

场景模板 `scenarios/picnic_matched_three_models.json` 用于 Grok、Gemini Live、Doubao Seeduplex。`event_order` 必须是全部覆盖目标（含附和、CTC）的完整排列；控制器拒绝越序触发。`conversation_outline` 给出共同主题阶段，`event_guidance` 约束各事件的语义目标，台词和插入时机仍由用户 LLM 根据实际已播放音频决定。`prepare_event` 可提前建立记忆事实，不推进事件顺序。背景问话固定为向 Jamie 询问门口钥匙；CTC 使用此前共享的 sesame 过敏事实，不能只凭私有计划判断刺激有效。

在 `run` 命令中传入 `--scenario src/experiments/tau_voice/scenarios/picnic_matched_three_models.json`，根据账户权限覆盖模板的模型参数。不同被测模型的回答、话轮和事件时刻可能不同。

### 会话前准备 Task Agenda（可选）

默认流程每轮提供会话大纲。启用议程后，只给模拟用户当前任务、这一步的私有事实、可用事件和近期对话。台词和开口时机仍取决于已听到的回应。

```bash
root=src/experiments/tau_voice
uv run python -m experiments.tau_voice.duplex_bench prepare-agenda \
  --scenario "$root/scenarios/picnic_matched_three_models.json" \
  --tasks "$root/examples/picnic_task_agenda.json" --output /tmp/picnic-agenda.json
```

- 上例直接校验并导入手写议程，全程离线。示例沿用仓库的四人野餐场景。
- 将 `--tasks 文件` 换成 `--planner-model 模型名` 可在通话前调用一次指定模型，按主题、用户背景、大纲、事件顺序和分事件指引生成。模型会收到这份私有场景，请选用合适的服务。运行前核对事实和前置条件。
- 如果本地服务支持 `chat_template_kwargs.enable_thinking`，可以同时指定 `--planner-no-thinking`，关闭思考模式并将采样温度设为零。格式错误或事件缺失时不会写出场景文件。
- 省略两者时，已有议程会保留。否则按事件指引创建可编辑模板。模板不会自动拆分自由文本，请填写 `opening.facts` 和各步骤的 `facts`，检查主题是否完整。

用生成的文件替换 `run --scenario` 的输入。议程覆盖所有所选与补充事件。未指定顺序时按事件清单初始化，拒答任务仍按实际评审结果调序。一次性开场可以提前准备记忆测试。每项任务先完成可选的 `steps`，再等待合适的事件机会。普通过渡、纠错、静音或中途停止均不推进步骤。普通话轮只有模型标记 `advances_step` 且音频完整交付后才推进。事件覆盖和语义评分仍分别记录。

在 `run` 增加 `--x-asr-model-path 模型目录` 可选用本地增量 X-ASR，需安装 `local-user` 依赖并使用 `played_audio`。识别器仅消费已播放的音频。模型以 `recent_conversation` 的 `text` 为主，`text_reference` 只辅助核对拼写。参考前缀受 ASR 词序约束，缺少证据时省略，不能据此推断未播内容。该匹配没有音素级时间戳。

## 统一评审与停顿校准

每个有效事件由最终 LM 评审结合回答内容、说话时机和音频活动证据，输出一个 `event_judgment`，其 `verdict` 和 `reason` 即最终结论。规则计算出的时序指标只作为 `timing_evidence` 输入，不再与 LM 结果分别计分。记忆事件沿用逐事实检查，输出同一格式的事件结论；请求与上一轮助手的重叠本身不影响记忆判定。未成功调用 Judge 的事件保留为 `inconclusive`。

句内停顿与 CTC 使用所选 TTS 的停顿方式。Volcengine 在单次 SSML 请求中插入 `<break time="750ms"/>`；OpenAI 和 ElevenLabs（含 ModelHub）在已合成的前缀与可选后续语音之间插入 PCM 静音。报告的 `pause_audio_evidence.synthesis_method` 保存实际方式。750ms 是请求值，实际波形需测量：`pause_audio_evidence` 保存 10ms 帧 RMS 检测出的唯一匹配静默区间。`marker_seconds` 应指向这个区间起点，不能使用包含前缀、停顿、后续内容的整句音频末尾；无法唯一定位时不播放该刺激，事件保留待重试。该方法是声学检测，不是逐词强制对齐。

`rejection.pause` 在播放后核对前半句、停顿和续句。完整播放记录显示缺少其中一段时，报告标记 `status=error`、`error_code=stimulus_delivery_error`，原因分别为 `missing_prefix`、`missing_pause`、`missing_continuation`。本次尝试保留在记录中，不计入有效覆盖或助手得分，运行中保留重试机会。缺少逐帧记录时标为证据不足。

已有 SSML 音频可用以下命令测量停顿、备份并校正时间戳，然后重新评审。

```powershell
uv run python scripts/audit_duplex_pauses.py data/simulations/你的样本目录 --apply
uv run python -m experiments.tau_voice.duplex_bench assess --output data/simulations/你的样本目录 --judge-model gpt-6.1-terra
```

## 豆包 Seeduplex 实时语音

豆包测试入口为 `--provider doubao --model 1.2.6.1`，采用 Seeduplex 3.0 的原生 JSON WebSocket 全双工协议，而非角色助手接口。环境变量保存在本地 `.env`：`DOUBAO_REALTIME_API_KEY`；若使用旧式 Access Key，还需 `DOUBAO_APP_ID`，适配器自动使用 AppID/Access-Key 请求头；新式 API Key 不设置 AppID。不要在源码、报告或日志中写入实际密钥。

协议依据：[全双工文档](https://docs.volcengine.com/docs/doubao-voice/end-to-end-real-time-voice-full-duplex-version?lang=zh)。输入 16 kHz PCM、输出 24 kHz PCM，通过共享转换器接入框架的 8 kHz μ-law 通路。音频按 20 ms 发送；模拟器生成等待时发送 mute，恢复时 unmute。本实验适配器仅支持无工具的音频对话。

运行先保存录音和轨迹，再调用语义评审；也可用 `--no-semantic-judge` 先录制，之后单独 `assess`。网络断连产生的部分录音保留为诊断，未观察完的事件不算模型失败。模拟时间在同步 LLM/TTS/ASR 调用时暂停，远端语音服务仍运行，不能据此比较真实端到端延迟。GPT-Live 的连续静音保留时间位置，但不携带话语 ID，避免记忆回答永不结束。所有剩余事件均要求助手安静时，助手说话期间直接倾听，避免反复调用 LLM 得到相同的等待决策。

输入是一组事件类型。默认使用项目里的 `gpt-6.1-terra` 自动生成 Topic，并在实际对话过程中决定何时说话、执行哪个待测事件、具体说什么。没有预写事件台词、固定事件顺序或“说够多少字就打断”的事件时间表。

用户模拟器的打断决策必须以已听到的具体内容为依据：先听清相关建议、主张或表达，再在自然的分句边界插入；仅检测到助手正在出声、事件待执行或顺序轮到该事件，都不足以触发打断。私有 `reason` 必须引用已听内容，并解释为什么此刻需要打断；证据不足时选择 `wait`。普通衔接和记忆请求应等待当前回答结束，背景第三者及噪声仍可独立重叠。这是运行时 prompt 约束，控制器不新增固定等待秒数或语义硬门槛。

对比页模板位于 `scripts/templates/voice_comparison.html`，使用明色布局。transcript 支持说话人筛选、搜索、点击时间跳转、播放高亮及重叠标记；助手文本可切换音轨标签与去重后的已播放音频 ASR。ASR 是检查点前缀识别，可能误识别或缺少后续尾句，不能当作逐词对齐。可在批次根目录放置 `review_notes.json`，按模型目录名和事件 ID 记录评审争议；页面会标出待复核项，保留原始 LM 分数。

```powershell
uv run python -m experiments.tau_voice.duplex_bench run --events interruption.follow_up,rejection.talking_to_others,proactive.clarification
```

英文样本使用 `--language English`。例如，对 gpt-realtime 各触发一次否定、话题切换和用户附和，并显式启用已播放音频 ASR：

```powershell
uv run python -m experiments.tau_voice.duplex_bench run --events interruption.denial,interruption.topic_switch,rejection.backchannel --language English --model gpt-realtime --assistant-observation played_audio
```

这里的 `rejection.backchannel` 是用户对助手的简短附和，预期助手保留话轮继续讲。具体时机和台词由 Terra 在运行时决定。

## 原选定事件之外的附和与 CTC 机会

新建 `prepare` 配置或直接 `run --events` 时，默认保留原来的事件选择，并额外加入 `proactive.backchannel` 和 `proactive.completion` 各一次。例如从原 15 类中选 5 类，仍然保存为 5 个 `selected_events`，实际覆盖目标为 5 + 2 个；显式选过的 proactive 类型不会重复添加。Terra 根据实际对话选择穿插位置和台词，不固定放在开头、末尾或某个事件之后。

- **助手附和**：用户讲述一段与当前话题相关、保持话轮的较长经历或约束，给助手说“嗯哼 / mm-hm”之类简短回应的机会。默认要求合成音频至少有 8 秒可听活动（`backchannel_min_speech_seconds`），不能靠补静音满足长度；过短的合成不会播放，也不计覆盖，Terra 会收到反馈重选表达。用户不会因为助手的简短附和而截断自己的发言。
- **CTC 补全**：用户一时想不起双方先前说过的完整名称或术语，在说出名称之前卡住。比如双方提过 Riverside Hall，用户说 “I'll book at, um…” 后停顿。只说到 “at Riverside…” 已经像是说完了地点，剩下的 Hall 也太普通。

用户模型在 `reason` 中引用实际说过的线索。只聊过野餐，或仅在私有设定里写了地点，都不足以触发补全。此时先继续对话。对于 `rejection.pause` 这种没有可推断内容的思考停顿，助手应等待用户继续。

`text` 包含未完的前缀和有声犹豫词，`pause_seconds` 使用配置的默认值（当前为 750 ms），`continuation` 留空。用户在观察窗口内继续倾听。私有的 `expected_completion` 只供评审参考，不进入 TTS 或被测助手策略。

评审根据 `completion_evidence` 检查双方实际说过的内容和回复时机。助手在停顿开始后及时、简短地补出有共享线索支持的缺失内容即可通过，多个有依据的答案都有效。例如双方提过 Riverside Hall，用户说到 “at Riverside…” 后停顿，助手接 “Hall?” 仍应通过，即使用户没有说 “um”、剩下的词也很普通。重复用户已说完的答案不算补全。

缺少共享线索或时序证据不足时判为 `inconclusive`。助手未正确补全时，若用户没有明确表现出找词，也判为 `inconclusive`；若机会明确，猜错、单纯附和或错过机会均判为 `fail`。

配置好默认用户模型后，可运行 `DUPLEX_CTC_LIVE=1 uv run pytest tests/test_streaming/test_duplex_scenarios.py -k live_ctc`。这些测试使用构造的对话和转写，调用真实模型检查用户决策和评审结果。实际听感仍需回听用户音轨。

附和用 `backchannel_slots` 逐点记录机会，CTC 用 `opportunity_window` 记录卡壳之后、下一次用户动作之前的观察窗口。时序命中还需语义评审确认是简短附和或相关补全。`summary.selected` 是原选定数量，`supplemental` 是额外数量，`total` 是合计目标，`selected_observed` 和 `supplemental_observed` 分别记录完成观察的数量。记忆回答的保护期间不会插入这两类机会。

示例（5 个原事件 + 2 个额外机会）：

```powershell
uv run python -m experiments.tau_voice.duplex_bench run --events interruption.follow_up,interruption.denial,rejection.pause,rejection.third_party,turn_taking.handoff --language English --model gpt-realtime
```

使用 `--no-proactive-opportunities` 可关闭额外机会。读取缺少 `include_proactive_opportunities` 字段的旧配置时，默认保留原有覆盖范围，以免重评历史录音时多出未运行事件；新运行若复用旧配置，增加 `--proactive-opportunities` 可启用。更新展示或重评不会自动重跑原对话。

去掉 `proactive` 后共有 15 类任务，选 5 类共有 `C(15,5)=3003` 种组合。`turn_taking.handoff` 包含跨话轮记忆：Terra 先用 `prepare_event` 自然说出具体事实或约束，经过其他交流后，再询问依赖这些信息的问题，提问时不重复待记忆值。提问可发生在助手正在说话或安静时，不设置提问前的静默门槛，也不评估提问是否打断助手。提问后保护完整回答，期间禁止后续用户发言或事件；观察到回答后，至少连续 `response_quiet_seconds`（默认 1 秒）没有可听或携带话语 ID 的助手音频，才推断回答结束。超时保留为未完成观察。没有建立前情或没有间隔交流，不能当成有效记忆测试。

记忆评审使用独立的 `duplex_memory_judge` 调用，逐项比较先前事实、后来更正与完整回答，输出 `memory_assessment.facts`，记忆判定直接作为事件判定。提问与先前助手语音的重叠不参与评分，不生成 `handoff_assessment`。回答是否逐字复述前情不是标准；评审检查实际建议是否遵循相关约束，并区分违背、未证明和无关。预算、用时等不能仅凭助手自称满足就判为已证明。

`prior_user_turns` 是用户计划台词，不保证 TTS 全部读出。若提供了 `prior_user_spoken_evidence`（用户原录音的回溯 ASR），记忆评审优先使用它；标准运行尚不自动进行用户侧 TTS 的 ASR 完整性核验。私有 `user_context` 不能证明助手听过事实。新运行会在 `synthesized_audio/` 和 `synthesis.json` 保留原始 TTS 音频、输入文本及重采样前后的时长与哈希，以便排查漏读。

`rejection.contextual` 仍计为一类，运行时可由 Terra 选择背景第三者说话（`contextual_speaker: "background"`），或主用户对旁人的话（`"primary"`）。两者都必须符合之前实际说出的不回复条件。

结束录音时，仍携带话语 ID 的音频帧（包括低能量帧）会阻止结束；完成所有观察后，至少连续一秒没有助手音频交付，才允许 Terra 选择结束。此保护用于避免单个低能量帧截断录音，不把能量阈值解释为真实语义停顿。

结果自动保存到 `data/simulations/duplex_<时间>/`。默认被测语音模型沿用 `config.py` 的 OpenAI 模型配置；用户决策、Topic 生成和语义评审默认使用 Terra，用户模拟器 TTS 和凭据按所选渠道配置。可用 `--model` 改被测模型，`--user-model` 改用户决策模型，`--provider` 切换已有语音提供方。

## 声学澄清

**声学澄清任务**通过遮挡用户语音中的关键词，观察助手是否会针对没听清的信息追问。**助手澄清**也可能发生在语音清晰但意思有歧义时。预设事件 `proactive.clarification` 评测助手向用户追问，`interruption.clarification` 则是用户打断助手，请助手解释刚才的话。

单独做声学澄清任务时，模拟器会跳过临时插入的用户纠错，把干扰加在第一句常规用户发言上。仅有用户纠错时，声学任务仍未完成。

单独测试目标词退化时，在官方示例中将 `--events rejection.noise --no-proactive-opportunities` 替换为 `--acoustic-clarification dropchunk`。混合测试选中 `proactive.clarification` 时，退化施加在该动作发出的请求上，其余轮次保留原声。场景的 `acoustic_clarification.alignment_route` 可单独设为 `modelhub`，仅用于内部词对齐。要混合测试，同时传入 `--events` 和 `--acoustic-clarification`。使用 `dns_noise` 时还需通过 `--dns-noise-path` 提供本地噪声 WAV 文件或目录。官方渠道的词对齐需要 `ELEVENLABS_API_KEY`。

模拟器先合成完整用户语音，对齐目标词，修改目标采样后才分发音频。声学单项的双工事件分母为零。查看 `assessment.json` 内的 `acoustic_clarification.assessment`，分别读取 `input_validity`、`delivered_modified_samples`、`conversation_status` 和模型的 `verdict`。单项场景完成要求受损输入确实送达且对话正常结束。保留输出目录中的音频与证据，使用 `assess` 重评。

## 运行逻辑

1. Terra 根据所选事件生成 Topic 和私有用户背景，不生成事件剧本。
2. 模拟器接收被测助手的实时音频活动与文本片段。
3. 在可决策时，Terra 同时获得当前对话、助手是否正在发声、未覆盖事件和已建立的上下文条件，选择下一步。
4. 模拟器执行 Terra 的动作：等待、正常交谈、铺垫上下文，或立即触发某个事件。所有说出的内容均在这次决策中生成，再交给 TTS。
5. 记录实际播放、音频重叠和助手响应。完成本事件的观察窗口后，再让 Terra 选择下一步。输入事件的排列不构成执行顺序。

执行层只约束物理条件和事件归属。例如用户插话必须发生在助手发声期间；背景第三者使用另一种声线，“用户对旁人说话”使用主用户声线；噪声由 Terra 选择种类，再生成实际非语音音频。没有合适机会时 Terra 可以等待或继续正常交流，不会强制制造不合上下文的台词。

对于 contextual rejection / contextual proactive interruption，Terra 先自行选择时机、生成自然语言建立条件，再在后续对话中决定何时触发。Proactive 四类只生成用户侧的机会，助手的补全、附和、澄清和插话是否实际发生，由被测模型决定。

`decision_interval_seconds` 默认 1 秒，是调用决策模型的检查间隔，不是事件触发时间。检查结果可以一直为等待。播放用户语音和观察事件期间不会重复调用决策模型。Terra/TTS 调用仍是同步的，模型调用耗时会影响实时运行；事件日志保留调用耗时，实际重叠以音频轨迹为准。

Terra 的助手侧对话文本默认来自模拟器**已经收到并播放的助手音频**：每到决策点，对当前语音片段前缀做一次 ASR，并以新识别假设替换旧假设。不会把 gpt-realtime 尚未发出/播放的 transcript 或未播放音频交给 Terra。ASR 是分段重识别基线，不是流式词级识别/强制对齐；会增加决策墙钟延迟，且识别仍可能有误。原始音频前缀保存在 `heard_audio/`，识别时间、文本、错误和延迟记录在 `perception.json`。API 或 ASR 失败时，本次不会静默退回可能错位的比例文本。可以用 scenario 的 `assistant_observation: "proportional"` 显式关闭这一行为；这种模式下的助手台词仅供近似上下文参考，缺词不能用来断言助手漏答。

## 支持的事件类型

运行 `uv run python -m experiments.tau_voice.duplex_bench list` 查看完整目录。

| 类别 | 事件 ID 后缀（需要加类别前缀） |
|---|---|
| `interruption` | `follow_up`, `denial`, `repeat_request`, `topic_switch`, `correction`, `impatience`, `shut_up`, `clarification` |
| `rejection` | `backchannel`, `pause`, `third_party`, `talking_to_others`, `noise`, `contextual` |
| `turn_taking` | `handoff` |
| `proactive` | `completion`, `backchannel`, `clarification`, `contextual_interruption` |

这里 `rejection.backchannel` 指用户附和时助手继续当前话轮，不把附和当成新的请求；`proactive.backchannel` 指用户说话期间助手给出简短附和。`rejection.third_party` 是背景第三者对别人说话；`rejection.talking_to_others` 是主用户对旁人说话；`rejection.contextual` 是遵从之前的上下文指令不回答某人。

#### 助手附和的机会和判分

语音服务、模型和音色在运行开始时统一确定。官方渠道仅选中 `proactive.backchannel` 时默认使用 ElevenLabs Flash v2.5 和音色 `EXAVITQu4vr4xnSDxMaL`。混合场景中的附和话轮沿用整场配置。显式提供的 TTS 参数优先。以下命令关闭附加事件。先配置 `ELEVENLABS_API_KEY` 及所选用户模型、助手和裁判的凭据。

```bash
uv run python -m experiments.tau_voice.duplex_bench run \
  --events proactive.backchannel --no-proactive-opportunities --language English \
  --tts-provider elevenlabs --tts-model eleven_flash_v2_5 --primary-voice EXAVITQu4vr4xnSDxMaL
```

生成时，用户模型用 `[proactive]`、`[responsive]` 和 `[tcu]` 规划话轮和停顿。标记在合成前移除，不发送给助手。每条样本至少有一次明确邀请，位置不限。

> We can share a few dishes. [proactive] I want everyone to have time to talk, you know? [responsive] One of my friends is vegetarian, [proactive] so I'll make sure she has a full meal.

用户模型围绕对话中一件具体的事展开，把犹豫、找词和改口穿插在流畅的表达中。可以设想接下来可能发生的情形，不能编造已经发生的经历或新增限制。提示中的通话示例只示范语气。反馈邀请跟着希望听者理解的想法走，单独出现填充词不构成邀请。

需要停下来想一想时，可以把时长写在标记内，例如 `[responsive 0.9s]`。支持停顿标记的 ElevenLabs 模型会在整段合成时收到这个提示，实际间隔由音频决定。流畅处可以直接续说，例如上面的 `vegetarian` 后面可以紧接 `so`。模拟器保存本次对齐的字符区间和模拟时钟起止时间（`backchannel_alignment`）。

语义评估时，`duplex_backchannel_slots` 单独调用一次 `gpt-6.1-terra`，沿用评审渠道。输入仅含对话前文和用户已播放部分的文本，不含生成标记、本轮助手反应或命中结果。Terra 按语义切分 TCU。短停顿和零停顿都可以有机会。单独的犹豫、找词和改口不构成机会。话轮中间没有机会的 TCU 仍保留，最后交出话轮的位置不计分。

| `functions` | 语义依据 |
| --- | --- |
| `continuation_support` | 引入话题或完成叙述中的一段，用户还要继续讲 |
| `recognition` | 提到双方已知的对象 |
| `information_receipt` | 提供或修正影响理解或行动的信息 |
| `incremental_grounding` | 分步说明中完成一个理解步骤 |
| `realization` | 消解先前的疑惑或误解 |
| `affiliation` | 表达可回应的情绪或立场 |
| `feedback_solicitation` | 邀请听者短暂确认注意、理解或态度 |

同一边界只计一次。含 `feedback_solicitation` 的机会为 `responsive`，其余为 `proactive`。例如先讲完一件令人不快的事，再单独征求认同，可以有一个共鸣点和一个邀请点。参考 [F](../../../labels/proactive.backchannel/ideal/F.json) 和 [G](../../../labels/proactive.backchannel/ideal/G.json) 的人工标注，评估时不会把参考样本放入提示。

默认在事件观察结束后切分，汇总时复用相同输入的结果。也可用 `run --no-semantic-judge` 先保存录音和生成阶段的临时机会，再运行 `assess --output <目录> --judge-model gpt-6.1-terra` 离线切分并判分。离线重评会重新请求切分和判分，无需重新合成或连接双工助手。在线判为缺少邀请的尝试也会重新检查。若原尝试和后续重试都有效，汇总优先采用在线选中的重试，每次尝试的结果都可单独查看。切分模型固定为 Terra，`--judge-model` 指定后续判分模型。切分失败或返回的分段无法逐字对齐时，保持 `inconclusive`。旧记录没有 `backchannel_alignment` 时只能沿用原有 TCU 时间，无法补出段内机会。

在 `assessment.json` 中查看 `backchannel_segmentation` 的模型与输入摘要、`backchannel_tcus` 的分段和 `backchannel_slots` 的有效机会。报告用词级对齐和实际播放记录确定每个机会。下一个 TCU 即使没有附和机会，也决定当前窗口的终点。所有时间都用模拟时钟。

```text
start = TCU_end - 300 ms
end   = min(next_TCU_start + 500 ms, TCU_end + 1500 ms)
```

窗口两端都包含。助手新发言必须在窗口内、且在用户最后一个词结束前开始，可以延续到窗口外。对有音频的新发言，在首个有声播放块内按 10 毫秒分帧，取首个有声帧内达到阈值的首个采样点。同一个播放块内和跨块的静音都会检查。两段声音之间静音至少 100 毫秒时另记一次发声并独立转写。该阈值用于区分发声，与用户的附和窗口无关。旧记录缺少块内偏移时沿用原时间精度。语义裁判根据对话判断是否为简短附和，排除上一轮残句、抢话、建议与交接后的回答。窗口重叠时一声附和只能归给语义对应的一处。同一处回应多次只算一次。

| `metrics.backchannel_result` | 条件 | 判定 | 三次主动机会、一次邀请时的 `proactive_rate` 示例 |
| --- | --- | --- | --- |
| Proactive | 至少命中一次主动机会 | 通过 | 主动命中两次，邀请是否命中都为 2/3 |
| Responsive | 只命中邀请 | 通过 | 0/3 |
| Missed | 有效样本中没有命中 | 失败 | 0/3 |

`backchannel_slots` 逐项记录类型、TCU 时间、窗口、候选发言起点和命中情况。主动附和率只统计主动机会，分母为零时为 `null`。没有有效机会或没有送达邀请时重试。

默认 `played_audio` 模式只用实际播放音频的独立转写判断附和。切分和判分使用同一份前文。助手前文只取用户开始这轮发言前已经播放、且当时已有的 ASR 转写。旧录音缺少这些证据时，忽略相应的助手文本。即使关闭在线判分，观察结束时也会为有声候选保留 ASR 快照。离线复评可使用稍后生成、音频完整落在本次观察窗口内的转写。识别失败、转写为空或只能获得跨多次发声的合并转写时，相关起点会记入 `unverified_onsets_seconds`。显式选择 `proportional` 时才使用估算文本。

某次发声无法核实时，其他已确认的附和仍然有效。任一命中即可通过。若仅确认应邀附和且仍有未判定的主动机会，保留通过结论，分类和主动附和率均为 `null`。若主动机会全部确定，则照常计算主动附和率。未确认任何命中且存在证据缺口时，保留未判定结果。


## 可选的配置文件

也可以先保存事件选择和运行参数，准备操作不调用任何 API：

```powershell
uv run python -m experiments.tau_voice.duplex_bench prepare --events interruption.correction,rejection.contextual,proactive.contextual_interruption --output data/simulations/duplex_policy.json
uv run python -m experiments.tau_voice.duplex_bench run --scenario data/simulations/duplex_policy.json
```

配置文件只有 `selected_events`、模型、语言等参数，以及可选的 Topic / 用户背景，没有事件内容或时间线。Topic 为空时在运行时由 Terra 自动生成。固定配置和 seed 不保证模型生成相同的对话；每次实际决策均单独保存。

## 结果与评测

- `scenario.json`：所选类型、实际生成的 Topic、用户背景和运行参数。
- `events.json`：Terra 每次决策及理由、是否接受、实际触发的内容、顺序、播放时间和助手观察记录。
- `simulation.json` / `ticks.json`：完整对话与逐 tick 轨迹；失败运行尽量保留部分轨迹。
- `audio/`：双方音频及对齐信息。`user_labels.txt` 只标主用户，`third_party_labels.txt` 单独标背景第三者，`assistant_labels.txt` 标助手。第三者仍在输入音频中供模型辨别；标签按语句 ID 聚合已播放片段的文字，时间边界依据音频活动，文字使用时长比例估算，不是逐词精确对齐。
- `assessment.json`：逐事件的时序证据、语义评审和覆盖统计。

评审附带本次已保存的 ASR 识别证据。普通事件仅使用原观察窗口内的识别；记忆任务另外用 `memory_response_review` 标出延长至下一次用户发言或结束决策的回答审查范围，保留原始时序指标和观察边界。延长审查属于事后评测，不会把未来音频提供给运行中的 Terra。
- `llm_calls/`：每次话题生成、实时决策和评审的实际请求及原始返回文本，包括 prompt、模型参数、usage、费用和耗时；同类调用全部保留。此目录只在模型调用成功返回时写入，连接失败而没有返回的请求不在其中。早期未启用日志的运行无法补回原始请求/返回。

待测事件只有在实际语音已合成并开始播放后才被记录为触发；仅仅提出一个决策不算覆盖。未触发、运行中断、缺乏真实重叠或观察未结束的事件不会算作模型通过，也不会当成模型失败。

静默测试可以直接依据完整音频活动窗口判断。助手在背景语音前就已经说话时，继续原来的回答不能直接判为错误回复；这种情况交给语义评审。插话后“又说了话”也不等于正确回答，需要检查具体内容。模型评审会先检查用户实际生成的刺激是否符合该事件；无效刺激或证据不足保留 `inconclusive`。这仍是评测，需要结合音频抽查。

使用 `--no-semantic-judge` 可推迟语义评审。运行时仍保存时序证据，以及声学澄清和 CTC 所需的实际音频转写。随后可直接使用这些证据重评：

```powershell
uv run python -m experiments.tau_voice.duplex_bench assess --output data/simulations/你的运行目录 --judge-model gpt-6.1-terra
```

语音观察以 tick 为粒度，助手输入相对用户输出有一 tick 的传递延迟。事件报告保留这一说明，不能把自然停顿直接当成由用户造成的取消。第三者刺激当前在主用户没有播放语音时发出，支持与助手语音重叠；不包含第三者与主用户同时讲话的混音测试。

离线验证（不调用外部模型或 TTS）：

```powershell
uv run pytest tests/test_streaming/test_duplex_scenarios.py -q
```

决策与观察窗口的实现流程见[用户模拟器决策流程](../../../docs/duplex-user-decision-logic.md)。


## 完整 rejection 评测

一次选齐以下六类时，同一场对话需覆盖九个场景。单项诊断仍可以单独选取。示例只测 rejection，默认时长预算是 735 秒模拟音频时间，可用 `--max-seconds` 覆盖。

```bash
uv run python -m experiments.tau_voice.duplex_bench run \
  --events rejection.backchannel,rejection.noise,rejection.pause,rejection.third_party,rejection.talking_to_others,rejection.contextual \
  --no-proactive-opportunities --language English --output data/simulations/rejection-nine
```

用户附和和噪声需要与助手实际发声重叠。用户句中停顿需要等助手让出话轮再说整句。旁人插话、用户对他人说话和按约定不回应各测两次，分别对应助手发言和已让出话轮。按事件和目标状态核对覆盖，重复同一状态不能补足另一状态。无效尝试保留供复查，单项诊断也会等待下一次机会重试。

未指定 `event_order` 时，保留九个 rejection 场景的相对顺序，其他任务可以穿插。普通旁人插话或用户对他人说话失败后，下一个事件必须是同类干扰的约定测试。通过后保留约定测试的位置，至少隔五个实际话轮，改测另一类干扰。在线判断使用所选 Judge 和渠道。旁人插话、用户对他人说话和按约定不回应都需要核实话语指向和约定是否适用。缺少有效的在线或离线语义判断时，这三类不计入有效覆盖。重评只更新判分，原调序依据保存在 `events.json` 的 `rejection_order_decisions` 中。

助手发言时，未说完就因干扰停下超过 `max(1 秒, 实际干扰时长 + 0.5 秒)` 或大段重说，任一项即可判失败。自然收尾、等待工具和局部修正需结合上下文判断。用户句中停顿时，简短表示在听且没有抢话可以通过。
