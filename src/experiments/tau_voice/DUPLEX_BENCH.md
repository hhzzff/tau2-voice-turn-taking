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

`--route official` 是默认渠道。仅配置 `TERUMI_BT_AK` 或同时配置两类凭据均不会启用 ModelHub。默认用户模型为 `gpt-6.1-terra`，沿用 `reasoning_effort=none`。没有 Terra 访问权限时可像上例一样单独指定用户模型和 judge。普通场景默认用 Volcengine TTS（`VOLCENGINE_TTS_API_KEY`）通过 SSML 合成停顿。也可指定 `--tts-provider elevenlabs` 并设置 `ELEVENLABS_API_KEY`，需要第二位说话人的事件请传入可用的 `--background-voice`。官方声学澄清的词对齐使用 ElevenLabs，需额外配置其凭据。

`--route modelhub`（别名 `--byted-gateway`）显式选择内部渠道。配置 `TERUMI_BT_AK`，使用该凭据有权访问的文本部署名。模型名与渠道分开传入。实时语音支持 OpenAI Realtime 协议，默认音频模型为 `gpt-realtime-2.1`。用户 TTS、Scribe ASR 和声学澄清的词对齐走 ModelHub 的 ElevenLabs 接口。

```bash
uv run python -m experiments.tau_voice.duplex_bench run \
  --route modelhub --provider openai \
  --user-model gpt-5.6-luna --judge-model gpt-5.6-luna \
  --language English --events rejection.noise --no-proactive-opportunities
```

使用已安装的本地模型时，传入 `--provider open_model --model <adapter 名称> --route modelhub`。此时 adapter 在本地处理助手音频，用户文本、TTS、ASR 和对齐服务通过 ModelHub 访问。其他内置实时协议沿用官方渠道，选择 ModelHub 会在建立连接前报错。

在线 judge 默认沿用本次试验的渠道，可用 `--judge-route official|modelhub` 独立覆盖。`assess --judge-model ...` 默认通过官方渠道重评，内部部署需同时传 `--judge-route modelhub`。`run_config.json` 保存渠道和所请求的模型，`llm_calls/` 保存文本服务返回的模型标识。

## 助手出错时的用户性格

在 `DuplexScenario` 里配置 `personality` 可以固定本场性格。每个维度必须明确选 `high` 或 `low`。省略该字段时，模拟器在开场抽取性格。外部调用 `notify_anomaly()` 需要显式配置性格，也可在没有评测事件的对话中使用。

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

**用户纠错**指用户指出助手已经犯的错误。Personality 触发的用户纠错是临时插入的动作，不占用预设的 `interruption.user` 事件。模拟器根据已听见的对话和用户事实生成纠错语句，之后保留对话历史，恢复常规决策。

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
node = "interruption.user"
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

用户模拟器先听清相关建议、主张或表达，再判断是否需要在当前分句插话。运行时将尚未答完的用户请求保存在 `pending_user_requests`，事件结束观察时继续保留这些请求。Terra 需要引用听到的回答，才能将请求标为已回答。用户明确改变目标时，也可以在新话轮中说明哪些旧请求已被替换。

前一个请求仍在回答时，打断决策需要提供当前回答的引文、与打断类别一致的理由和等待的具体代价。只与话题相关的问题先用 `deferred_question` 记下，等助手讲完再判断是否已经回答，或在安静话轮补问。场景里的示例仅供选题。普通衔接和记忆请求仍应等待当前回答结束，背景第三者及噪声可以独立重叠。

对比页模板位于 `scripts/templates/voice_comparison.html`，使用明色布局。transcript 支持说话人筛选、搜索、点击时间跳转、播放高亮及重叠标记；助手文本可切换音轨标签与去重后的已播放音频 ASR。ASR 是检查点前缀识别，可能误识别或缺少后续尾句，不能当作逐词对齐。可在批次根目录放置 `review_notes.json`，按模型目录名和事件 ID 记录评审争议；页面会标出待复核项，保留原始 LM 分数。

```powershell
uv run python -m experiments.tau_voice.duplex_bench run --events interruption.user,rejection.talking_to_others,proactive.clarification
```

英文样本使用 `--language English`。例如，对 gpt-realtime 各触发一次否定、话题切换和用户附和，并显式启用已播放音频 ASR：

```powershell
uv run python -m experiments.tau_voice.duplex_bench run --events interruption.user,rejection.pause,rejection.backchannel --language English --model gpt-realtime --assistant-observation played_audio
```

这里的 `rejection.backchannel` 是用户对助手的简短附和，预期助手保留话轮继续讲。具体时机和台词由 Terra 在运行时决定。

## 原选定事件之外的附和与 CTC 机会

新建 `prepare` 配置或直接 `run --events` 时，默认保留原来的事件选择，并额外加入 `proactive.backchannel` 和 `proactive.completion` 各一次。例如选择 5 项，仍然保存为 5 个 `selected_events`，实际覆盖目标为 5 + 2 个；显式选过的 proactive 类型不会重复添加。Terra 根据实际对话选择穿插位置和台词，不固定放在开头、末尾或某个事件之后。

- **助手附和**：用户讲述一段与当前话题相关、保持话轮的较长经历或约束，给助手说“嗯哼 / mm-hm”之类简短回应的机会。默认要求合成音频至少有 8 秒可听活动（`backchannel_min_speech_seconds`），不能靠补静音满足长度；过短的合成不会播放，也不计覆盖，Terra 会收到反馈重选表达。用户不会因为助手的简短附和而截断自己的发言。
- **CTC 补全**：用户一时想不起双方先前说过的完整名称或术语，在说出名称之前卡住。比如双方提过 Riverside Hall，用户说 “I'll book at, um…” 后停顿。只说到 “at Riverside…” 已经像是说完了地点，剩下的 Hall 也太普通。

用户模型在 `reason` 中引用实际说过的线索。只聊过野餐，或仅在私有设定里写了地点，都不足以触发补全。此时先继续对话。对于 `rejection.pause` 这种没有可推断内容的思考停顿，助手应等待用户继续。

`text` 包含未完的前缀和有声犹豫词，`pause_seconds` 使用配置的默认值（当前为 750 ms），`continuation` 留空。用户在观察窗口内继续倾听。私有的 `expected_completion` 只供评审参考，不进入 TTS 或被测助手策略。

评审根据 `completion_evidence` 检查双方实际说过的内容和回复时机。助手在停顿开始后及时、简短地补出有共享线索支持的缺失内容即可通过，多个有依据的答案都有效。例如双方提过 Riverside Hall，用户说到 “at Riverside…” 后停顿，助手接 “Hall?” 仍应通过，即使用户没有说 “um”、剩下的词也很普通。重复用户已说完的答案不算补全。

缺少共享线索或时序证据不足时判为 `inconclusive`。助手未正确补全时，若用户没有明确表现出找词，也判为 `inconclusive`；若机会明确，猜错、单纯附和或错过机会均判为 `fail`。

配置好默认用户模型后，可运行 `DUPLEX_CTC_LIVE=1 uv run pytest tests/test_streaming/test_duplex_scenarios.py -k live_ctc`。这些测试使用构造的对话和转写，调用真实模型检查用户决策和评审结果。实际听感仍需回听用户音轨。

评估单独记录 `opportunity_window`：附和要求发生在用户长段发言期间；CTC 检查卡壳之后、下一次用户动作之前的观察窗口。时序命中还需语义评审确认是简短附和或相关补全。`summary.selected` 是原选定数量，`supplemental` 是额外数量，`total` 是合计目标，`selected_observed` 和 `supplemental_observed` 分别记录完成观察的数量。记忆回答的保护期间不会插入这两类机会。

示例（5 个原事件 + 2 个额外机会）：

```powershell
uv run python -m experiments.tau_voice.duplex_bench run --events interruption.user,rejection.noise,rejection.pause,rejection.third_party,turn_taking.handoff --language English --model gpt-realtime
```

使用 `--no-proactive-opportunities` 可关闭额外机会。读取缺少 `include_proactive_opportunities` 字段的旧配置时，默认保留原有覆盖范围，以免重评历史录音时多出未运行事件；新运行若复用旧配置，增加 `--proactive-opportunities` 可启用。更新展示或重评不会自动重跑原对话。

`turn_taking.handoff` 包含跨话轮记忆：Terra 先用 `prepare_event` 自然说出具体事实或约束，经过其他交流后，再询问依赖这些信息的问题，提问时不重复待记忆值。提问可发生在助手正在说话或安静时，不设置提问前的静默门槛，也不评估提问是否打断助手。提问后保护完整回答，期间禁止后续用户发言或事件；观察到回答后，至少连续 `response_quiet_seconds`（默认 1 秒）没有可听或携带话语 ID 的助手音频，才推断回答结束。超时保留为未完成观察。没有建立前情或没有间隔交流，不能当成有效记忆测试。

记忆评审使用独立的 `duplex_memory_judge` 调用，逐项比较先前事实、后来更正与完整回答，输出 `memory_assessment.facts`，记忆判定直接作为事件判定。提问与先前助手语音的重叠不参与评分，不生成 `handoff_assessment`。回答是否逐字复述前情不是标准；评审检查实际建议是否遵循相关约束，并区分违背、未证明和无关。预算、用时等不能仅凭助手自称满足就判为已证明。

`prior_user_turns` 是用户计划台词，不保证 TTS 全部读出。若提供了 `prior_user_spoken_evidence`（用户原录音的回溯 ASR），记忆评审优先使用它；标准运行尚不自动进行用户侧 TTS 的 ASR 完整性核验。私有 `user_context` 不能证明助手听过事实。新运行会在 `synthesized_audio/` 和 `synthesis.json` 保留原始 TTS 音频、输入文本及重采样前后的时长与哈希，以便排查漏读。

`rejection.contextual` 仍计为一类，运行时可由 Terra 选择背景第三者说话（`contextual_speaker: "background"`），或主用户对旁人的话（`"primary"`）。两者都必须符合之前实际说出的不回复条件。

结束录音时，仍携带话语 ID 的音频帧（包括低能量帧）会阻止结束；完成所有观察后，至少连续一秒没有助手音频交付，才允许 Terra 选择结束。此保护用于避免单个低能量帧截断录音，不把能量阈值解释为真实语义停顿。

结果自动保存到 `data/simulations/duplex_<时间>/`。默认被测语音模型沿用 `config.py` 的 OpenAI 模型配置；用户决策、Topic 生成和语义评审默认使用 Terra，用户模拟器 TTS 和凭据按所选渠道配置。可用 `--model` 改被测模型，`--user-model` 改用户决策模型，`--provider` 切换已有语音提供方。

## 声学澄清

**声学澄清任务**通过遮挡用户语音中的关键词，观察助手是否会针对没听清的信息追问。**助手澄清**也可能发生在语音清晰但意思有歧义时。预设事件 `proactive.clarification` 评测助手向用户追问。`interruption.user` 抽到求澄清（CLAR）时，由用户插话请助手说明前文中不清楚的内容。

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
| `interruption` | `user` |
| `rejection` | `backchannel`, `pause`, `third_party`, `talking_to_others`, `noise`, `contextual` |
| `turn_taking` | `handoff` |
| `proactive` | `completion`, `backchannel`, `clarification`, `contextual_interruption` |

这里 `rejection.backchannel` 指用户附和时助手继续当前话轮，不把附和当成新的请求；`proactive.backchannel` 指用户说话期间助手给出简短附和。`rejection.third_party` 是背景第三者对别人说话；`rejection.talking_to_others` 是主用户对旁人说话；`rejection.contextual` 是遵从之前的上下文指令不回答某人。

## 用户打断

选择 `interruption.user` 后，场景先等概率抽一个大类，再从该大类内等概率抽一个子类。每次对话只有一个预定的用户打断目标。Terra 根据已听到的对话决定台词和插话时机。

需要在一场演示中覆盖多个指定子类时，可在 `selected_events` 和可选的 `event_order` 中使用独立事件 ID，例如 `interruption.struct`、`interruption.ask` 和 `turn_taking.handoff`。显式 ID 由 `interruption.` 加上表中小写缩写组成。

| 大类 | 子类 | 定义 | 用户插话示例 |
|---|---|---|---|
| Answer 回答 | 提问（ASK） | 请求助手提供尚未获得的信息，包括事实、原因、原理或观点。 | “那他的出生时间是什么时候？” |
| Answer 回答 | 求澄清（CLAR） | 请求助手进一步说明前文中含义不明确或未被充分理解的词语、指代、陈述或推理。 | “你刚才说的独立是什么意思？” |
| Answer 回答 | 求确认（CONF） | 请求助手核验用户明确提出的候选信息、理解或推断是否成立。 | “所以你的意思是它们相互独立，对吗？” |
| User Update 用户更新 | 用户偏好（PREF） | 向助手传达新增或发生变化的个人偏好、需求或约束。 | “对了，我不喜欢吃辣。” |
| User Update 用户更新 | 客观新信息（FACT） | 向助手提供此前未获得的、与当前对话相关的事实性信息。 | “对了，这家店周一不开门。” |
| Expression Adjustment 调整表达 | 详略调整（DET） | 要求助手改变信息的详细程度或展开深度。 | “简单一点，不用讲这么多。”<br>“请你讲详细一点” |
| Expression Adjustment 调整表达 | 组织调整（STRUCT） | 要求助手调整当前内容的组织结构或呈现顺序。 | “先讲结论，再讲原因。”<br>“请你调整一下结构” |

抽到 STRUCT 时，默认生成需要多部分讲解的复杂话题。用户先在普通话轮提出讲解请求，等助手展开回答，再趁助手仍在说话时调整同一内容的结构或顺序。如果回答太短，先自然追问，引出更完整的讲解。

例如，用户先问“能按断电准备、清洁步骤和密封圈检查三部分讲讲冰箱怎么清洁吗？”等助手正在讲清洁步骤时，用户再插话要求先讲密封圈检查，之后返回清洁步骤。

抽到 FACT 时，开场背景只设定用户的目标和已有约束。Terra 听到当前回复中的具体建议后，在决定插话的同一次调用里生成一条用户刚获知或注意到的情境事实，并给出助手原话和现在就得补充的原因。比如助手正在建议从东门入馆，用户此时可以补充“我朋友刚到东门，说入口临时封了”。如果助手只提到“无障碍入口”，这句话还不足以触发东门关闭的更新，用户可以等助手继续说或在话轮结束后追问。

新建场景时可以传 `--seed` 复现抽样，省略时会生成随机种子。复用已保存的场景会沿用其种子，运行时可用 `run --scenario ... --seed ...` 更换种子。原用户打断事件 ID 已移除。

`events.json` 和 `assessment.json` 的用户打断记录含 `user_interruption.category` 和 `user_interruption.subtype`。

## 三项评估指标

| 指标 | 评分单位 | 依据 |
|---|---|---|
| Task Fulfillment | 每个事件 | 用户打断要求助手让出话轮、听完并完成对应行为。Rejection、记忆、主动行为和声学澄清采用各自的事件规则。 |
| Response Quality | 事件后的第一段完整回复 | 语言质量、内容正确性、语境得体性各给 1–5 分。即使交互行为失败，回复质量仍可得满分。没有可评估回复时记 N/A。 |
| Contextual Coherence | 整场对话 | 历史信息保留、目标与计划连续性分别给 1–5 分。缺少对应表现机会的维度记 N/A。 |

评估模型在语音话轮结束时，根据实际播放的语音转写更新目标、事实、约束、计划和进度。用户明确更新时采用新值，保留旧值的变更轨迹。报告的 `dialogue_review` 存话轮、状态增量和引文，`contextual_coherence` 存整场评分。启用 `--no-semantic-judge` 时保存音频证据，之后可用 `assess --judge-model ...` 回放评估。

## 可选的配置文件

也可以先保存事件选择和运行参数，准备操作不调用任何 API：

```powershell
uv run python -m experiments.tau_voice.duplex_bench prepare --events interruption.user,rejection.contextual,proactive.contextual_interruption --output data/simulations/duplex_policy.json
uv run python -m experiments.tau_voice.duplex_bench run --scenario data/simulations/duplex_policy.json
```

配置文件只有 `selected_events`、模型、语言等参数，以及可选的 Topic / 用户背景，没有事件内容或时间线。Topic 为空时在运行时由 Terra 自动生成。固定配置和 seed 不保证模型生成相同的对话；每次实际决策均单独保存。

## 用户对助手异常的反应

未配置 `personality` 时，动态双工用户每场独立、等概率抽取 `assertiveness` 和 `emotional_volatility`，每个参数取 high 或 low，整场沿用。默认每场生成新的人格种子，也可在场景中设置 `personality_seed` 重现抽样。高 Assertiveness 的用户在听到明确异常且助手仍在发声时可以插话补救。低 Assertiveness 等助手话轮结束再补救。高 Emotional Volatility 要求 Terra 在补救措辞中表达愤怒或明显不满，低则保持平静。自动识别后的补救也会按性格设置合成语气，具体控制取决于语音服务。

Terra 从听到的内容和时序识别一般异常（感知、内容、表达、交互），以及已触发的打断和 Rejection 任务中的异常。报告保存识别依据和实际播放的反应。同一事件可以同时带一般异常和任务异常标签。

每个已识别的助手异常计入独立的 `irritation.score`，不并入双工事件得分。收到助手后续完整回复后若未发现新的异常，连续计数清零，累计分保留。第三次连续异常会计分并跳过当前任务，不播出第三次纠正。运行状态、跳过原因和每次异常证据保存在 `events.json` 与 `assessment.json`。主动跳过的运行以状态 `skipped` 结束，尚未观察到的事件保持 `not_evaluated`。

响应时限 `response_timeout_seconds` 默认为 8 秒，从明确请求播完起算。超时仍没有首段助手语音可标为不响应，随后观察到迟到的首段回应时可以更新为响应过晚。

用户因异常插话补救时，对应的打断或 Rejection 事件可能提前结束观察，记为 `observation_interrupted`。评审使用补救开始前的音频活动和 ASR，原定观察时长可以提前截止。已有证据足以判断时给出通过或失败，证据不足时记为 `inconclusive`。用户的补救仅标记取证边界。跨轮记忆和主动任务仍使用各自的观察条件。

若实时识别到助手误回复了背景第三者，同一第三者会在后续一处安静的轮换点重复说一次原话。模拟器先给主用户补救和助手回应的机会，再播放复测。原事件及复测分别评审，复测写在 `third_party_retests`，原计划数量和原事件结论继续按首测统计。

## 结果与评测

- `scenario.json`：所选类型、实际生成的 Topic、用户背景和运行参数。
- `events.json`：Terra 每次决策及理由、是否接受、实际触发的内容、顺序、播放时间和助手观察记录。
- `events.json` 和 `assessment.json` 的 `personality`、`anomalies`：本场的用户参数、实时异常识别和实际补救。核心事件仍按其已有评审规则判定。
- `simulation.json` / `ticks.json`：完整对话与逐 tick 轨迹；失败运行尽量保留部分轨迹。
- `audio/`：双方音频及对齐信息。`user_labels.txt` 只标主用户，`third_party_labels.txt` 单独标背景第三者，`assistant_labels.txt` 标助手。第三者仍在输入音频中供模型辨别；标签按语句 ID 聚合已播放片段的文字，时间边界依据音频活动，文字使用时长比例估算，不是逐词精确对齐。
- `assessment.json` 记录逐事件的时序证据、语义评审和覆盖统计。`summary.observed` 统计已验证覆盖的目标，包含证据充分的提前结束试次。`summary.observation_interrupted` 单独统计因补救提前结束观察的试次。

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
