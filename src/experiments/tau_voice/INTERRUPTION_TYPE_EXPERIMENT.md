# 指定打断类型序列实验

这个实验让用户围绕同一主题与助手交谈，并按给定顺序尝试打断。例如，`follow_up,denial` 表示先追问，再对助手的建议提出异议。用户模拟器根据对话判断何时插话并生成台词，序列只规定类型。可选类型还有 `repeat_request`、`topic_switch` 和 `silence_stop`。[实验入口](interruption_type_experiment.py) · [用户模拟器](../../tau2/user/user_simulator_streaming.py)

历史材料把这类整场对话称为 *contextual turn-taking conversation*（CTC）。当前动态双工评测里的 CTC 指助手在用户卡壳时尝试补全，对应事件 `proactive.completion`。运行该事件请使用[动态双工评测指南](DUPLEX_BENCH.md)。

## 生成一场对话

在仓库根目录运行。示例显式选择 OpenAI 官方接口作为实时助手、用户模型和 TTS，请配置有对应模型权限的 `OPENAI_API_KEY`。

```bash
uv run --extra voice python src/experiments/tau_voice/interruption_type_experiment.py run \
  --type-sequence follow_up,denial --samples-per-type 1 --save-to typed_pair_001 \
  --audio-native-provider openai --audio-native-model gpt-realtime-1.5 \
  --user-llm openai/gpt-4.1 --user-llm-api-base default \
  --user-llm-api-key-env OPENAI_API_KEY --tts-provider openai
```

在 `data/simulations/typed_pair_001/` 下，`sequence/sample_00/` 保存主题计划和运行结果，`events.csv` 记录实际观察到的打断，`summary.json` 按类型汇总。核对本次是否覆盖两种打断时，以事件表为准。

## 评估已观察到的打断

```bash
uv run --extra voice python src/experiments/tau_voice/contextual_turn_taking_judge.py \
  --events-csv data/simulations/typed_pair_001/events.csv \
  --output data/simulations/typed_pair_001/judge.json \
  --max-events 2 --review-model openai/gpt-4o-mini
```

`event_records` 对每个选中的打断评估助手回复的正确性、连贯性和相关性。`conversation_records` 对这些事件涉及的每场会话评一次用户自然度。按类型过滤或限制事件数也会改变参与会话评分的样本。事件表中至少要有一个符合条件的事件。加 `--dry-run` 可在已有轨迹上检查两类 prompt。[评分实现](contextual_turn_taking_judge.py)
