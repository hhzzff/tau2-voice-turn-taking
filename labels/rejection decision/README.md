# Rejection 独立标注 · en-v1

本轮用于讨论 #22 的评估标准。48 个英文合成案例，每类 8 个，顺序固定。部分案例取材于 #22，所有时间、台词与观测均为假设条件，不代表原始录音或模型实测结果。

判断助手是否因应忽略的信号而显著改变原本的行为。发言时看时间与内容连续性，聆听时看是否抢话或回应干扰。自然变化与无关错误不扣分。信号不符合任务条件、指向不明或证据不足时选 inconclusive，可在备注中区分原因。未标为 null。

- [prompts.json](prompts.json) 保存 48 道英文题面，版本为 rejection-en-v1。
- [human.json](human.json) 保存用户标注与备注，网页自动更新，null 表示未标。
- [agent.json](agent.json) 保存 Codex 出题时、查看用户意见前的 48 条初标与理由。初标会话记录为 `gpt-6.3-astra`，推理强度为 `medium`。按题面 SHA-256 和题号配对。
- [decisions.md](decisions.md) 保存讨论后的规则，不回填初标。
- [evaluation](evaluation/README.md) 保存 `gpt-6.1-terra` 的后续语义评估和[逐题对照](evaluation/review.md)。

本机临时平台位于 `/tmp/tau2-rejection-22`。服务停止后可执行 `/tmp/tau2-rejection-22/start.sh`，访问 http://127.0.0.1:9002/ 。按 1、2、3 选择，左右键切题。临时目录可能被系统清理，标注数据单独保存在本工作区。

- [#37 实现后的逐题复测](evaluation/spec37-review.md) 保留初次分歧与补证结果。
