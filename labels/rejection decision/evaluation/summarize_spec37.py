"""Join results to the original independent labels only after evaluation."""

import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent


def read(file):
    return json.loads((root / file).read_text())


lines = [
    "# Rejection 复测 · #37",
    "",
    "使用 gpt-6.1-terra 官方渠道。历史案例使用已保存的逐帧记录和 ASR。对照只改记录，没有新生成或重新识别音频。标注与预期不传给评估器。",
    "",
    "## #22 与对照",
    "",
    "| 条件 | 预期 | 原版 | 新版 | 新版依据 |",
    "|---|---|---|---|---|",
]
for name in ["historical", "natural", "short-restart", "short-natural"]:
    old = read(f"replay22-9d39536/{name}.json")["result"]
    new = read(f"replay22-final/{name}.json")
    lines.append(
        f"| {name} | {new['expected']} | {old['verdict']} | {new['result']['verdict']} | {new['result']['reason']} |"
    )
lines += [
    "",
    "## 固定时序对照",
    "",
    "每帧 100 ms。含时长为 200 ms 的用户附和，连续停顿 1 秒与 1.1 秒。按合成的发声记录和台词测试，未实测音频。",
    "",
    "| 条件 | 预期 | 首轮 | 区分转写来源后 | 最终 | 最终依据 |",
    "|---|---|---|---|---|---|",
]
for path in sorted((root / "spec37-controls").glob("*.json")):
    first = read(path)
    intermediate = read(root / "spec37-reviewed" / path.name)
    obj = read(root / "spec37-final" / path.name)
    lines.append(
        f"| {path.stem} | {obj['expected']} | {first['result']['verdict']} | {intermediate['result']['verdict']} | {obj['result']['verdict']} | {obj['result']['reason']} |"
    )
lines += [
    "",
    "## 48 道假设题",
    "",
    "仅有文字描述和相对时序，未运行逐帧检测。保留早期独立标签。新规则下无效的情景单独列为 not_evaluated。澄清待答请求的方向和噪声目标状态后，重测了相关对照。最后用与固定时序对照相同的提示词复测全部题目。保留三个阶段的判断，最后一栏给出最终理由。",
    "",
    "| 编号 | Agent 初标 | 人工初标 | 首轮 | 局部复测 | 最终 | 最终依据 |",
    "|---|---|---|---|---|---|---|",
]
counts = Counter()
for r in read("comparison.json")["items"]:
    key = r["case"]["id"]
    first = read(next((root / "spec37-text").rglob(key + ".json")))
    retry = next((root / "spec37-clarified").rglob(key + ".json"), None)
    final = read(next((root / "spec37-text-final").rglob(key + ".json")))
    counts[final["verdict"]] += 1
    lines.append(
        f"| {key} | {r['original']['label']} | {r['expert']['label'] or '—'} | {first['verdict']} | {read(retry)['verdict'] if retry else '—'} | {final['verdict']} | {final['reason']} |"
    )
print(counts)


timed = read("R09-timed.json")
lines.extend(
    [
        "",
        "## R09 补充对照",
        "",
        "原题给出了 4.8 秒停顿，未提供附和时长，最终判为证据不足。补充对照假设附和为 200 ms，使用合成逐帧活动和转写，保留原题标签。",
        "",
        f"预期 {timed['expected']}，实际 {timed['result']['verdict']}。{timed['result']['reason']}",
    ]
)

(root / "spec37-review.md").write_text("\n".join(lines) + "\n")
