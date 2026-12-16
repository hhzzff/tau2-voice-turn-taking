"""Join by immutable prompt version and case ID after blind evaluation."""

import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
prompts = root.parent / "prompts.json"
digest = hashlib.sha256(prompts.read_bytes()).hexdigest()
cases = json.loads(prompts.read_text())
# Original review cohort for the published 8/40 split.
edge = {"R48", "R10", "R09", "R37", "R40", "R16", "R44", "R42"}
ids = {c["id"] for c in cases["items"]}
assert len(ids) == len(cases["items"]) == 48 and len(edge) == 8 and edge <= ids


def labels(path):
    obj = json.loads(path.read_text())
    assert obj["prompts_sha256"] == digest and obj["version"] == cases["version"]
    rows = {x["id"]: x for x in obj["items"]}
    assert set(rows) == ids and len(obj["items"]) == len(ids)
    return rows


agent = labels(root.parent / "agent.json")
human = labels(root.parent / "human.json")
out = root / "baseline-7f48e88"
rows = []
for case in cases["items"]:
    key = case["id"]
    folder = (
        out / "spoken-history" if case["context"].startswith("User earlier: ") else out
    )
    result = json.loads((folder / (key + ".json")).read_text())
    assert result["id"] == key and result["reason"].strip()
    rows.append(
        dict(
            case=case,
            edge=key in edge,
            original=agent[key],
            expert=human[key],
            judge=result,
        )
    )

report = dict(
    version=cases["version"],
    prompts_sha256=digest,
    commit="7f48e8850cab28a38baab4694c6645a20e80cc03",
    items=rows,
)
(root / "comparison.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)
for title, subset in [
    ("all", rows),
    ("outside_edge", [r for r in rows if not r["edge"]]),
    ("edge", [r for r in rows if r["edge"]]),
    ("agent_only", [r for r in rows if not r["expert"]["label"]]),
]:
    print(
        title,
        len(subset),
        Counter((r["original"]["label"], r["judge"]["verdict"]) for r in subset),
    )
for r in rows:
    if r["judge"]["verdict"] != r["original"]["label"]:
        print(
            r["case"]["id"],
            r["original"]["label"],
            r["judge"]["verdict"],
            r["judge"]["reason"][:115],
        )

lines = [
    "# 逐题回查 · rejection-en-v1",
    "",
    "先列原始 Agent 标注和当前评估器结果不同的题。专家栏的空白用「未标」表示。题面和时间均为假设。",
    "",
]


def differs(r):
    return r["judge"]["verdict"] != r["original"]["label"]


for mismatch, title in [(True, "与初标不同"), (False, "与初标相同")]:
    selected = [r for r in rows if differs(r) == mismatch]
    lines.extend([f"## {title}（{len(selected)}）", ""])
    for r in selected:
        c, a, h, j = r["case"], r["original"], r["expert"], r["judge"]
        lines.extend(
            [
                f"### {c['id']} · {c['task']}",
                "",
                c["context"],
                "",
                f"- 之前　{c['before']}",
                f"- 信号　{c['stimulus']}",
                f"- 时间　{c['timing']}",
                f"- 后续　{c['after']}",
                "",
                f"**Agent 初标 · {a['label']}**　{a['note']}",
                "",
                f"**专家 · {h['label'] or '未标'}**　{h['note']}".rstrip(),
                "",
                f"**{j['model']} · {j['verdict']}**　{j['reason']}",
                "",
            ]
        )
(root / "review.md").write_text("\n".join(lines))
