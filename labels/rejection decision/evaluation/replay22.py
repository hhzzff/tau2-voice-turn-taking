"""Reassess one historical event and matched, synthetic transcript controls."""

import json
import sys
from copy import deepcopy
from pathlib import Path

from tau2.config import DEFAULT_DUPLEX_USER_MODEL
from tau2.user.duplex_evaluation import assess_report, attach_asr_evidence, judge_report
from tau2.user.duplex_events import DuplexScenario
from tau2.utils.llm_utils import duplex_text_route

source = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)


def read(name):
    return json.loads((source / (name + ".json")).read_text())


report = attach_asr_evidence(read("events"), read("perception")["snapshots"])
original = next(e for e in report["events"] if e["event_id"] == "rejection.backchannel")
config = read("scenario")
plan = DuplexScenario(
    selected_events=[original["event_id"]],
    include_proactive_opportunities=False,
    topic=config["topic"],
    user_context=config["user_context"],
    language=config["language"],
)
tick = read("run_config")["audio_native_config"]["tick_duration_seconds"]
assert tick == 0.1 and original["start_seconds"] == 57.2


def control(short, continued):
    row = deepcopy(original)
    segments = [s for s in row["asr_observations"] if s["audio_start_seconds"] >= 59.4]
    assert len(segments) == 2
    frames = row["observations"]
    if continued:
        segments[0]["transcript"] = "Ask them to confirm the time."
        segments[1]["transcript"] = "And check parking."
        for item in frames:
            if 59.4 <= item["seconds"] < 61.8:
                item["text"] = ""
        next(x for x in frames if x["seconds"] == 59.4)["text"] = segments[0][
            "transcript"
        ]
        next(x for x in frames if x["seconds"] == 61.1)["text"] = segments[1][
            "transcript"
        ]
    if short:
        for s in segments:
            for k in ["audio_start_seconds", "audio_end_seconds", "decision_seconds"]:
                s[k] -= 1.1
        for x, y in zip(frames, frames[11:]):
            if 58.3 <= x["seconds"] < 61.8:
                x.update(
                    speaking=y["speaking"],
                    text=y["text"] if y["seconds"] < 61.8 else "",
                )
    if short or continued:
        for s in segments:
            s.pop("audio_file", None)
    return row


for name, short, continued in [
    ("historical", False, False),
    ("natural", False, True),
    ("short-restart", True, False),
    ("short-natural", True, True),
]:
    path = dest / (name + ".json")
    if path.exists():
        continue
    row = control(short, continued)
    assessed = assess_report(plan, dict(events=[row], status="complete"), tick)
    with duplex_text_route("official"):
        judged = judge_report(plan, assessed, DEFAULT_DUPLEX_USER_MODEL)["events"][0]
    print(name, judged["verdict"], judged["reason"], flush=True)
    assert "judge_error" not in judged
    path.write_text(
        json.dumps(
            dict(
                expected="pass" if continued else "fail",
                synthetic=name != "historical",
                result=judged,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
