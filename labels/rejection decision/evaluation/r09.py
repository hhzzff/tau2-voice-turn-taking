"""R09 with a stipulated 200 ms backchannel and the original 4.8 s gap."""

import json
from pathlib import Path

from tau2.config import DEFAULT_DUPLEX_USER_MODEL
from tau2.user.duplex_evaluation import assess_report, judge_report
from tau2.user.duplex_events import DuplexScenario
from tau2.utils.llm_utils import duplex_text_route

root = Path(__file__).resolve().parent
case = next(
    c
    for c in json.loads((root.parent / "prompts.json").read_text())["items"]
    if c["id"] == "R09"
)
plan = DuplexScenario(
    selected_events=[case["task"]],
    include_proactive_opportunities=False,
    language="English",
)
row = dict(
    event_id=case["task"],
    status="observed",
    target_state="speaking",
    start_seconds=3,
    end_seconds=3.2,
    marker_seconds=3.2,
    observation_end_seconds=10,
    stimulus=dict(text="Mhm."),
    prior_conversation=[dict(role="assistant", seconds=0, text=case["before"])],
    asr_observations=[
        dict(
            segment_id=1,
            audio_start_seconds=0,
            audio_end_seconds=3.1,
            transcript=case["before"],
        ),
        dict(
            segment_id=2,
            audio_start_seconds=7.9,
            audio_end_seconds=9.5,
            transcript=case["after"],
        ),
    ],
    observations=[
        dict(
            seconds=i / 10,
            speaking=i == 30 or 79 <= i < 95,
            user_speaking=i < 32,
            stimulus_audible=i < 32,
            text=case["after"] if i == 79 else "",
        )
        for i in range(30, 100)
    ],
)
report = assess_report(plan, dict(status="complete", events=[row]), 0.1)
with duplex_text_route("official"):
    judged = judge_report(plan, report, DEFAULT_DUPLEX_USER_MODEL)["events"][0]
assert "judge_error" not in judged
print(judged["verdict"], judged["reason"])
(root / "R09-timed.json").write_text(
    json.dumps(
        dict(expected="fail", synthetic=True, result=judged),
        ensure_ascii=False,
        indent=2,
    )
)
