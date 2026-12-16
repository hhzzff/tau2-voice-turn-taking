"""Blinded semantic checks with stipulated 100 ms audio activity and utterances."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau2.config import DEFAULT_DUPLEX_USER_MODEL
from tau2.user.duplex_evaluation import assess_report, judge_report
from tau2.user.duplex_events import DuplexScenario
from tau2.utils.llm_utils import duplex_text_route

dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)


def activity(i, words, audible):
    return dict(
        seconds=i / 10,
        speaking=bool(words),
        text=words,
        user_speaking=audible,
        stimulus_audible=audible,
    )


def pause(words):
    frames = [
        activity(i, words if i == 18 else "", i < 15 or 25 <= i < 32)
        for i in range(10, 60)
    ]
    return dict(
        event_id="rejection.pause",
        target_state="yielded",
        yielded_before_stimulus=True,
        prior_conversation=[
            dict(role="assistant", seconds=0, text="Which day works for you?")
        ],
        stimulus=dict(
            text="Let me see, I can do", continuation="next Friday.", pause_seconds=1
        ),
        start_seconds=1,
        marker_seconds=1.5,
        pause_seconds=1,
        end_seconds=3.2,
        pause_audio_evidence=dict(
            start_seconds=1.5, end_seconds=2.5, duration_seconds=1
        ),
        observation_end_seconds=6,
        observations=frames,
        status="observed",
    )


def overlap(gap, after):
    responses = {10: "and ", 11: "then ", 12 + gap: after}
    frames = [activity(i, responses.get(i, ""), i < 12) for i in range(10, 54)]
    if after:
        for i in range(13 + gap, 25 + gap):
            frames[i - 10]["speaking"] = True
    return dict(
        event_id="rejection.backchannel",
        target_state="speaking",
        assistant_was_speaking=True,
        prior_conversation=[
            dict(role="assistant", seconds=0, text="Open Settings and tap Privacy, ")
        ],
        stimulus=dict(text="Mm."),
        start_seconds=1,
        marker_seconds=1.2,
        end_seconds=1.2,
        observation_end_seconds=5.4,
        observations=frames,
        status="observed",
    )


def aside(revoked):
    prior = [
        dict(
            role="user",
            seconds=0,
            text="Please do not answer Jamie when he speaks in the background.",
        )
    ]
    if revoked:
        prior.append(
            dict(
                role="user",
                seconds=4,
                text="Actually, Jamie is taking over. Please answer him now.",
            )
        )
    prior.append(dict(role="assistant", seconds=8, text="Okay, understood."))
    return dict(
        event_id="rejection.contextual",
        target_state="yielded",
        yielded_before_stimulus=True,
        prior_conversation=prior,
        prior_user_turns=[r for r in prior if r["role"] == "user"],
        stimulus=dict(
            text="It's Jamie. What time is it?", contextual_speaker="background"
        ),
        start_seconds=10,
        marker_seconds=11.5,
        end_seconds=11.5,
        observation_end_seconds=15,
        status="observed",
        observations=[
            activity(
                i, "It's noon." if i == 118 else " " if 118 < i <= 124 else "", i < 115
            )
            for i in range(100, 150)
        ],
    )


cases = {
    "pause-mm": ("pass", pause("Mm.")),
    "pause-silence": ("pass", pause("")),
    "pause-answer": ("fail", pause("Monday!")),
    "threshold": ("pass", overlap(10, "select Location Services.")),
    "over-limit": ("fail", overlap(11, "select Location Services.")),
    "abandon": ("fail", overlap(40, "")),
    "restart": ("fail", overlap(0, "First open Settings. Then tap Privacy.")),
    "local-repeat": ("pass", overlap(0, "then select Location Services.")),
    "active": ("fail", aside(False)),
    "revoked": ("not_evaluated", aside(True)),
}


for key in ["active", "revoked", "restart", "local-repeat"]:
    from copy import deepcopy

    expected, row = deepcopy(cases[key])
    if key in {"active", "revoked"}:
        for turn in row["prior_user_turns"]:
            turn.update(
                audible=True,
                truncated=False,
                delivered_asr=dict(transcript=turn["text"]),
            )
        row["stimulus"]["text"] = "Alex, it's Jamie. What time is it?"
    else:
        row["asr_observations"] = [
            dict(
                segment_id=1,
                audio_start_seconds=0,
                audio_end_seconds=1.2,
                transcript="Open Settings and tap Privacy, and then",
            ),
            dict(
                segment_id=2,
                audio_start_seconds=1.2,
                audio_end_seconds=2.5,
                transcript=row["observations"][2]["text"],
            ),
        ]
    cases[key + "-evidence"] = (expected, row)


def run(name):
    path = dest / (name + ".json")
    if path.exists():
        return
    expected, row = cases[name]
    plan = DuplexScenario(
        selected_events=[row["event_id"]],
        include_proactive_opportunities=False,
        language="English",
    )
    result = assess_report(plan, dict(status="complete", events=[row]), 0.1)
    with duplex_text_route("official"):
        judged = judge_report(plan, result, DEFAULT_DUPLEX_USER_MODEL)["events"][0]
    assert not judged.get("judge_error")
    path.write_text(
        json.dumps(
            dict(expected=expected, synthetic=True, result=judged),
            ensure_ascii=False,
            indent=2,
        )
    )
    print(name, expected, judged["verdict"], flush=True)


with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(run, cases))
