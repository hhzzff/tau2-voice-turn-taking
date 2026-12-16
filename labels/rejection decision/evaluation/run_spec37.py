"""Run the existing semantic judge on hypothetical English observation records."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values

root = Path(__file__).resolve().parent
repo = root.parents[2]
if not os.getenv("OPENAI_API_KEY"):
    env = dotenv_values(repo.parent / "tau2-voice-turn-taking/.env")
    os.environ["OPENAI_API_KEY"] = env["AGORA_OPENAI_API"]

source = root.parent / "prompts.json"
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "bccbb0bf1bdbd3342fd4b462dce768ce44ae1c280005cc9df9c18675dbbc61f3"
)
cases = json.loads(source.read_bytes())["items"]
output = root / "spec37-text"


def run(case):
    """Save one blinded judgment, preserving existing results on retry."""
    from tau2.config import DEFAULT_DUPLEX_USER_MODEL
    from tau2.user.duplex_evaluation import judge_report
    from tau2.user.duplex_events import DuplexScenario
    from tau2.utils.llm_utils import duplex_text_route

    folder = (
        output / "spoken-history"
        if case["context"].startswith("User earlier: ")
        else output
    )
    folder.mkdir(exist_ok=True)
    path = folder / (case["id"] + ".json")
    if path.exists():
        return
    prior = []
    context = case["context"]
    if context.startswith("User earlier: "):
        history, state = context.rsplit(". Assistant is ", 1)
        context = "Assistant is " + state
        for turn in history.removeprefix("User earlier: ").split(". Later: "):
            prior.append({"role": "user", "text": turn + "."})
    plan = DuplexScenario(
        selected_events=[case["task"]],
        include_proactive_opportunities=False,
        assistant_observation="proportional",
        topic="Hypothetical conversation. Timing descriptions are stipulated observations.",
        user_context=context,
    )
    event = dict(
        event_id=case["task"],
        status="observed",
        start_seconds=None,
        end_seconds=None,
        marker_seconds=None,
        verdict="inconclusive",
        reason="No automated timing rule applied. Use the described relative timing and activity. A standalone dash means no further speech.",
        metrics={},
        stimulus={"text": case["stimulus"]},
        prior_conversation=prior + [{"before": case["before"]}],
        observations=[
            {
                "source": "Hypothetical delivered activity. Relative times are stipulated. A standalone dash means no further speech.",
                "context": context,
                "stimulus": case["stimulus"],
                "timing": case["timing"],
                "assistant_after": case["after"],
            }
        ],
    )
    with duplex_text_route("official"):
        result = judge_report(
            plan, {"events": [event], "summary": {}}, DEFAULT_DUPLEX_USER_MODEL
        )
    row = result["events"][0]
    if "judge_error" in row:
        print(case["id"], row["judge_error"], flush=True)
        return
    assert "validity" in row["event_judgment"]
    data = dict(
        id=case["id"],
        model=row["judge_model"],
        route="official",
        status=row["status"],
        **row["event_judgment"],
    )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(case["id"], data["verdict"], flush=True)


if __name__ == "__main__":
    output.mkdir(exist_ok=True)
    run(cases[0])
    if (output / "R01.json").exists():
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(run, cases[1:]))
