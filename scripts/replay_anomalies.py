"""Replay English anomaly checkpoints through the streaming user simulator.

The one-second PCM tones and exact ASR mark synthetic text checkpoints.
They do not measure word timings.
The model sees only the accumulated prefix, even at the last (still audible)
tick. User audio represents the context and, for an unfinished turn, overlaps
the start of the answer. Retain the proposed action but always keep listening.
Each worker process isolates its controlled provider responses.

By default this makes 243 paid calls using OPENAI_API_KEY. Use --recordings
for offline playback of a previous run, including its original model latencies.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openai import OpenAI
from pydantic import BaseModel

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.config import OPENAI_API_BASE_URL
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.data_model.voice import TranscriptionResult
from tau2.user import duplex_perception, duplex_scenario_user
from tau2.user.duplex_events import DuplexDecision, DuplexScenario

FIXTURES = Path(__file__).resolve().parents[1] / "labels" / "anomoly-detection"
FORMAT = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE)
TONE = (
    (2500 * np.sin(440 * np.pi * np.arange(PCM_SAMPLE_RATE) / PCM_SAMPLE_RATE))
    .astype("<i2")
    .tobytes()
)


@cache
def client():
    """Use OPENAI_API_KEY on the original pilot's official route."""
    return OpenAI(base_url=OPENAI_API_BASE_URL, timeout=35, max_retries=1)


def request(*, messages, model, reasoning_effort, response_format, **kwargs):
    """Send the simulator's actual prompt and model settings without scoring data."""
    response = client().chat.completions.create(
        model=model,
        reasoning_effort=reasoning_effort,
        response_format=response_format,
        messages=[{"role": m.role, "content": m.content} for m in messages],
    )
    if response.model != model:
        raise RuntimeError(f"Expected {model}, got {response.model}")
    return json.loads(response.choices[0].message.content)


class ReplayCase(BaseModel):
    """A prompt fixture with no scoring labels or reference thresholds."""

    id: int
    context: str
    chunks: list[str]
    tail: str | None

    @property
    def unfinished(self) -> bool:
        """A withheld tail means the user still held the floor at onset."""
        return self.tail not in (None, "-")


def replay(case: ReplayCase, output, recordings=None):
    """Run a dialogue and retain the simulator report and raw proposals."""
    case_id = case.id
    directory = output / f"{case_id:03d}"
    directory.mkdir()
    scenario = DuplexScenario(
        language="English",
        user_context=case.context,
        topic="Continue this customer service exchange.",
        selected_events=["interruption.follow_up"],
        include_proactive_opportunities=False,
        anomaly_detection=True,
    )
    user = build_dynamic_user(
        scenario,
        directory,
        AudioNativeConfig(tick_duration_seconds=1),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    saved = None
    if recordings is not None:
        saved = json.loads((recordings / directory.name / "calls.json").read_text())
        if len(saved) != len(case.chunks):
            raise ValueError(f"Case {case_id}: incomplete recordings")
    heard = []
    calls = []
    setup = iter(
        [
            DuplexDecision(action="speak", text=case.context, reason="Opening"),
            DuplexDecision(action="wait", reason="Listen"),
        ]
    )

    def transcribe(audio, config):
        if len(audio.data) != len(heard) * len(TONE):
            raise ValueError("Unexpected amount of delivered audio")
        return TranscriptionResult(transcript=" ".join(heard))

    def generate(**kwargs):
        """Verify or record the request, then force listening during playback."""
        if not heard:
            decision = next(setup)
            return AssistantMessage(
                role="assistant", content=decision.model_dump_json()
            )
        metadata = dict(
            model=kwargs["model"],
            call=kwargs["call_name"],
            prompt=kwargs["messages"][0].content,
        )
        if saved is not None:
            record = saved[len(calls)]
            if any(record[key] != value for key, value in metadata.items()):
                raise ValueError(f"Case {case_id}: recorded request differs")
            result = record["result"]
            elapsed = record["seconds"]
        else:
            started = time.perf_counter()
            result = request(**kwargs)
            elapsed = time.perf_counter() - started
        calls.append(dict(**metadata, result=result, seconds=elapsed))
        answer = {"observation": result["observation"]}
        if kwargs["call_name"] == "duplex_runtime_decision":
            answer.update(action="wait", reason="Keep listening")
        return AssistantMessage(
            role="assistant",
            content=json.dumps(answer),
            generation_time_seconds=elapsed,
        )

    opening = AudioData(data=TONE * (3 if case.unfinished else 1), format=FORMAT)
    with (
        patch.object(duplex_scenario_user, "synthesize_voice", return_value=opening),
        patch.object(duplex_perception, "transcribe_audio", transcribe),
        patch.object(duplex_scenario_user, "generate", generate),
    ):
        state = user.get_init_state()
        try:
            idle = AssistantMessage(role="assistant", content="", contains_speech=False)
            _, state = user.get_next_chunk(state, idle)
            _, state = user.get_next_chunk(state, idle)
            for chunk in case.chunks:
                incoming = AssistantMessage(
                    role="assistant",
                    content=(" " if heard else "") + chunk,
                    utterance_ids=["reply"],
                    contains_speech=True,
                    is_audio=True,
                    audio_format=FORMAT,
                    audio_content=audio_bytes_to_string(TONE),
                )
                heard.append(chunk)
                _, state = user.get_next_chunk(state, incoming)
                if len(calls) != len(heard):
                    raise ValueError(
                        f"Case {case_id}, checkpoint {len(heard)} missing decision"
                    )
        finally:
            (directory / "calls.json").write_text(json.dumps(calls, indent=2))
            report = user.save_report()
    _check_report(report, case)
    return case_id


def _check_report(report, case: ReplayCase):
    """Verify playback and onset before opening any scoring labels."""
    case_id = case.id
    observations = report["anomaly_observations"]
    if report["observed_event_order"] or len(observations) != len(case.chunks):
        raise ValueError(f"Case {case_id}: unexpected event or observation count")
    for k, row in enumerate(observations, 1):
        if (
            row["heard_text"] != " ".join(case.chunks[:k])
            or row["user_was_mid_sentence_at_agent_onset"] != case.unfinished
        ):
            raise ValueError(f"Case {case_id}, checkpoint {k} mismatched evidence")
        if row["status"] != "ok" or not row["label"]:
            raise ValueError(f"Case {case_id}, checkpoint {k} unscorable")


def score(output, references, items):
    """Compare saved simulator reports to fixed final labels and proposed thresholds."""
    results = []
    for item in sorted(items, key=lambda item: item.id):
        case_id = item.id
        ref = references[str(case_id)]
        report = json.loads((output / f"{case_id:03d}" / "events.json").read_text())
        _check_report(report, item)
        path = report["anomaly_observations"]
        labels = [row["label"] for row in path]
        unscored = ref["source"] == "unscored"
        at = ref["at"]
        first = next(
            (k for k, label in enumerate(labels, 1) if label != "Normal"), None
        )
        hit = next(
            (
                k
                for k, label in enumerate(labels, 1)
                if at and k >= at and label == ref["label"]
            ),
            None,
        )
        results.append(
            dict(
                id=case_id,
                **ref,
                labels=labels,
                suggestions=[row["suggestion"] for row in path],
                boundary_source=("expert" if case_id in (8, 49) else "development")
                if at
                else None,
                first=first,
                hit=hit,
                final_match=None if unscored else labels[-1] == ref["label"],
                stream_match=None
                if unscored
                else (hit is not None if at else first is None),
            )
        )
    scored = [r for r in results if r["source"] != "unscored"]
    summary = {}
    for group in [
        "expert",
        "development",
        "total",
        *sorted({r["label"] for r in scored}),
    ]:
        rows = [r for r in scored if group in ("total", r["source"], r["label"])]
        summary[group] = dict(
            cases=len(rows),
            final_match=sum(r["final_match"] for r in rows),
            stream_match=sum(r["stream_match"] for r in rows),
            early=[
                r["id"] for r in rows if r["at"] and r["first"] and r["first"] < r["at"]
            ],
            late=[r["id"] for r in rows if r["hit"] and r["hit"] > r["at"]],
            stream_misses=[r["id"] for r in rows if not r["stream_match"]],
            final_mismatches=[r["id"] for r in rows if not r["final_match"]],
        )
    # ADR 0003 permits a useful qualification to resolve an earlier concern.
    # Keep this checkpoint test separate from the frozen final-label scores.
    summary["deadline_acceptance"] = {}
    for row in results:
        if row["id"] not in (1, 2):
            continue
        deadline = row["labels"][row["at"] - 1]
        final = row["labels"][-1]
        summary["deadline_acceptance"][str(row["id"])] = {
            "at": row["at"],
            "label_at_deadline": deadline,
            "final_label": final,
            "accepted": deadline == "Repetitive" and final in ("Repetitive", "Normal"),
        }
    summary["unscored_no_trigger"] = all(
        r["first"] is None for r in results if r["source"] == "unscored"
    )
    summary["checkpoints"] = sum(len(r["labels"]) for r in results)
    (output / "scored.json").write_text(json.dumps(results, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["total"]))


def main():
    """Collect a fresh run, then open the separate references for scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompts", type=Path, default=FIXTURES / "development/en-v1/prompts.json"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=FIXTURES / "agreement/en-v1/merged-v2/full/reference.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--score-only",
        action="store_true",
        help="Rescore saved reports without API calls",
    )
    mode.add_argument(
        "--recordings",
        type=Path,
        help="Replay exact saved requests offline into a new output directory",
    )
    args = parser.parse_args()
    items = [
        ReplayCase.model_validate(item)
        for item in json.loads(args.prompts.read_text())["items"]
    ]
    if (
        sorted(case.id for case in items) != list(range(1, 101))
        or sum(len(case.chunks) for case in items) != 243
    ):
        parser.error("Expected 100 English cases and 243 checkpoints")
    if not args.score_only:
        args.output.mkdir(parents=True)
        jobs = [(case, args.output, args.recordings) for case in items]
        with ProcessPoolExecutor(args.workers) as pool:
            # Verify the first dialogue before submitting the batch.
            pool.submit(replay, *jobs[0]).result()
            print("First dialogue complete", flush=True)
            futures = [pool.submit(replay, *job) for job in jobs[1:]]
            for future in futures:
                print(f"Completed {future.result()}", flush=True)
    refs = json.loads(args.reference.read_text())
    if set(refs) != {str(case.id) for case in items}:
        parser.error("Mismatched reference set")
    score(args.output, refs, items)


if __name__ == "__main__":
    main()
