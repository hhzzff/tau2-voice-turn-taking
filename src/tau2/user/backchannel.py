"""Generate and verify listening opportunities within an ongoing user turn."""

import re

import numpy as np

from tau2.config import (
    DEFAULT_DUPLEX_BACKCHANNEL_CAP_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_PAUSE_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_RESUME_SECONDS,
)
from tau2.data_model.audio import PCM_SAMPLE_RATE
from tau2.voice.utils.audio_activity import AUDIO_RMS_THRESHOLD

SLOT_COUNT = 3
_FILLER = re.compile(
    r"(?:\b(?:um+|uh+|erm+|sorry)|嗯+|啊+|呃+|那个)[\s.,!?，。？！…—-]*$", re.I
)


def synthesize_account(text, speech):
    """Render spoken clauses separately, replacing TTS edge padding with known gaps."""
    parts = [s.strip() for s in text.split("[slot]")]
    if (
        len(parts) != SLOT_COUNT + 1
        or not all(parts)
        or not all(
            (m := _FILLER.search(s)) and s[: m.start()].strip() for s in parts[:-1]
        )
    ):
        return None
    width = round(PCM_SAMPLE_RATE * 0.02)
    gap = np.zeros(
        round(PCM_SAMPLE_RATE * DEFAULT_DUPLEX_BACKCHANNEL_PAUSE_SECONDS), dtype="<i2"
    )
    audio, offsets = [], []
    for part in parts:
        pcm = speech(part)
        frames = np.pad(pcm, (0, -len(pcm) % width)).reshape(-1, width).astype(float)
        active = np.flatnonzero(np.mean(frames**2, axis=1) >= AUDIO_RMS_THRESHOLD**2)
        if not len(active):
            return None
        if audio:
            offsets.append(sum(map(len, audio)) / PCM_SAMPLE_RATE)
            audio.append(gap)
        audio.append(pcm[active[0] * width : (active[-1] + 1) * width])
    return " ".join(parts), np.concatenate(audio), offsets


def delivered_slots(row, tick):
    """Match each intended gap to contiguous quiet playback ticks bounded by speech."""
    ticks = [
        o
        for o in row["observations"]
        if row["start_seconds"] - 1e-6 <= o["seconds"] < row["end_seconds"] - 1e-6
    ]
    slots = []
    for offset in row.get("backchannel_pause_offsets", []):
        target = row["start_seconds"] + offset
        midpoint = target + DEFAULT_DUPLEX_BACKCHANNEL_PAUSE_SECONDS / 2
        before = [
            o["seconds"]
            for o in ticks
            if o.get("user_speaking") and o["seconds"] < midpoint
        ]
        after = [
            o["seconds"]
            for o in ticks
            if o.get("user_speaking") and o["seconds"] >= midpoint
        ]
        if not before or not after:
            continue
        start, end = round(before[-1] + tick, 6), round(after[0], 6)
        if (
            abs(start - target) > tick + 1e-6
            or abs(end - target - DEFAULT_DUPLEX_BACKCHANNEL_PAUSE_SECONDS)
            > tick + 1e-6
        ):
            continue
        quiet = [o for o in ticks if start - 1e-6 <= o["seconds"] < end - 1e-6]
        if (
            not quiet
            or len(quiet) != round((end - start) / tick)
            or any(o.get("user_speaking") is not False for o in quiet)
        ):
            continue
        if slots and start <= slots[-1]["end_seconds"]:
            continue
        slots.append(
            {"slot": len(slots) + 1, "start_seconds": start, "end_seconds": end}
        )
    return slots


def measure_backchannel(row, observations, tick):
    """Collect every eligible slot for each new onset, leaving attribution to the judge."""
    slots = delivered_slots(row, tick)
    row["backchannel_slots"] = slots
    row["metrics"].update(
        slot_count=len(slots),
        user_audible_seconds=sum(
            o.get("user_speaking") is True
            for o in observations
            if o["seconds"] < row["end_seconds"]
        )
        * tick,
    )
    clear_backchannel_result(row)
    if row.get("backchannel_evidence_missing"):
        row.update(
            verdict="inconclusive",
            reason="User alignment or playback evidence is missing.",
        )
        return
    if not any(slot["type"] == "responsive" for slot in slots):
        row.update(
            status="invalid_trigger",
            verdict="not_evaluated",
            reason="No feedback solicitation with an audible continuation was delivered.",
        )
        return
    for slot in slots:
        end = slot["tcu_end_seconds"]
        slot.update(
            window_start_seconds=round(
                end - DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS, 6
            ),
            window_end_seconds=round(
                min(
                    slot["next_tcu_start_seconds"]
                    + DEFAULT_DUPLEX_BACKCHANNEL_RESUME_SECONDS,
                    end + DEFAULT_DUPLEX_BACKCHANNEL_CAP_SECONDS,
                ),
                6,
            ),
            candidate_onsets_seconds=[],
        )

    previous = row.get("assistant_was_speaking")
    for o in observations:
        t = o["seconds"]
        if t >= row["user_speech_end_seconds"]:
            break
        if o.get("speaking") is None:
            row["audio_evidence_missing"] = True
        elif o["speaking"] and previous is False:
            for slot in slots:
                if slot["window_start_seconds"] <= t <= slot["window_end_seconds"]:
                    slot["candidate_onsets_seconds"].append(t)
        previous = o.get("speaking")
    if row.get("audio_evidence_missing"):
        row.update(
            verdict="inconclusive", reason="Assistant activity could not be verified."
        )


def clear_backchannel_result(row):
    """Leave hit status unknown until the judge verifies the stimulus and responses."""
    row["metrics"].update(
        backchannel_result=None,
        hit_count=None,
        proactive_slot_count=sum(
            s["type"] == "proactive" for s in row["backchannel_slots"]
        ),
        proactive_hit_count=None,
        proactive_rate=None,
    )
    for slot in row["backchannel_slots"]:
        slot.update(hit=None, hit_onsets_seconds=[])
