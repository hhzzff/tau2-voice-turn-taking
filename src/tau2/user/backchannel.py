"""Generate and verify listening opportunities within an ongoing user turn."""

import re

import numpy as np

from tau2.config import (
    DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_PAUSE_SECONDS,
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
    """Only new assistant speech onsets near delivered slots are candidates."""
    slots = delivered_slots(row, tick)
    metrics = row["metrics"]
    metrics.update(
        slot_count=len(slots),
        hit_count=None,
        hit_rate=None,
        user_audible_seconds=sum(
            o.get("user_speaking") is True
            for o in observations
            if o["seconds"] < row["end_seconds"]
        )
        * tick,
    )
    row["backchannel_slots"] = slots
    if len(slots) != SLOT_COUNT:
        row.update(
            status="invalid_trigger",
            verdict="not_evaluated",
            reason="Three delivered backchannel slots could not be verified.",
        )
        return
    # The last PCM block can include silence. Stop accepting candidates at
    # the last audible user tick, even if the scheduled waveform ends later.
    user_end = min(
        row["end_seconds"],
        max(
            o["seconds"] + tick
            for o in observations
            if o.get("user_speaking") and o["seconds"] < row["end_seconds"]
        ),
    )
    row["user_speech_end_seconds"] = round(user_end, 6)
    margin = DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS
    for slot in slots:
        slot["candidate_onsets_seconds"] = []
    previous = row.get("assistant_was_speaking", False)
    for o in observations:
        t = o["seconds"]
        if t >= user_end - 1e-6:
            break
        if o.get("speaking") is None:
            row["audio_evidence_missing"] = True
        elif o["speaking"] and not previous:
            choices = [
                s
                for s in slots
                if s["start_seconds"] - margin - 1e-6
                <= t
                < s["end_seconds"] + margin - 1e-6
            ]
            if choices:
                nearest = min(
                    choices,
                    key=lambda s: abs(t - (s["start_seconds"] + s["end_seconds"]) / 2),
                )
                nearest["candidate_onsets_seconds"].append(t)
        previous = o.get("speaking")
    if row.get("audio_evidence_missing"):
        row.update(
            verdict="inconclusive", reason="Assistant activity could not be verified."
        )
    elif not any(s["candidate_onsets_seconds"] for s in slots):
        metrics.update(hit_count=0, hit_rate=0.0)
        row.update(
            verdict="fail",
            reason="No new assistant speech near any delivered backchannel slot.",
        )
