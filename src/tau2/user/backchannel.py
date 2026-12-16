"""Generate and verify listening opportunities within an ongoing user turn."""

import math
import re

from tau2.config import (
    DEFAULT_DUPLEX_BACKCHANNEL_CAP_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_RESUME_SECONDS,
)
from tau2.data_model.audio import PCM_SAMPLE_RATE
from tau2.user import acoustic_clarification

_BOUNDARY = re.compile(r"\[(proactive|responsive|tcu)(?: ([01]\.\d{1,2}s))?\]")


def parse_account(text):
    """Strip private TCU markers and require a solicitation with a continuation."""
    pieces = _BOUNDARY.split(text)
    parts = [part.strip() for part in pieces[::3]]
    kinds = pieces[1::3]
    if "responsive" not in kinds or any(
        not any(c.isalnum() for c in part) or re.search(r"[\[\]<>]", part)
        for part in parts
    ):
        return None
    return " ".join(parts), list(zip(parts, [*kinds, "tcu"], [*pieces[2::3], None]))


def render_account(text, tcus, model):
    """Only pass optional breaks to ElevenLabs models supporting SSML pauses."""
    if model not in {
        "eleven_multilingual_v2",
        "eleven_flash_v2_5",
        "eleven_turbo_v2_5",
    }:
        return text
    return " ".join(
        f'{part} <break time="{pause}" />' if pause else part for part, _, pause in tcus
    )


def align_account(row, samples, tcus, *, gateway):
    """Map each TCU in the single clean waveform onto the simulation clock."""
    text = row["stimulus"]["text"]
    rate = PCM_SAMPLE_RATE
    start = row["start_seconds"]
    cursor = 0
    aligned = []
    try:
        response = acoustic_clarification.forced_alignment(
            samples, rate, text, gateway=gateway
        )
        for part, kind, _ in tcus:
            span = acoustic_clarification.KeywordAnnotation(
                text=part, start_char=cursor, end_char=cursor + len(part)
            )
            first, last = acoustic_clarification.aligned_samples(
                response, text, span, rate, len(samples)
            )
            aligned.append(
                {
                    "text": part,
                    "type": None if kind == "tcu" else kind,
                    "start_seconds": round(start + first / rate, 6),
                    "end_seconds": round(start + last / rate, 6),
                }
            )
            cursor += len(part) + 1
    except acoustic_clarification.AlignmentError as exc:
        row["backchannel_alignment_error"] = str(exc)
    except (TypeError, AttributeError, OverflowError):
        row["backchannel_alignment_error"] = "malformed_alignment"
    else:
        row["backchannel_tcus"] = aligned


def delivered_slots(row, tick):
    """Count only completed marks followed by audible continuation in played PCM."""
    tcus = row.get("backchannel_tcus")
    played = row.get("backchannel_played_until_seconds")
    if tcus is None or played is None:
        row["backchannel_evidence_missing"] = True
        return []
    if not tcus:
        return []
    start = row["start_seconds"]
    stop = min(row["end_seconds"], played)
    activity = {
        round((o["seconds"] - start) / tick): o.get("user_speaking")
        for o in row["observations"]
        if start - 1e-6 <= o["seconds"] < stop - 1e-6
    }
    if any(
        activity.get(i) is None for i in range(math.ceil((stop - start - 1e-6) / tick))
    ):
        row["backchannel_evidence_missing"] = True
        return []

    def audible(tcu):
        return any(
            speaking
            and start + i * tick < tcu["end_seconds"] - 1e-6
            and start + (i + 1) * tick > tcu["start_seconds"] + 1e-6
            for i, speaking in activity.items()
        )

    row["user_speech_end_seconds"] = min(
        stop,
        max(
            (
                tcu["end_seconds"]
                for tcu in tcus
                if tcu["start_seconds"] < stop - 1e-6 and audible(tcu)
            ),
            default=start,
        ),
    )
    slots = []
    for current, following in zip(tcus, tcus[1:]):
        if (
            current["type"] is not None
            and following["start_seconds"] < stop - 1e-6
            and audible(current)
            and audible(following)
        ):
            slots.append(
                {
                    "slot": len(slots) + 1,
                    "type": current["type"],
                    "text": current["text"],
                    "tcu_end_seconds": current["end_seconds"],
                    "next_tcu_start_seconds": following["start_seconds"],
                }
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
