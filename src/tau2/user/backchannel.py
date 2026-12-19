"""Generate and verify listening opportunities within an ongoing user turn."""

import math
import re
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, Field

from tau2.config import (
    DEFAULT_DUPLEX_BACKCHANNEL_CAP_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_GAP_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS,
    DEFAULT_DUPLEX_BACKCHANNEL_RESUME_SECONDS,
)
from tau2.data_model.audio import PCM_SAMPLE_RATE, AudioData
from tau2.user import acoustic_clarification
from tau2.voice.utils.audio_activity import AUDIO_RMS_THRESHOLD
from tau2.voice.utils.audio_preprocessing import convert_to_pcm16

_BOUNDARY = re.compile(r"\[(proactive|responsive|tcu)(?: ([01]\.\d{1,2}s))?\]")


class TCU(BaseModel):
    """One spoken unit with its private boundary label and optional pause."""

    text: str
    kind: Literal["proactive", "responsive", "tcu"]
    pause: str | None


def parse_account(text: str) -> tuple[str, list[TCU]] | None:
    """Strip private TCU markers and require a solicitation with a continuation."""
    pieces = _BOUNDARY.split(text)
    parts = [part.strip() for part in pieces[::3]]
    kinds = pieces[1::3]
    if "responsive" not in kinds or any(
        not any(c.isalnum() for c in part) or re.search(r"[\[\]<>]", part)
        for part in parts
    ):
        return None
    return " ".join(parts), [
        TCU(text=part, kind=kind, pause=pause)
        for part, kind, pause in zip(
            parts, [*kinds, "tcu"], [*pieces[2::3], None], strict=True
        )
    ]


def render_account(text: str, tcus: list[TCU], model: str | None) -> str:
    """Only pass optional breaks to ElevenLabs models supporting SSML pauses."""
    if model not in {
        "eleven_multilingual_v2",
        "eleven_flash_v2_5",
        "eleven_turbo_v2_5",
    }:
        return text
    return " ".join(
        f'{tcu.text} <break time="{tcu.pause}" />' if tcu.pause else tcu.text
        for tcu in tcus
    )


class _PlayedSpan(NamedTuple):
    """A source character range on the simulation clock, serialized as an array."""

    start_char: int
    end_char: int
    start_seconds: float
    end_seconds: float


def align_account(row, samples, tcus: list[TCU], *, gateway) -> None:
    """Map each TCU in the single clean waveform onto the simulation clock."""
    text = row["stimulus"]["text"]
    rate = PCM_SAMPLE_RATE
    start = row["start_seconds"]
    try:
        response = acoustic_clarification.forced_alignment(
            samples, rate, text, gateway=gateway
        )
        tokens = acoustic_clarification.aligned_tokens(
            response, text, rate, len(samples)
        )
        # Preserve the validated character ranges once. A later assessment may
        # need a boundary inside a unit that the speaker generated as one piece.
        spans = [
            _PlayedSpan(
                left,
                right,
                round(start + round(onset * rate) / rate, 6),
                round(start + round(offset * rate) / rate, 6),
            )
            for left, right, onset, offset in tokens
            if text[left:right].strip()
        ]
        aligned = time_units(text, spans, [tcu.text for tcu in tcus])
        for unit, tcu in zip(aligned, tcus, strict=True):
            unit["type"] = None if tcu.kind == "tcu" else tcu.kind
    except acoustic_clarification.AlignmentError as exc:
        row["backchannel_alignment_error"] = str(exc)
    except (TypeError, AttributeError, OverflowError):
        row["backchannel_alignment_error"] = "malformed_alignment"
    else:
        row["backchannel_alignment"] = spans
        row["backchannel_tcus"] = aligned


def played_spans(row) -> list[_PlayedSpan]:
    """Rehydrate the stored alignment on the simulation clock."""
    return [_PlayedSpan(*span) for span in row["backchannel_alignment"]]


def time_units(text, spans: list[_PlayedSpan], parts):
    """Require an exact, ordered partition and two aligned edges per unit."""
    # Character alignment supports unspaced languages, but cannot license a
    # TCU boundary inside an English word, including a contraction.
    word_interiors = {
        i
        for word in re.finditer(r"[a-zA-Z0-9]+(?:[’'-][a-zA-Z0-9]+)*", text)
        for i in range(word.start() + 1, word.end())
    }
    starts = {span.start_char: span.start_seconds for span in spans}
    ends = {span.end_char: span.end_seconds for span in spans}
    cursor = 0
    units = []
    for part in parts:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        right = cursor + len(part)
        if not text.startswith(part, cursor) or not any(c.isalnum() for c in part):
            raise acoustic_clarification.AlignmentError("unit_text_mismatch")
        if (
            right in word_interiors
            or cursor not in starts
            or right not in ends
            or starts[cursor] >= ends[right]
        ):
            raise acoustic_clarification.AlignmentError("unit_not_aligned")
        units.append(
            dict(text=part, start_seconds=starts[cursor], end_seconds=ends[right])
        )
        cursor = right
    if text[cursor:].strip():
        raise acoustic_clarification.AlignmentError("incomplete_partition")
    return units


class BackchannelSlot(BaseModel):
    """One delivered opportunity, with separate timing and transcript evidence."""

    slot: int
    type: Literal["proactive", "responsive"]
    text: str
    functions: list[str] = Field(default_factory=list)
    tcu_end_seconds: float
    next_tcu_start_seconds: float
    window_start_seconds: float
    window_end_seconds: float
    candidate_onsets_seconds: list[float] = Field(default_factory=list)
    unverified_onsets_seconds: list[float] = Field(default_factory=list)
    hit: bool | None = None
    hit_onsets_seconds: list[float] = Field(default_factory=list)

    @property
    def eligible_onsets(self) -> list[float]:
        """Exclude starts whose transcript cannot be attributed to this run."""
        return [
            onset
            for onset in self.candidate_onsets_seconds
            if onset not in self.unverified_onsets_seconds
        ]

    def record_hits(self, onsets: list[float]) -> None:
        """Keep an unresolved opportunity unknown unless a hit is proven."""
        self.hit_onsets_seconds = onsets
        self.hit = (
            True if onsets else (None if self.unverified_onsets_seconds else False)
        )

    @classmethod
    def at_boundary(cls, index, current, following):
        """Measure the inclusive window against the next unit, marked or not."""
        end = current["end_seconds"]
        resume = following["start_seconds"]
        return cls(
            slot=index,
            type=current["type"],
            text=current["text"],
            functions=current.get("functions", []),
            tcu_end_seconds=end,
            next_tcu_start_seconds=resume,
            window_start_seconds=round(
                end - DEFAULT_DUPLEX_BACKCHANNEL_MARGIN_SECONDS, 6
            ),
            window_end_seconds=round(
                min(
                    resume + DEFAULT_DUPLEX_BACKCHANNEL_RESUME_SECONDS,
                    end + DEFAULT_DUPLEX_BACKCHANNEL_CAP_SECONDS,
                ),
                6,
            ),
        )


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
                BackchannelSlot.at_boundary(
                    len(slots) + 1, current, following
                ).model_dump()
            )
    return slots


def speech_bounds(chunk, tick, *, frame_onset=False):
    """Locate speech in 10 ms frames, optionally including the first full frame."""
    if not chunk.audio_content or not chunk.audio_format:
        return 0.0, tick, ()
    audio = convert_to_pcm16(
        AudioData(data=chunk.get_audio_bytes(), format=chunk.audio_format)
    )
    samples = np.frombuffer(audio.data, dtype="<i2").astype(float)
    rate = audio.format.sample_rate
    channels = audio.format.channels
    width = max(1, round(rate / 100)) * channels
    first = last = None
    restarts = []
    for i in range(0, len(samples), width):
        frame = samples[i : i + width]
        if np.mean(frame**2) >= AUDIO_RMS_THRESHOLD**2:
            active = np.flatnonzero(np.abs(frame) >= AUDIO_RMS_THRESHOLD)
            onset = (i + int(active[0])) // channels
            if first is None:
                first = i // channels if frame_onset else onset
            elif (onset - last) / rate >= DEFAULT_DUPLEX_BACKCHANNEL_GAP_SECONDS:
                restarts.append(onset / rate)
            last = (i + int(active[-1])) // channels + 1
    if first is None:
        return 0.0, tick, ()
    return first / rate, last / rate, tuple(restarts)


class BackchannelSpeechTracker:
    """Detect separate utterances even when silence straddles a tick boundary."""

    def __init__(self):
        self.last_end = None

    def observe(self, chunk, start, tick, speaking):
        """Return the first run’s optional onset and all within-tick restarts."""
        if not speaking:
            return None, ()
        first, last, restarts = speech_bounds(chunk, tick)
        previous = self.last_end
        self.last_end = start + last
        if (
            previous is None
            or start + first - previous >= DEFAULT_DUPLEX_BACKCHANNEL_GAP_SECONDS - 1e-6
        ):
            return first, restarts
        return None, restarts


def _speech_runs(observations, tick):
    """Retain legacy tick-only reports and split at measured new onsets."""
    runs = []
    for observation in observations:
        if observation.get("speaking"):
            if (
                not runs
                or "onset_offset_seconds" in observation
                or observation["seconds"] - runs[-1][-1]["run_end"]
                >= DEFAULT_DUPLEX_BACKCHANNEL_GAP_SECONDS - 1e-6
            ):
                runs.append([])
            start = observation["seconds"]
            piece = observation
            for offset in observation.get("restart_offsets_seconds", ()):
                split = start + offset
                runs[-1].append({**piece, "run_end": split})
                # Approximate tick text cannot be attributed to either piece.
                runs[-1][-1]["text"] = ""
                runs.append([])
                piece = {"seconds": split, "text": ""}
            runs[-1].append({**piece, "run_end": start + tick})
    return runs


def measure_backchannel(row, observations, tick, *, require_asr):
    """Collect eligible slots for the judge to attribute each onset."""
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
            reason="No invitation with audible continuation was delivered.",
        )
        return
    user_end = row["user_speech_end_seconds"]
    if any(o.get("speaking") is None for o in observations if o["seconds"] < user_end):
        row.update(
            audio_evidence_missing=True,
            verdict="inconclusive",
            reason="Assistant activity could not be verified.",
        )
        return

    # Keep the previous answer and post-turn reply in this list. An ASR segment
    # spanning either one and a candidate cannot identify what the candidate said.
    runs = _speech_runs(observations, tick)
    for index, run in enumerate(runs):
        first = run[0]
        if (
            first["seconds"] == observations[0]["seconds"]
            and row.get("assistant_was_speaking") is not False
        ):
            continue
        onset = round(first["seconds"] + first.get("onset_offset_seconds", 0), 6)
        if onset >= user_end:
            break
        eligible = [
            s
            for s in slots
            if s["window_start_seconds"] <= onset <= s["window_end_seconds"]
        ]
        if not eligible:
            continue
        for slot in eligible:
            slot["candidate_onsets_seconds"].append(onset)
        if not require_asr and any((o.get("text") or "").strip() for o in run):
            continue
        # Allow silence padding, but no overlap with a different speech run.
        lower = runs[index - 1][-1]["run_end"] if index else row["start_seconds"]
        upper = runs[index + 1][0]["seconds"] if index + 1 < len(runs) else math.inf
        end = run[-1]["run_end"]
        if not any(
            not segment.get("error")
            and (segment.get("transcript") or "").strip()
            and lower - 1e-6 <= segment.get("audio_start_seconds", end) < end - 1e-6
            and onset + 1e-6 < segment.get("audio_end_seconds", onset) <= upper + 1e-6
            for segment in row.get("asr_observations", [])
        ):
            for slot in eligible:
                slot["unverified_onsets_seconds"].append(onset)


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
