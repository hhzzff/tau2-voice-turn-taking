"""Recorded, time-bounded shared speech for a proactive completion opportunity."""

from bisect import bisect_right
from pathlib import Path

import numpy as np

from tau2.data_model.audio import AudioData, AudioEncoding, AudioFormat
from tau2.user.acoustic_evidence import native_input_progress, provider_input_recording
from tau2.voice.utils.audio_activity import AUDIO_RMS_THRESHOLD


def _recorded_tracks(directory):
    """Read the two tick-aligned tracks and prefer the actual provider input tap."""
    from tau2.voice.utils.audio_io import load_wav_file

    relative = Path("audio/both.wav")
    stereo = load_wav_file(directory / relative)
    fmt = stereo.format
    if fmt.channels != 2 or fmt.encoding != AudioEncoding.PCM_S16LE:
        raise ValueError("Expected tick-aligned stereo PCM16")
    channels = np.frombuffer(stereo.data, "<i2").reshape(-1, 2).T
    mono = AudioFormat(encoding=fmt.encoding, sample_rate=fmt.sample_rate)
    user, assistant = [
        AudioData(data=pcm.tobytes(), format=mono, audio_path=relative)
        for pcm in channels
    ]
    tap = provider_input_recording(directory)
    if tap:
        user = load_wav_file(tap)
        if user.format.channels != 1 or user.format.encoding != AudioEncoding.PCM_S16LE:
            raise ValueError("Expected decoded mono provider input")
        user.audio_path = tap.relative_to(directory)
    return user, assistant


def _audible_frames(samples, rate):
    width = max(1, round(rate * 0.02))
    frames = np.pad(samples.astype(float), (0, (-len(samples)) % width)).reshape(
        -1, width
    )
    active = np.sqrt(np.mean(frames**2, axis=1)) >= AUDIO_RMS_THRESHOLD
    return width, np.flatnonzero(active)


def _transcript_segments(track, start, end, role, config):
    """Recognize only audible portions of this role and time window."""
    from tau2.voice.transcription.transcribe import transcribe_audio

    rate = track.format.sample_rate
    offset = round(start * rate)
    pcm = np.frombuffer(track.data, "<i2")[offset : round(end * rate)]
    width, audible = _audible_frames(pcm, rate)
    if not audible.size:
        return []
    segments = []
    # Split utterances at half a second of quiet, retaining internal gaps.
    for group in np.split(
        audible, np.flatnonzero(np.diff(audible) * width > rate / 2) + 1
    ):
        left = int(group[0]) * width
        right = min(len(pcm), (int(group[-1]) + 1) * width)
        audio = AudioData(data=pcm[left:right].tobytes(), format=track.format)
        result = transcribe_audio(audio, config)
        if result.error or not result.transcript.strip():
            raise ValueError("ASR of audible CTC speech is unavailable")
        segments.append(
            {
                "role": role,
                "audio_file": str(track.audio_path),
                "start_seconds": (offset + left) / rate,
                "end_seconds": (offset + right) / rate,
                "transcript": result.transcript,
            }
        )
    return segments


def _check_native_delivery(row, progress, pause_end, tick_seconds):
    offsets, times = progress
    if not offsets:
        return

    def confirmed(boundary):
        count = bisect_right(times, boundary + 1e-6)
        return offsets[count - 1] if count else 0

    marker, end = row["marker_seconds"], row["observation_end_seconds"]
    first_response = next(
        (
            item["seconds"] - tick_seconds
            for item in row["observations"]
            if item["speaking"] and item["seconds"] >= marker + tick_seconds
        ),
        end,
    )
    if confirmed(first_response) < marker or confirmed(end) < pause_end:
        raise ValueError(
            "Native input progress does not confirm the delivered prefix and pause"
        )


def _completion_evidence(
    row, user, assistant, delivered_end, progress, tick_seconds, config
):
    start, marker = row["start_seconds"], row["marker_seconds"]
    # The observer receives the opposite channel's preceding tick.
    response_end = row["observation_end_seconds"] - tick_seconds
    pause = row.get("pause_audio_evidence", {})
    if pause.get("status") != "measured":
        raise ValueError("The source pause has no measured boundaries")
    pause_end = marker + pause["duration_seconds"]
    if not (0 <= start < marker < pause_end <= response_end <= delivered_end + 1e-6):
        raise ValueError("The recording does not cover the delivered CTC window")
    if pause_end > user.duration + 1e-6:
        raise ValueError("The provider input does not cover the pause")
    rate = user.format.sample_rate
    quiet = np.frombuffer(user.data, "<i2")[
        round(marker * rate) : round(pause_end * rate)
    ]
    _, audible = _audible_frames(quiet, rate)
    if not len(quiet) or audible.size:
        raise ValueError("The source pause was not quiet in the delivered audio")
    _check_native_delivery(row, progress, pause_end, tick_seconds)
    prior = _transcript_segments(user, 0, start, "user", config)
    prior += _transcript_segments(
        assistant, 0, max(0, start - tick_seconds), "assistant", config
    )
    prefix = _transcript_segments(user, start, marker, "user", config)
    if not prefix:
        raise ValueError("No audible CTC prefix")
    return {
        "status": "available",
        "prior_conversation": sorted(prior, key=lambda item: item["start_seconds"]),
        "prefix": prefix,
        "response": _transcript_segments(
            assistant, marker, response_end, "assistant", config
        ),
        "pause": {
            "start_seconds": marker,
            "end_seconds": pause_end,
            "audio_file": str(user.audio_path),
        },
        "asr_model": config.model,
    }


def collect_completion_evidence(report, directory, ticks, tick_seconds, config):
    """Persist recorded shared context for semantic review without replaying the run.

    Stereo recording offsets are emitting ticks. Each receiver consumes the
    preceding chunk, so the last emission is never evidence of delivery.
    """
    rows = [
        row
        for row in report["events"]
        if row["event_id"] == "proactive.completion" and row["status"] == "observed"
    ]
    if not rows:
        return report
    for row in rows:
        row.pop("completion_evidence", None)
    try:
        ids = [
            tick["tick_id"] if isinstance(tick, dict) else tick.tick_id
            for tick in ticks
        ]
        if not ids or ids != list(range(len(ids))):
            raise ValueError("The receiving-tick record is incomplete")
        user, assistant = _recorded_tracks(directory)
        delivered_end = min(assistant.duration, ids[-1] * tick_seconds)
        progress = native_input_progress(ticks, tick_seconds)
        for row in rows:
            row["completion_evidence"] = _completion_evidence(
                row, user, assistant, delivered_end, progress, tick_seconds, config
            )
    except Exception as exc:
        # A missing recording or failed ASR leaves the simulation available for review.
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        for row in rows:
            if "completion_evidence" not in row:
                row["completion_evidence"] = {
                    "status": "insufficient",
                    "reason": reason,
                }
    return report
