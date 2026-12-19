"""Observe only assistant audio already delivered to the user simulator."""

import json
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import NotRequired, TypedDict

from pydantic import BaseModel

from tau2.config import (
    DEFAULT_DUPLEX_ANOMALY_DETECTION,
    DEFAULT_DUPLEX_HISTORY_LIMIT,
    DEFAULT_DUPLEX_TRANSCRIPTION_MODEL,
)
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.voice import TranscriptionConfig, TranscriptionModel
from tau2.user.backchannel import speech_bounds
from tau2.voice.transcription.transcribe import transcribe_audio
from tau2.voice.utils.audio_activity import is_audible_chunk
from tau2.voice.utils.audio_preprocessing import convert_to_pcm16, resample_audio
from tau2.voice.utils.transcript_utils import TRANSCRIPT_WORD, partial_word_length

_SMALL_NUMBERS = {
    word: str(i)
    for i, word in enumerate(
        "zero one two three four five six seven eight nine ten".split()
    )
}


def _normalized_word(word: str) -> str:
    folded = "".join(word.casefold().split()).replace("’", "'").replace("−", "-")
    return _SMALL_NUMBERS.get(folded, folded)


def _aligned_prefix(native: str, asr: str, incomplete: int = 0) -> tuple[str, str]:
    """Match complete words while preserving spelling and punctuation."""
    if incomplete:
        native = native[:-incomplete]
    words = list(TRANSCRIPT_WORD.finditer(native))
    heard = TRANSCRIPT_WORD.findall(asr)
    if not heard:
        return "", "missing_evidence"
    if not words:
        return ("", "alignment_uncertain") if incomplete else (asr, "ok")
    count = 0
    for token, hypothesis in zip(words, heard):
        if _normalized_word(token.group()) != _normalized_word(hypothesis):
            break
        count += 1
    if not count:
        return "", "alignment_uncertain"
    end = words[count].start() if count < len(words) else len(native)
    status = "ok" if count == len(heard) else "alignment_uncertain"
    return native[:end].rstrip(), status


def bounded_reference(native: str, heard: str) -> str:
    """Allow one interior ASR substitution between anchors, never a future tail."""
    words = list(TRANSCRIPT_WORD.finditer(native))
    heard_words = TRANSCRIPT_WORD.findall(heard)
    end = 0
    substituted = False
    for i, (token, spoken) in enumerate(zip(words, heard_words)):
        a, b = _normalized_word(token.group()), _normalized_word(spoken)
        if a == b:
            end = token.end()
        elif (
            not i
            or substituted
            or not a.isalpha()
            or not b.isalpha()
            or min(len(a), len(b)) < 4
            or len(a) != len(b)
            or sum(x != y for x, y in zip(a, b)) != 1
            or a.endswith("n't")
            or b.endswith("n't")
        ):
            break
        else:
            # A single spelling difference must have another exact anchor after it.
            substituted = True
    return native[:end]


def _dialogue(user_history, snapshots):
    """Interleave user turns and ASR snapshots without losing older revisions."""
    rows = [dict(entry) for entry in user_history if entry["role"] == "user"]
    for snapshot in snapshots:
        row = {
            "role": "assistant",
            "seconds": snapshot["audio_start_seconds"],
            "audio_end_seconds": snapshot["audio_end_seconds"],
            "text": snapshot["transcript"],
            "text_source": "asr_of_played_audio",
            "segment_id": snapshot["segment_id"],
        }
        if snapshot.get("error_type"):
            row.update(
                text="",
                status="asr_failed",
                error_type=snapshot["error_type"],
                asr_text=snapshot["transcript"],
            )
        rows.append(row)
    return sorted(rows, key=lambda entry: entry.get("seconds", 0))


def played_dialogue(user_history, snapshots):
    """Merge user turns with the latest successfully heard audio per segment."""
    heard = (item for item in snapshots if item.get("transcript"))
    return _dialogue(user_history, heard)[-DEFAULT_DUPLEX_HISTORY_LIMIT:]


def retains_words(text: str, prefix: str) -> bool:
    """Reject a revision that extends the last word or amount in the prefix."""
    return text.startswith(prefix) and not partial_word_length(text, len(prefix))


class NativeTranscript(BaseModel):
    """Track proportional deltas separately from a delayed full snapshot."""

    text: str = ""
    incomplete: int = 0
    snapshot: str | None = None
    ambiguous: bool = False
    quiet_start: int | None = None

    def receive_snapshot(self, text: str, *, ambiguous: bool) -> bool:
        """Never replace an attributed delta with an unassignable continuation."""
        if not TRANSCRIPT_WORD.search(text):
            return False
        if ambiguous and (TRANSCRIPT_WORD.search(self.text) or self.snapshot):
            # A canceled suffix can disprove a word boundary, but cannot
            # contribute any new words to the prompt.
            prior = self.snapshot or self.text
            if not text.startswith(prior):
                return False
            cut = partial_word_length(text, len(prior))
            if cut <= self.incomplete:
                return False
            self.incomplete = cut
            return True
        self.incomplete = 0
        self.snapshot = text
        self.ambiguous = ambiguous
        return True

    def mark_split(self, delta: str, *, first: bool) -> None:
        """Keep one copy of an unassignable delta across an acoustic cut."""
        if first:
            self.text += delta
        self.snapshot = self.text or delta
        self.ambiguous = True

    @staticmethod
    def reconcile(
        runs: list["NativeTranscript"], snapshot: str = ""
    ) -> list["NativeTranscript"]:
        """Check every cut on the original item, including late word boundaries.

        The provider counts unfinished characters from the start of the item.
        Even a delta with no new letters can invalidate a word in a prior run.
        A longer snapshot can disprove a cut but never extend audible text.
        """
        full = "".join(run.text for run in runs)
        reference = snapshot if snapshot.startswith(full) else full
        first_word = TRANSCRIPT_WORD.search(reference)
        if not first_word:
            return runs

        end = len(full)
        views = []
        pending_start = end
        for index in reversed(range(len(runs))):
            run = runs[index]
            start = end - len(run.text)
            cut = max(run.incomplete, partial_word_length(reference, end))
            pending_start = min(pending_start, end - cut)
            # A leading fragment, a run with no words and the first text
            # after untranscribed audio all lack a safe word attribution.
            if (
                pending_start < start
                or partial_word_length(reference, start)
                or not TRANSCRIPT_WORD.search(run.text)
                or (index > 0 and start <= first_word.start())
            ):
                view = run.model_copy(
                    update={"snapshot": full or snapshot, "ambiguous": True}
                )
            else:
                view = run.model_copy(
                    update={"snapshot": None, "incomplete": end - pending_start}
                )
            views.append(view)
            end = start
        return views[::-1]

    def append(self, text: str, incomplete: int, *, quiet=False) -> bool:
        """Update the displayed prefix if its wording or known boundary changed."""
        if not text and (not incomplete or incomplete == self.incomplete):
            return False
        if quiet and text and self.quiet_start is None:
            self.quiet_start = len(self.text)
        if self.snapshot and TRANSCRIPT_WORD.search(text):
            self.snapshot = None
            self.ambiguous = False
        self.text += text
        self.incomplete = incomplete
        return True

    @property
    def prefix(self) -> tuple[str, int]:
        """Prefer a more recent snapshot until proportional delivery resumes."""
        native = self.snapshot or self.text
        if self.quiet_start is None:
            return native, self.incomplete
        # Silent proportional progress can disprove a previous word boundary,
        # but cannot confirm a guess from an unchanged ASR recording.
        end = self.quiet_start - partial_word_length(native, self.quiet_start)
        return native, max(self.incomplete, len(native) - end)


class _PlayedSegment(TypedDict):
    """One PCM run with separate playback, audible and ASR boundaries."""

    segment_id: int
    utterance_ids: tuple[str, ...]
    seconds: float
    audio: bytearray
    transcript: NativeTranscript
    aligned_transcript: NotRequired[NativeTranscript]
    recognized_bytes: int
    audible_bytes: int
    audio_end_seconds: NotRequired[float]
    audible_end_seconds: NotRequired[float]
    user_was_mid_sentence_at_agent_onset: NotRequired[bool]
    snapshot: NotRequired[dict]
    cancelled: NotRequired[bool]
    anonymous_overlap: NotRequired[bool]


class PlayedAudioPerception:
    """Transcribe growing played audio prefixes at user decision checkpoints.

    Recognition may revise the last segment, so each snapshot replaces its text
    rather than appending ASR hypotheses. No generated/unplayed audio or model
    transcript is supplied to the recognizer. This synchronous baseline adds
    transcription latency; it is not a low-latency streaming ASR implementation.
    """

    def __init__(
        self,
        language: str,
        model: TranscriptionModel = DEFAULT_DUPLEX_TRANSCRIPTION_MODEL,
        *,
        config: TranscriptionConfig | None = None,
        anomaly_detection: bool = DEFAULT_DUPLEX_ANOMALY_DETECTION,
        prefix_recognizer: Callable[[int, memoryview, bool], str] | None = None,
    ):
        self.prefix_recognizer = prefix_recognizer
        self.config = config or TranscriptionConfig(
            model=model,
            language="zh" if language == "Chinese" else "en",
        )
        self.segments: list[_PlayedSegment] = []
        self.snapshots = []
        self._pending_text = {}
        self._identified_segments: dict[tuple[str, ...], list[_PlayedSegment]] = {}
        self._item_snapshots: dict[tuple[str, ...], str] = {}
        self.anomaly_detection = anomaly_detection or prefix_recognizer is not None
        self._changed_segments = set()
        self.current: _PlayedSegment | None = None

    @property
    def has_new_evidence(self) -> bool:
        """Whether any played segment changed since the last aligned history."""
        return bool(self._changed_segments)

    def _cancel_playback(self):
        """Retire the interrupted item, keeping completed IDs for delayed text."""
        if self.current:
            self.current["cancelled"] = True
        self.current = None
        self._pending_text.clear()

    def start_user_turn(self, *, preserve_utterance=False, assistant_speaking=False):
        """Keep overlapping speech intact for alignment across an interruption."""
        if preserve_utterance and self.current:
            if self.current["utterance_ids"]:
                return
            if assistant_speaking:
                # Without IDs, only continuous playback establishes overlap.
                self.current["anonymous_overlap"] = True
                return
        self.current = None

    def observe(
        self,
        chunk,
        start_seconds: float,
        *,
        new_segment: bool = False,
        restart_offsets_seconds=(),
        user_unfinished_at: Callable[[float], bool] | None = None,
    ):
        """Append this delivered audio chunk, including quiet speech frames."""
        if chunk is None:
            return
        raw = (chunk.raw_data or {}) if self.anomaly_detection else {}
        # Open workers can replace the canceled audio in this same tick.
        if raw.get("pending_playback_cancelled"):
            self._cancel_playback()
        if new_segment:
            self.current = None
        spans = raw.get("transcript_spans")
        if (
            (spans or restart_offsets_seconds)
            and chunk.audio_content
            and chunk.audio_format
        ):
            self._append_runs(
                chunk, start_seconds, user_unfinished_at, spans, restart_offsets_seconds
            )
        else:
            self._append(chunk, start_seconds, user_unfinished_at)
        # A truncated final frame can still contain played audio from the old turn.
        if raw.get("was_truncated") and not raw.get("pending_playback_cancelled"):
            self._cancel_playback()
        for item, text in raw.get("late_transcripts", {}).items():
            self._late_snapshot((item,), text)

    def _append_runs(self, chunk, start_seconds, user_unfinished_at, spans, restarts):
        """Split played audio at both item boundaries and backchannel restarts."""
        audio = chunk.get_audio_bytes()
        fmt = chunk.audio_format
        width = fmt.sample_width * fmt.channels
        cuts = {round(offset * fmt.sample_rate) * width for offset in restarts}
        offset = 0
        for span in spans or [None]:
            end = offset + span["audio_bytes"] if span else len(audio)
            ids = chunk.utterance_ids
            text = chunk.content
            incomplete = (chunk.raw_data or {}).get("incomplete_transcript_chars", 0)
            if span:
                item = span["item_id"]
                ids = [item] if item else None
                text = span["text"]
                incomplete = span["incomplete_chars"]
            inside = sorted(cut for cut in cuts if offset < cut < end)
            for index, right in enumerate([*inside, end]):
                if offset in cuts:
                    self.current = None
                # A native delta spanning an acoustic cut cannot be assigned to
                # either side. Keep the audio for backchannel scoring.
                part = chunk.model_copy(
                    update={
                        "audio_content": audio_bytes_to_string(audio[offset:right]),
                        "utterance_ids": ids,
                        "content": "" if inside else text,
                        "raw_data": {
                            "incomplete_transcript_chars": 0 if inside else incomplete,
                            "proportional_transcript": text,
                        },
                    }
                )
                self._append(
                    part,
                    start_seconds + offset / fmt.bytes_per_second,
                    user_unfinished_at,
                )
                if (
                    inside
                    and (text or incomplete)
                    and self.anomaly_detection
                    and self.current
                ):
                    self.current["transcript"].mark_split(text or "", first=index == 0)
                offset = right

    def _late_snapshot(self, ids, text):
        """Check late wording against all played runs of this item."""
        segments = self._identified_segments.get(ids)
        if not segments or not TRANSCRIPT_WORD.search(text):
            return
        self._item_snapshots[ids] = text
        if len(segments) > 1:
            self._reconcile_item(ids, segments)
            return
        segment = segments[0]
        if segment["audible_bytes"] and segment["transcript"].receive_snapshot(
            text, ambiguous=segment.get("cancelled", False)
        ):
            self._changed_segments.add(segment["segment_id"])

    def _reconcile_item(self, ids, segments):
        """Reassess earlier ASR runs when new text changes their word boundaries."""
        views = NativeTranscript.reconcile(
            [s["transcript"] for s in segments], self._item_snapshots.get(ids, "")
        )
        for segment, view in zip(segments, views, strict=True):
            previous = segment.get("aligned_transcript", segment["transcript"])
            if previous != view and segment["audible_bytes"]:
                self._changed_segments.add(segment["segment_id"])
            segment["aligned_transcript"] = view

    def _observe_text(self, chunk, ids, target, *, audible):
        """Apply late deltas and newly discovered cuts, even without new letters."""
        if not ids and chunk.chunk_id == 0 and not chunk.is_audio:
            return  # The scheduler's unspoken initial greeting.
        text = chunk.content or ""
        incomplete = (chunk.raw_data or {}).get("incomplete_transcript_chars", 0)
        if not text and not incomplete:
            return
        if target is None:
            self._pending_text.setdefault(ids, NativeTranscript()).append(
                text, incomplete
            )
            return
        transcript = target["transcript"]
        quiet = not audible and (
            bool(transcript.text) or "proportional_transcript" in (chunk.raw_data or {})
        )
        if transcript.append(text, incomplete, quiet=quiet) and target["audible_bytes"]:
            self._changed_segments.add(target["segment_id"])

    def _append(self, chunk, start_seconds, user_unfinished_at):
        """Associate transcript deltas and played frames with their original onset."""
        ids = tuple(chunk.utterance_ids or [])
        same = self.current is not None and self.current["utterance_ids"] == ids
        audible = is_audible_chunk(chunk)
        if self.anomaly_detection:
            # Only a stable ID can route a delayed delta to a previous segment.
            target = self.current if same else None
            if ids and not audible and ids in self._identified_segments:
                segments = self._identified_segments[ids]
                target = segments[-1]
                # A quiet frame carries a proportional delta, even when it
                # only revises an earlier cut. Full snapshots arrive separately.
                if target.get("cancelled") and chunk.content:
                    self._late_snapshot(ids, chunk.content)
                    return
            self._observe_text(chunk, ids, target, audible=audible)
            if target is not None and not same:
                return
        if not chunk.audio_content or chunk.audio_format is None:
            return
        # An idle padded tick has no item, text or energy. Do not repeatedly
        # transcribe growing trailing silence after an utterance has finished.
        if not ids and not chunk.content and not audible:
            if same and self.current.get("anonymous_overlap"):
                self.current = None
            return
        audio = resample_audio(
            convert_to_pcm16(
                AudioData(data=chunk.get_audio_bytes(), format=chunk.audio_format)
            ),
            PCM_SAMPLE_RATE,
        )
        if not audio.data:
            return
        if not audio.data.strip(b"\x00") and not same:
            # A text greeting with silent placeholder audio is not heard speech.
            # Preserve zero frames inside an existing utterance for timing.
            return
        if not same:
            # An ID may first appear with audio. Prefer an explicit match over
            # earlier anonymous text and consume that fallback at most once.
            pending = self._pending_text.pop(ids, None)
            anonymous = self._pending_text.pop((), None)
            self.current = {
                "segment_id": len(self.segments),
                "utterance_ids": ids,
                "seconds": start_seconds,
                "audio": bytearray(),
                "recognized_bytes": 0,
                "transcript": pending or anonymous or NativeTranscript(),
                "audible_bytes": 0,
            }
            self.segments.append(self.current)
            if self.anomaly_detection and ids:
                segments = self._identified_segments.setdefault(ids, [])
                if segments and segments[-1].get("cancelled"):
                    self._item_snapshots.pop(ids, None)
                    segments = self._identified_segments[ids] = []
                segments.append(self.current)
        self.current["audio"].extend(audio.data)
        self.current["audio_end_seconds"] = start_seconds + audio.duration
        if audible and self.anomaly_detection:
            self.current["transcript"].quiet_start = None
            self._changed_segments.add(self.current["segment_id"])
            if not self.current["audible_bytes"]:
                first, _, _ = speech_bounds(chunk, audio.duration)
                self.current["user_was_mid_sentence_at_agent_onset"] = bool(
                    user_unfinished_at and user_unfinished_at(start_seconds + first)
                )
            self.current["audible_bytes"] = len(self.current["audio"])
            self.current["audible_end_seconds"] = self.current["audio_end_seconds"]

    def _recognize(self, segment, size, end_seconds, decision_seconds, final=False):
        """Record a snapshot even if transcription raises before returning a result."""
        segment_id = segment["segment_id"]
        data = memoryview(segment["audio"])[:size]
        transcript, error = "", None
        started = time.perf_counter()
        try:
            if self.prefix_recognizer:
                transcript = self.prefix_recognizer(segment_id, data, final)
            else:
                result = transcribe_audio(
                    AudioData(data=bytes(data), format=self.audio_format), self.config
                )
                transcript, error = result.transcript, result.error
        except Exception as exc:
            transcript, error = "", type(exc).__name__
            raise
        finally:
            self.snapshots.append(
                {
                    "segment_id": segment["segment_id"],
                    "decision_seconds": decision_seconds,
                    "audio_start_seconds": segment["seconds"],
                    "audio_end_seconds": end_seconds,
                    "audio_bytes": size,
                    **({"asr_flushed": final} if self.prefix_recognizer else {}),
                    "audio_file": f"heard_audio/assistant_{segment_id:03d}.wav",
                    "model": "x-asr" if self.prefix_recognizer else self.config.model,
                    "transcript": transcript,
                    "error": error,
                    "generation_time_seconds": time.perf_counter() - started,
                }
            )
        if error:
            raise RuntimeError("Played assistant audio transcription failed")
        segment["recognized_bytes"] = size
        segment["snapshot"] = self.snapshots[-1]

    def history(
        self, user_history: list, decision_seconds: float, *, through_last_audible=False
    ) -> list:
        """Return played prefixes. Only aligned observations isolate ASR failures."""
        heard = []
        for segment in self.segments:
            # Exclude trailing silence from observation timing and ASR requests.
            size = (
                segment["audible_bytes"]
                if through_last_audible
                else len(segment["audio"])
            )
            if not size:
                continue
            end_seconds = segment[
                "audible_end_seconds" if through_last_audible else "audio_end_seconds"
            ]
            try:
                final = bool(self.prefix_recognizer) and (
                    segment is not self.current
                    or decision_seconds - end_seconds >= 0.64
                )
                if size != segment["recognized_bytes"] or (
                    final and not segment.get("snapshot", {}).get("asr_flushed")
                ):
                    self._recognize(segment, size, end_seconds, decision_seconds, final)
                heard.append(segment["snapshot"])
            except Exception as exc:
                if not through_last_audible:
                    raise
                # Never use stale text from a shorter prefix after a failure.
                heard.append({**self.snapshots[-1], "error_type": type(exc).__name__})
        if not through_last_audible:
            dialogue = played_dialogue(user_history, heard)
            if self.prefix_recognizer:
                self.add_references(dialogue)
            return dialogue
        # A recent transcript update can belong to an older segment. Select
        # its bounded context only after locating that segment.
        return _dialogue(user_history, heard)

    def add_references(self, dialogue):
        """Offer native spelling only up to a matched token in the played ASR."""
        for row in dialogue:
            if row["role"] != "assistant":
                continue
            segment = self.segments[row["segment_id"]]
            transcript = segment.get("aligned_transcript", segment["transcript"])
            native, incomplete = transcript.prefix
            if transcript.ambiguous or segment.get("cancelled"):
                continue
            if incomplete:
                native = native[:-incomplete]
            ref = bounded_reference(native, row["text"])
            if ref:
                row["text_reference"] = ref

    def aligned_history(self, user_history: list, decision_seconds: float) -> list:
        """Keep failed segments pending without discarding their successful peers."""
        for ids, segments in self._identified_segments.items():
            if len(segments) > 1:
                self._reconcile_item(ids, segments)
        history = self.history(
            user_history, decision_seconds, through_last_audible=True
        )
        retry = set()
        for row in history:
            if row["role"] != "assistant":
                continue
            segment = self.segments[row["segment_id"]]
            transcript = segment.get("aligned_transcript", segment["transcript"])
            native, incomplete = transcript.prefix
            row.update(
                new_evidence=row["segment_id"] in self._changed_segments,
                native_text=native,
                text_source="aligned_native"
                if TRANSCRIPT_WORD.search(native) or incomplete
                else "asr_of_played_audio",
                user_was_mid_sentence_at_agent_onset=segment[
                    "user_was_mid_sentence_at_agent_onset"
                ],
            )
            if row.get("status") == "asr_failed":
                retry.add(row["segment_id"])
                continue
            asr = row["text"]
            if transcript.ambiguous:
                prefix, status = "", "alignment_uncertain"
            else:
                prefix, status = _aligned_prefix(native, asr, incomplete)
            row.update(text=prefix, status=status, asr_text=asr)
        self._changed_segments = retry
        return history

    @property
    def audio_format(self) -> AudioFormat:
        """The stored mono PCM format used by every perception snapshot."""
        return AudioFormat(
            encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE
        )

    def save(self, output_dir: Path):
        """Save recognition results and audio for reproducing each prefix."""
        audio_dir = output_dir / "heard_audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        for segment in self.segments:
            # Both simulator.stop() and the runner's finally block save reports.
            # These files belong to this perception instance and may grow between
            # checkpoints; replace them atomically instead of failing on reuse.
            target = audio_dir / f"assistant_{segment['segment_id']:03d}.wav"
            pending = target.with_suffix(".pending.wav")
            with wave.open(str(pending), "wb") as audio:
                audio.setnchannels(self.audio_format.channels)
                audio.setsampwidth(self.audio_format.sample_width)
                audio.setframerate(self.audio_format.sample_rate)
                audio.writeframes(bytes(segment["audio"]))
            pending.replace(target)
        (output_dir / "perception.json").write_text(
            json.dumps(
                {
                    "source": "asr_of_played_audio",
                    "note": "Each snapshot uses only the first audio_bytes of its audio_file. Recognition text can be revised. This is checkpoint ASR, not word alignment.",
                    "snapshots": self.snapshots,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
