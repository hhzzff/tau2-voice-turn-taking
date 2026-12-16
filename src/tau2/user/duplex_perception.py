"""Observe only assistant audio already delivered to the user simulator."""

import json
import re
import time
import wave
from pathlib import Path

from tau2.config import DEFAULT_DUPLEX_TRANSCRIPTION_MODEL
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.voice import TranscriptionConfig, TranscriptionModel
from tau2.voice.transcription.transcribe import transcribe_audio
from tau2.voice.utils.audio_activity import is_audible_chunk
from tau2.voice.utils.audio_preprocessing import convert_to_pcm16, resample_audio

# A partial amount such as $9 is not evidence of the $9,500 in a transcript.
_WORD = re.compile(
    r"(?:[+−-]\s*[$€£¥]?|[$€£¥][+−-]?)?\d+(?:[.,:]\d+)*%?(?![^\W\u3400-\u9fff])"
    r"|[\u3400-\u9fff]|[$€£¥]?[^\W\u3400-\u9fff]+%?"
)


_SMALL_NUMBERS = {
    word: str(i)
    for i, word in enumerate(
        "zero one two three four five six seven eight nine ten".split()
    )
}


def _normalized_word(word: str) -> str:
    folded = word.casefold()
    return _SMALL_NUMBERS.get(folded, folded)


def _aligned_prefix(native: str, asr: str) -> tuple[str, str]:
    """Match complete words while preserving spelling and punctuation."""
    words = list(_WORD.finditer(native))
    heard = _WORD.findall(asr)
    if not heard:
        return "", "missing_evidence"
    if not words:
        return asr, "ok"
    count = 0
    for token, hypothesis in zip(words, heard):
        if _normalized_word(token.group()) != _normalized_word(hypothesis):
            break
        count += 1
    if not count:
        return "", "alignment_uncertain"
    end = words[count].start() if count < len(words) else len(native)
    status = "ok" if count == len(heard) else "alignment_uncertain"
    return native[:end].rstrip(" \t\n+−-$€£¥"), status


def played_dialogue(user_history, snapshots):
    """Merge user turns with the latest successfully heard audio per segment."""
    users = [dict(entry) for entry in user_history if entry["role"] == "user"]
    heard = [
        {
            "role": "assistant",
            "seconds": item["audio_start_seconds"],
            "audio_end_seconds": item["audio_end_seconds"],
            "text": item["transcript"],
            "text_source": "asr_of_played_audio",
            "segment_id": item["segment_id"],
        }
        for item in snapshots
        if item.get("transcript")
    ]
    return sorted(users + heard, key=lambda entry: entry.get("seconds", 0))[-60:]


def retains_words(text: str, prefix: str) -> bool:
    """Reject a revision that extends the last word or amount in the prefix."""
    return text.startswith(prefix) and not any(
        token.start() < len(prefix) < token.end() for token in _WORD.finditer(text)
    )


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
        anomaly_detection: bool = False,
    ):
        self.config = config or TranscriptionConfig(
            model=model,
            language="zh" if language == "Chinese" else "en",
        )
        self.segments = []
        self.snapshots = []
        self._pending_text = {}
        self.anomaly_detection = anomaly_detection
        self._changed_segments = set()
        self.current = None

    @property
    def has_new_evidence(self) -> bool:
        """Whether any played segment changed since the last aligned history."""
        return bool(self._changed_segments)

    def failed_snapshot(self, now):
        """Return the failed recognition at this checkpoint, if recorded."""
        if self.snapshots:
            last = self.snapshots[-1]
            if last["decision_seconds"] == now and last["error"]:
                return last
        return None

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
        user_unfinished=False,
        new_segment: bool = False,
        restart_offsets_seconds=(),
    ):
        """Append this delivered audio chunk, including quiet speech frames."""
        if chunk is None:
            return
        raw = (chunk.raw_data or {}) if self.anomaly_detection else {}
        # Open workers can replace the canceled audio in this same tick.
        if raw.get("pending_playback_cancelled"):
            self.current = None
            self._pending_text.clear()
        if new_segment:
            self.current = None
        self._append_runs(
            chunk, start_seconds, user_unfinished, restart_offsets_seconds
        )
        # A truncated final frame can still contain played audio from the old turn.
        if raw.get("was_truncated") and not raw.get("pending_playback_cancelled"):
            self.current = None
            self._pending_text.clear()

    def _append_runs(self, chunk, start_seconds, user_unfinished, restarts):
        """Split separate backchannel utterances even within one playback tick."""
        if not restarts:
            self._append(chunk, start_seconds, user_unfinished)
            return
        audio = chunk.get_audio_bytes()
        fmt = chunk.audio_format
        width = fmt.sample_width * fmt.channels
        cuts = [round(offset * fmt.sample_rate) * width for offset in restarts]
        left = 0
        for right in [*cuts, len(audio)]:
            if right <= left:
                continue
            if left:
                self.current = None
            # Tick text cannot be assigned to either side of an acoustic cut.
            part = chunk.model_copy(
                update={
                    "audio_content": audio_bytes_to_string(audio[left:right]),
                    "content": "",
                }
            )
            self._append(
                part, start_seconds + left / fmt.bytes_per_second, user_unfinished
            )
            left = right

    def _append(self, chunk, start_seconds, user_unfinished):
        """Associate transcript deltas and played frames with their original onset."""
        ids = tuple(chunk.utterance_ids or [])
        same = self.current is not None and self.current["utterance_ids"] == ids
        # Transcript deltas can precede playback. Do not attach the unnumbered
        # text-only initial greeting to the first audible assistant reply.
        if ids:
            self._pending_text.pop((), None)
        greeting = not ids and chunk.chunk_id == 0 and not chunk.is_audio
        if self.anomaly_detection and chunk.content and not greeting:
            if same:
                self.current["native_text"] += chunk.content
                if self.current["audible_bytes"]:
                    self._changed_segments.add(self.current["segment_id"])
            else:
                self._pending_text[ids] = (
                    self._pending_text.get(ids, "") + chunk.content
                )
        if not chunk.audio_content or chunk.audio_format is None:
            return
        # An idle padded tick has no item, text or energy. Do not repeatedly
        # transcribe growing trailing silence after an utterance has finished.
        audible = is_audible_chunk(chunk)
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
            self.current = {
                "segment_id": len(self.segments),
                "utterance_ids": ids,
                "seconds": start_seconds,
                "audio": bytearray(),
                "recognized_bytes": 0,
                "native_text": self._pending_text.pop(ids, ""),
                "audible_bytes": 0,
                "text": "",
            }
            self.segments.append(self.current)
        self.current["audio"].extend(audio.data)
        self.current["audio_end_seconds"] = start_seconds + audio.duration
        if audible and self.anomaly_detection:
            self._changed_segments.add(self.current["segment_id"])
            self.current.setdefault(
                "user_was_mid_sentence_at_agent_onset", user_unfinished
            )
            self.current["audible_bytes"] = len(self.current["audio"])
            self.current["audible_end_seconds"] = self.current["audio_end_seconds"]

    def history(
        self, user_history: list, decision_seconds: float, *, through_last_audible=False
    ) -> list:
        """Return user turns and ASR text from the delivered assistant prefixes.

        Recognition failure blocks this decision. Falling back to proportional
        text would silently reintroduce the same perception error.
        """
        heard = []
        for segment in self.segments:
            # Keep internal pauses for timing. A silent tail must not move an
            # anomaly checkpoint forward or solicit a fresh ASR hypothesis.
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
            if size != segment["recognized_bytes"]:
                data = bytes(memoryview(segment["audio"])[:size])
                started = time.perf_counter()
                result = transcribe_audio(
                    AudioData(data=data, format=self.audio_format), self.config
                )
                row = {
                    "segment_id": segment["segment_id"],
                    "decision_seconds": decision_seconds,
                    "audio_start_seconds": segment["seconds"],
                    "audio_end_seconds": end_seconds,
                    "audio_bytes": len(data),
                    "audio_file": f"heard_audio/assistant_{segment['segment_id']:03d}.wav",
                    "model": self.config.model,
                    "transcript": result.transcript,
                    "error": result.error,
                    "generation_time_seconds": time.perf_counter() - started,
                }
                self.snapshots.append(row)
                if result.error:
                    raise RuntimeError("Played assistant audio transcription failed")
                segment["recognized_bytes"] = len(data)
                segment["text"] = result.transcript
                segment["snapshot"] = row
            if not through_last_audible:
                heard.append(segment["snapshot"])
                continue
            heard.append(
                {
                    "role": "assistant",
                    "seconds": segment["seconds"],
                    "audio_end_seconds": end_seconds,
                    "text": segment["text"],
                    "text_source": "asr_of_played_audio",
                    "segment_id": segment["segment_id"],
                }
            )
        if not through_last_audible:
            return played_dialogue(user_history, heard)
        users = [dict(entry) for entry in user_history if entry["role"] == "user"]
        return sorted(users + heard, key=lambda entry: entry["seconds"])[-60:]

    def aligned_history(self, user_history: list, decision_seconds: float) -> list:
        """Attach evidence for review. Only the aligned text is safe for decisions."""
        history = self.history(
            user_history, decision_seconds, through_last_audible=True
        )
        for row in history:
            if row["role"] != "assistant":
                continue
            segment = self.segments[row["segment_id"]]
            native = segment["native_text"]
            asr = row["text"]
            prefix, status = _aligned_prefix(native, asr)
            row.update(
                new_evidence=row["segment_id"] in self._changed_segments,
                text=prefix,
                status=status,
                asr_text=asr,
                native_text=native,
                text_source="aligned_native"
                if _WORD.search(native)
                else "asr_of_played_audio",
                user_was_mid_sentence_at_agent_onset=segment[
                    "user_was_mid_sentence_at_agent_onset"
                ],
            )
        self._changed_segments.clear()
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
