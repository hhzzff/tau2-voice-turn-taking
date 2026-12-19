"""Provider-agnostic tick result classes for discrete-time audio native interaction.

This module provides the core data structures for tick-based full-duplex simulation:
- UtteranceTranscript: Tracks audio/text for proportional distribution
- TickResult: Contains all events and audio for a single tick

These classes are provider-agnostic and used by DiscreteTimeAudioNativeAgent
regardless of the underlying provider (OpenAI, Gemini, etc.).
"""

from itertools import groupby
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from tau2.config import DEFAULT_TELEPHONY_RATE, TELEPHONY_ULAW_SILENCE
from tau2.data_model.message import ToolCall
from tau2.voice.utils.transcript_utils import (
    TRANSCRIPT_WORD,
    get_proportional_text,
    partial_word_length,
)


class UtteranceTranscript(BaseModel):
    """Tracks transcript for one utterance, distributing text proportionally.

    As audio streams in, we track total audio bytes and transcript text.
    When playing back, we distribute transcript proportionally across audio.

    This allows showing text at roughly the same rate as speech, even when
    audio and text arrive at different rates from the API.
    """

    model_config = ConfigDict(frozen=False)

    item_id: str
    audio_bytes_received: int = 0
    transcript_received: str = ""
    audio_bytes_played: int = 0
    transcript_chars_shown: int = 0
    _late_text_pending: bool = False

    def add_audio(self, num_bytes: int) -> None:
        """Track audio bytes received for this utterance."""
        self.audio_bytes_received += num_bytes

    def add_transcript(self, text: str) -> None:
        """Track transcript text received for this utterance."""
        self.transcript_received += text
        if text and self.audio_bytes_played:
            self._late_text_pending = True

    def take_late_transcript(self) -> str:
        """Expose a delayed snapshot without advancing the ordinary text cursor."""
        # A canceled item's received byte count includes discarded audio.
        # Perception can still use the snapshot to invalidate a conflicting ASR.
        if not self._late_text_pending:
            return ""
        self._late_text_pending = False
        return self.transcript_received

    @property
    def incomplete_chars(self) -> int:
        """Count trailing characters awaiting the first or next complete word."""
        shown = self.transcript_chars_shown
        # A prefix of just spaces or punctuation can precede known wording.
        # Withhold that prefix without sending future text to the simulator.
        first = TRANSCRIPT_WORD.search(self.transcript_received)
        if first and shown <= first.start():
            return shown
        return partial_word_length(self.transcript_received, shown)

    def get_transcript_for_audio(self, audio_bytes_to_play: int) -> str:
        """Get proportional transcript text for this audio chunk."""
        self.audio_bytes_played += audio_bytes_to_play
        self._late_text_pending = False

        if self.audio_bytes_received == 0 or not self.transcript_received:
            return ""

        text, self.transcript_chars_shown = get_proportional_text(
            transcript=self.transcript_received,
            total_duration=self.audio_bytes_received,
            audio_played=self.audio_bytes_played,
            start_char=self.transcript_chars_shown,
        )
        return text


class TranscriptSpan(BaseModel):
    """An uninterrupted run of audio from one item in a mixed playback tick."""

    item_id: str | None
    audio_bytes: int
    text: str
    incomplete_chars: int


class TickResult(BaseModel):
    """Events and audio collected during a single tick.

    This class is provider-agnostic and tracks both RAW and PADDED audio:

    RAW AUDIO (actual audio received from API):
        - agent_audio_chunks: Raw chunks with item IDs
        - agent_audio_data: Property that joins raw chunks
        - agent_audio_bytes: Property for raw byte count

    PADDED AUDIO (for simulation playback):
        - get_played_agent_audio(): Returns exactly bytes_per_tick bytes,
          padded with silence if needed

    Use raw audio to detect if agent actually spoke (agent_audio_bytes > 0).
    Use padded audio for time-aligned simulation output.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # --- Tick identification ---
    tick_number: int = Field(description="1-indexed tick number")

    # --- User audio sent this tick ---
    audio_sent_bytes: int = Field(description="Bytes of user audio sent this tick")
    audio_sent_duration_ms: float = Field(
        description="Duration of user audio sent (ms)"
    )
    user_audio_data: bytes = Field(
        default=b"",
        description="Raw user audio bytes sent this tick",
        exclude=True,  # Exclude from serialization due to large size
    )

    # --- Events received this tick ---
    # Provider-agnostic: stores raw events from any provider
    events: List[Any] = Field(
        default_factory=list,
        description="All API events received during this tick (provider-specific types)",
        exclude=True,  # Exclude from serialization (may contain bytes)
    )

    # --- VAD events (provider-agnostic) ---
    # Normalized VAD event types detected this tick:
    #   - "speech_started": User started speaking (OpenAI/xAI/Nova)
    #   - "speech_stopped": User stopped speaking (OpenAI/xAI/Nova)
    #   - "interrupted": User interrupted agent (Gemini)
    vad_events: List[str] = Field(
        default_factory=list,
        description="VAD event types this tick: 'speech_started', 'speech_stopped', 'interrupted'",
    )

    # --- Tool calls extracted this tick ---
    # Provider-agnostic: adapters populate this from their specific event types
    tool_calls: List[ToolCall] = Field(
        default_factory=list,
        description="Tool calls detected during this tick",
    )

    # --- Raw agent audio (unpadded) ---
    # These store the actual audio received from the API, without padding.
    # Use these to detect if agent actually spoke.
    agent_audio_chunks: List[Tuple[bytes, Optional[str]]] = Field(
        default_factory=list,
        description="Raw audio chunks from agent: (data, item_id)",
        exclude=True,
        # Exclude from serialization due to large size
    )

    # --- Transcript ---
    proportional_transcript: str = Field(
        default="",
        description="Transcript text proportional to audio played this tick",
    )

    incomplete_transcript_chars: int = Field(
        default=0,
        ge=0,
        description="Trailing characters pending a complete native word or amount",
    )

    transcript_spans: list[TranscriptSpan] = Field(default_factory=list)
    late_transcripts: dict[str, str] = Field(
        default_factory=dict,
        description="Native snapshots received after playback, keyed by audio item",
    )

    # --- Interruption tracking ---
    was_truncated: bool = Field(
        default=False, description="True if agent was interrupted this tick"
    )
    pending_playback_cancelled: bool = Field(
        default=False,
        description="Audio queued before interruption was already removed",
    )
    truncated_audio_bytes: int = Field(
        default=0, description="Bytes of agent audio discarded due to interruption"
    )
    skip_item_id: Optional[str] = Field(
        default=None,
        exclude=True,
        description="Item ID to skip audio from after truncation",
    )

    # --- Tick-based interruption info (for accurate timing) ---
    interruption_audio_start_ms: Optional[int] = Field(
        default=None,
        description="Position in cumulative user audio buffer where interruption was detected",
    )
    cumulative_user_audio_at_tick_start_ms: int = Field(
        default=0,
        description="Cumulative user audio sent to API before this tick started (ms)",
    )
    bytes_per_tick: int = Field(
        default=0,
        description="Expected audio bytes per tick. Required for get_played_agent_audio()",
    )
    bytes_per_second: int = Field(
        default=DEFAULT_TELEPHONY_RATE,
        description="Audio bytes per second (sample_rate * bytes_per_sample). "
        "Used for duration calculations. Default is 8000 (8kHz μ-law).",
    )

    serializable_events: List[dict] = Field(default_factory=list)
    computation_duration_seconds: float = Field(
        default=0.0, description="Wall-clock duration of tick processing"
    )

    # --- Timing info ---
    tick_sim_duration_ms: float = Field(
        default=0.0, description="Simulated audio duration for this tick (ms)"
    )

    # --- Silence byte for padding (provider/format-specific) ---
    silence_byte: bytes = Field(
        default=TELEPHONY_ULAW_SILENCE,
        description="Silence byte value for audio padding. Default is μ-law silence.",
        exclude=True,
    )

    # =========================================================================
    # RAW AUDIO PROPERTIES (unpadded - use for speech detection)
    # =========================================================================

    @property
    def has_provider_activity(self) -> bool:
        """True if any non-timeout events were received this tick.

        Use this to detect provider stalls - if has_provider_activity is False
        for multiple consecutive ticks, the provider may be unresponsive.

        This works across all providers by checking for events with type != "timeout".
        Timeout events are synthetic events indicating no API events arrived during
        the tick's collection window.
        """
        for event in self.events:
            # Check both 'type' and 'event_type' for cross-provider compatibility
            # (most providers use 'type', but Nova uses 'event_type')
            event_type = getattr(event, "type", None) or getattr(
                event, "event_type", None
            )
            if event_type and event_type != "timeout":
                return True
        return False

    def set_proportional_transcript(
        self,
        transcripts: dict[str, UtteranceTranscript],
        item_id_map: Optional[dict[str, str]] = None,
    ) -> None:
        """Keep the normal text delta and flag a cut without exposing future text."""
        spans = []
        self.proportional_transcript = get_proportional_transcript(
            self._playback_chunks(), transcripts, item_id_map, spans=spans
        )
        # A cut can leave a single audible item and a silent padded tail.
        self.transcript_spans = spans if len(spans) > 1 or self.was_truncated else []
        self.incomplete_transcript_chars = spans[-1].incomplete_chars if spans else 0
        # Transcript events can arrive on idle ticks or alongside another item.
        # Keep these out of the text and IDs of the currently playing audio.
        audio_ids = {v: k for k, v in (item_id_map or {}).items()}
        self.late_transcripts = {
            audio_ids.get(key, key): text
            for key, tracker in transcripts.items()
            if (text := tracker.take_late_transcript())
        }

    @property
    def item_ids(self) -> List[str]:
        """Get unique item_ids that contributed audio to this tick, in order.

        Returns the item_ids (utterance IDs) in the sequence they first appeared,
        with duplicates removed. Multiple audio delta chunks from the same utterance
        will only appear once.
        """
        seen = set()
        result = []
        for _, item_id in self.agent_audio_chunks:
            if item_id and item_id not in seen:
                seen.add(item_id)
                result.append(item_id)
        return result

    @property
    def agent_audio_bytes(self) -> int:
        """Total bytes of raw (unpadded) agent audio received this tick."""
        return sum(len(data) for data, _ in self.agent_audio_chunks)

    @property
    def agent_audio_data(self) -> bytes:
        """Raw (unpadded) agent audio data. Use for speech detection."""
        return b"".join(data for data, _ in self.agent_audio_chunks)

    # =========================================================================
    # PADDED AUDIO METHOD (use for playback/stereo overlay)
    # =========================================================================

    def _playback_chunks(self) -> List[Tuple[bytes, Optional[str]]]:
        """Use the same pre-padding playback boundary for audio and transcript."""
        if not self.was_truncated or self.interruption_audio_start_ms is None:
            return self.agent_audio_chunks
        offset_ms = (
            self.interruption_audio_start_ms
            - self.cumulative_user_audio_at_tick_start_ms
        )
        remaining = min(
            self.bytes_per_tick, max(0, offset_ms) * self.bytes_per_second // 1000
        )
        chunks = []
        for data, item_id in self.agent_audio_chunks:
            if not remaining:
                break
            part = data[:remaining]
            chunks.append((part, item_id))
            remaining -= len(part)
        return chunks

    def get_played_agent_audio(self) -> bytes:
        """Return one full playback tick with silence after the delivered audio."""
        if self.bytes_per_tick <= 0:
            raise ValueError(
                f"bytes_per_tick must be > 0, got {self.bytes_per_tick}. "
                "TickResult must be created with valid bytes_per_tick."
            )
        played = b"".join(data for data, _ in self._playback_chunks())
        if len(played) >= self.bytes_per_tick:
            return played[: self.bytes_per_tick]
        return played + self.silence_byte * (self.bytes_per_tick - len(played))

    def truncate_agent_audio(
        self,
        item_id: Optional[str],
        audio_start_ms: int,
        cumulative_user_audio_at_tick_start_ms: int,
        bytes_per_tick: int,
    ) -> int:
        """Mark truncation point using tick-based timing.

        Args:
            item_id: The item ID to skip future audio from.
            audio_start_ms: Cumulative position in user audio buffer where
                speech was detected.
            cumulative_user_audio_at_tick_start_ms: Cumulative user audio sent
                before this tick started.
            bytes_per_tick: Bytes per tick for calculating played audio.

        Returns:
            Bytes that were received but won't be 'played'.
        """
        self.was_truncated = True
        self.skip_item_id = item_id
        self.interruption_audio_start_ms = audio_start_ms
        self.cumulative_user_audio_at_tick_start_ms = (
            cumulative_user_audio_at_tick_start_ms
        )
        self.bytes_per_tick = bytes_per_tick

        # Calculate how much was received vs how much would have been played
        received = self.agent_audio_bytes
        played_bytes = len(self.get_played_agent_audio())
        discarded = max(0, received - played_bytes)
        self.truncated_audio_bytes = discarded
        return discarded

    def summary(self) -> str:
        """Generate a summary of this tick (timing shown separately after pause)."""
        event_counts: dict[str, int] = {}
        for event in self.events:
            event_type = type(event).__name__
            event_counts[event_type] = event_counts.get(event_type, 0) + 1

        parts = [f"Tick {self.tick_number}"]
        parts.append(
            f"  Sent: {self.audio_sent_bytes} bytes ({self.audio_sent_duration_ms:.0f}ms)"
        )
        parts.append(f"  Events: {len(self.events)}")
        for event_type, count in sorted(event_counts.items()):
            parts.append(f"    - {event_type}: {count}")
        if self.agent_audio_bytes > 0:
            received_ms = (self.agent_audio_bytes / self.bytes_per_second) * 1000
            played_bytes = len(self.get_played_agent_audio())
            played_ms = (played_bytes / self.bytes_per_second) * 1000
            if self.was_truncated:
                parts.append(
                    f"  Agent audio: {played_bytes} bytes ({played_ms:.0f}ms) played, "
                    f"{self.agent_audio_bytes} bytes ({received_ms:.0f}ms) received"
                )
            else:
                parts.append(
                    f"  Agent audio: {self.agent_audio_bytes} bytes ({received_ms:.0f}ms)"
                )
        if self.was_truncated:
            truncated_ms = (self.truncated_audio_bytes / self.bytes_per_second) * 1000
            parts.append(
                f"  ⚡ INTERRUPTED: {self.truncated_audio_bytes} bytes ({truncated_ms:.0f}ms) discarded"
            )
        # Show proportional transcript text for this tick's audio
        if self.proportional_transcript:
            transcript = self.proportional_transcript
            # Truncate long transcripts for display
            if len(transcript) > 100:
                display_text = transcript[:100] + "..."
            else:
                display_text = transcript
            # Show as a nicely formatted quote
            parts.append(f'  📝 Transcript: "{display_text}"')
        # Show tool calls if any
        if self.tool_calls:
            parts.append(f"  🔧 Tool calls: {len(self.tool_calls)}")
            for tc in self.tool_calls:
                parts.append(f"    - {tc.name}({tc.id})")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Shared helper functions used by multiple discrete-time adapters
# ---------------------------------------------------------------------------


def buffer_excess_audio(
    result: TickResult,
    bytes_per_tick: int,
) -> List[Tuple[bytes, Optional[str]]]:
    """Cap *result.agent_audio_chunks* to *bytes_per_tick* bytes.

    Splits the chunk list into a "keep" portion (written back to
    ``result.agent_audio_chunks``) and an "excess" portion that is returned
    for the caller to buffer until the next tick.

    If truncation is pending, the excess is discarded instead
    (byte count added to ``result.truncated_audio_bytes``) and an empty list
    is returned.
    """
    if result.was_truncated and not result.pending_playback_cancelled:
        total_bytes = 0
        keep_chunks: List[Tuple[bytes, Optional[str]]] = []
        discarded_bytes = 0

        for chunk_data, item_id in result.agent_audio_chunks:
            if total_bytes + len(chunk_data) <= bytes_per_tick:
                keep_chunks.append((chunk_data, item_id))
                total_bytes += len(chunk_data)
            else:
                space_left = bytes_per_tick - total_bytes
                if space_left > 0:
                    keep_chunks.append((chunk_data[:space_left], item_id))
                    discarded_bytes += len(chunk_data) - space_left
                else:
                    discarded_bytes += len(chunk_data)
                total_bytes = bytes_per_tick

        result.agent_audio_chunks = keep_chunks
        result.truncated_audio_bytes += discarded_bytes
        return []

    # Normal (non-truncated) case: buffer excess for next tick.
    total_bytes = 0
    keep_chunks: List[Tuple[bytes, Optional[str]]] = []
    buffer_chunks: List[Tuple[bytes, Optional[str]]] = []

    for chunk_data, item_id in result.agent_audio_chunks:
        if total_bytes + len(chunk_data) <= bytes_per_tick:
            keep_chunks.append((chunk_data, item_id))
            total_bytes += len(chunk_data)
        else:
            space_left = bytes_per_tick - total_bytes
            if space_left > 0:
                keep_chunks.append((chunk_data[:space_left], item_id))
                buffer_chunks.append((chunk_data[space_left:], item_id))
            else:
                buffer_chunks.append((chunk_data, item_id))
            total_bytes = bytes_per_tick

    result.agent_audio_chunks = keep_chunks
    return buffer_chunks


def get_proportional_transcript(
    agent_audio_chunks: List[Tuple[bytes, Optional[str]]],
    utterance_transcripts: dict[str, UtteranceTranscript],
    item_id_map: Optional[dict[str, str]] = None,
    *,
    spans: list[TranscriptSpan] | None = None,
) -> str:
    """Compute proportional transcript for the audio chunks played this tick.

    Args:
        agent_audio_chunks: The ``(data, item_id)`` pairs kept for this tick.
        utterance_transcripts: Mapping of item/content IDs to their
            ``UtteranceTranscript`` trackers.
        item_id_map: Optional mapping from the ID carried on audio chunks to
            the ID used as key in *utterance_transcripts*.  Nova needs this
            because it sends text and audio under different content IDs.
        spans: Optional destination for per-item timing and wording in playback order.
    """
    parts: dict[str, str] = {}
    for item, chunks in groupby(agent_audio_chunks, key=lambda chunk: chunk[1]):
        size = sum(len(data) for data, _ in chunks)
        key = item_id_map.get(item, item) if item_id_map else item
        tracker = utterance_transcripts.get(key) if item else None
        text = tracker.get_transcript_for_audio(size) if tracker else ""
        if item:
            # Preserve the legacy message's first-seen item order even if
            # audio from two items is interleaved in this tick.
            parts[item] = parts.get(item, "") + text
        if spans is not None:
            spans.append(
                TranscriptSpan(
                    item_id=item,
                    audio_bytes=size,
                    text=text,
                    incomplete_chars=tracker.incomplete_chars if tracker else 0,
                )
            )
    return " ".join(text for text in parts.values() if text)
