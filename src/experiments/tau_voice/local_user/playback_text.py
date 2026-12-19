"""Provider text stays on the transport side until the playout cursor advances."""

from dataclasses import dataclass, field

from tau2.voice.utils.transcript_utils import get_proportional_text


@dataclass
class PlaybackText:
    """Normalized deltas, optionally carrying item-relative word end times."""

    chunks: list[tuple[str, float | None]] = field(default_factory=list)
    done: str = ""
    visible: str = ""
    last_sample: int = 0

    def append(self, text, end_ms=None):
        if not text:
            return
        if end_ms is not None and (
            not isinstance(end_ms, (int, float)) or not 0 <= end_ms < float("inf")
        ):
            raise ValueError("Invalid transcript time")
        self.chunks.append((text, end_ms))

    @property
    def kind(self):
        if any(end is not None for _, end in self.chunks):
            return "timestamped"
        return "proportional" if self.chunks else "final_only"

    def release(self, played, buffered, complete):
        """Never advance during underruns. Untimed deltas are estimates, not word alignment."""
        if played <= self.last_sample:
            return self.visible
        self.last_sample = played
        if self.kind == "timestamped":
            prefix = []
            for text, end in self.chunks:
                if end is None or end * 16 > played:
                    break
                prefix.append(text)
            self.visible = "".join(prefix)
        elif self.chunks:
            raw = "".join(t for t, _ in self.chunks)
            # Do not expose the entire known text on a streaming buffer underrun.
            total = played + buffered
            if not complete:
                total = max(total, played + 320)
            _, pos = get_proportional_text(raw, total, played, len(self.visible))
            if not complete:
                pos = min(pos, len(raw) - 1)
            self.visible = raw[:pos]
        return self.visible

    def final(self, normal):
        if not normal or self.kind == "timestamped":
            return self.visible
        return self.done or "".join(t for t, _ in self.chunks)
