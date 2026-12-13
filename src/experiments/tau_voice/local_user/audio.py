"""PCM measurements shared by the local user and driver."""

from __future__ import annotations

import numpy as np
import soxr

from tau2.config import DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE, DEFAULT_PCM_SAMPLE_RATE
from tau2.voice.audio_native.audio_converter import StreamingPCM16Converter


class StreamingPCMConverter(StreamingPCM16Converter):
    """Use the shared PCM input converter and anti-alias native audio before X-ASR."""

    def __init__(self):
        super().__init__(
            DEFAULT_PCM_SAMPLE_RATE,
            DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
            DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
        )

    def reset(self):
        """Reset input phase and begin a fresh output utterance."""
        super().reset()
        self.output_stream = soxr.ResampleStream(
            self.output_sample_rate, self.sample_rate, 1, dtype="float32", quality="LQ"
        )
        self.output_finished = False

    def convert_output(self, pcm: bytes = b"", *, final: bool = False) -> bytes:
        """Downsample PCM16 and flush delayed samples once at the utterance end."""
        if len(pcm) % 2 or self.output_finished:
            raise ValueError("Unaligned PCM16 or output already finalized")
        out = self.output_stream.resample_chunk(
            np.frombuffer(pcm, dtype="<i2").astype(np.float32), last=final
        )
        self.output_finished = final
        return np.clip(np.rint(out), -32768, 32767).astype("<i2").tobytes()


def rms(pcm: bytes) -> float:
    """Measure normalized RMS amplitude of mono PCM16; empty input measures zero."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def first_effective(pcm: bytes, threshold: float) -> int | None:
    """Return the first sample whose absolute amplitude reaches the normalized threshold."""
    indices = np.flatnonzero(
        np.abs(np.frombuffer(pcm, dtype="<i2").astype(np.int32)) >= threshold * 32768
    )
    return int(indices[0]) if len(indices) else None
