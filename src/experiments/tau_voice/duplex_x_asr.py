"""Incremental X-ASR for the duplex scenario user, using only played PCM."""

import re
from pathlib import Path

import numpy as np

from experiments.tau_voice.local_user.config import ASRConfig
from experiments.tau_voice.local_user.local_asr import load_recognizer
from tau2.data_model.audio import PCM_SAMPLE_RATE


class StreamingPrefixASR:
    """Keep one running segment. Older or shortened prefixes start fresh."""

    def __init__(self, path: Path):
        self.recognizer = load_recognizer(ASRConfig(model_path=path), PCM_SAMPLE_RATE)
        self.reset()

    def reset(self):
        """Never reuse speech across sessions."""
        self.segment = None
        self.stream = None
        self.offset = 0

    def __call__(self, segment_id: int, pcm: memoryview, final: bool = False) -> str:
        if self.segment != segment_id or len(pcm) < self.offset:
            self.reset()
            self.stream = self.recognizer.create_stream()
            self.segment = segment_id
        try:
            samples = np.frombuffer(pcm[self.offset :], dtype="<i2").astype(np.float32)
            self.stream.accept_waveform(PCM_SAMPLE_RATE, samples / 32768)
            if final:
                # Flush the transducer's right context without extending the played track.
                self.stream.accept_waveform(
                    PCM_SAMPLE_RATE,
                    np.zeros(round(PCM_SAMPLE_RATE * 0.64), dtype=np.float32),
                )
                self.stream.input_finished()
            while self.recognizer.is_ready(self.stream):
                self.recognizer.decode_stream(self.stream)
            text = self.recognizer.get_result(self.stream)
            self.offset = len(pcm)
            if final:
                self.reset()
            return re.sub(
                r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text
            ).strip()
        except Exception:
            self.reset()
            raise
