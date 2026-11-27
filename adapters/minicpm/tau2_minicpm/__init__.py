"""Installed MiniCPM-o 4.5 adapter. GPU dependencies stay in the SDK environment."""

import os
import sys
from pathlib import Path

from tau2.data_model.audio import AudioEncoding, AudioFormat
from tau2.voice.audio_native.native import NativeRealtimeAdapter, worker_command


def create_adapter(*, tick_duration_ms, audio_format=None):
    """Build an independent session from public SDK resources and base weights."""
    sdk = Path(os.environ["MINICPM_SDK"]).resolve()
    checkpoint = Path(os.environ["MINICPM_CHECKPOINT"]).resolve()
    reference = Path(
        os.environ.get("MINICPM_REF_AUDIO", sdk / "assets/ref_audio/ref_en_dlc_1.wav")
    ).resolve()
    return NativeRealtimeAdapter(
        tick_duration_ms=tick_duration_ms,
        native_width_ms=1000,
        audio_format=audio_format
        or AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000),
        command=worker_command(
            os.environ.get("MINICPM_PYTHON", sys.executable),
            Path(__file__).with_name("worker.py"),
            "MiniCPMWorker",
        ),
        config={
            "checkpoint": str(checkpoint),
            "assets": {"package_root": str(sdk), "reference_audio": str(reference)},
        },
    )
