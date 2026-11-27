"""MiniCPM-o-4.5 persistent runtime, compatible with native Python 3.10."""

import base64
import importlib
import sys
from pathlib import Path


class MiniCPMWorker:
    """Own one mutable duplex session and its KV/audio caches."""

    def connect(self, config, system_prompt):
        """Load the configured native processor and prepare one conversation."""
        checkpoint = Path(config.get("checkpoint", "")).resolve()
        if not (checkpoint / "model.safetensors.index.json").is_file():
            raise ValueError("Expected a local MiniCPM-o-4.5 checkpoint directory")
        import numpy as np

        self.np = np
        self.turn_ended = False
        root = Path(config["assets"]["package_root"]).resolve()
        sys.path.insert(0, str(root))
        processors = importlib.import_module("core.processors")
        schemas = importlib.import_module("core.schemas")
        for module in (processors, schemas):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError("MiniCPM module origin mismatch")
        settings = config.get("settings", {})
        if settings.get("chunk_ms", 1000) != 1000:
            raise ValueError("MiniCPM requires native 1000ms input")
        duplex_config = schemas.DuplexConfig(
            force_listen_count=0,
            chunk_ms=1000,
            sample_rate=16000,
            generate_audio=True,
            decode_mode=settings.get("decode_mode", "sampling"),
            temperature=settings.get("temperature", 0.7),
            tts_temperature=settings.get("tts_temperature", 0.8),
        )
        self.unified = processors.UnifiedProcessor(
            model_path=str(checkpoint),
            pt_path=config["assets"].get("pt_path"),
            duplex_config=duplex_config,
        )
        self.duplex = self.unified.set_duplex_mode()
        self.duplex.config = duplex_config
        self.duplex.prepare(
            system_prompt_text=system_prompt,
            ref_audio_path=config["assets"]["reference_audio"],
        )
        return {
            "model": "MiniCPM-o-4.5",
            "checkpoint": str(checkpoint),
            "sample_rate": 24000,
            "native_block_ms": 1000,
            "python": sys.executable,
            "processors": processors.__file__,
            "settings": duplex_config.model_dump(mode="json"),
            "reference_audio": config["assets"]["reference_audio"],
            "interruption_policy": "native_autonomous",
        }

    def step(self, pcm16, *, interrupt=False, force_listen=False):
        """Ingest only current input, finish native generation, preserve cache."""
        if len(pcm16) != 32000:
            raise ValueError("MiniCPM input must be 16000 PCM16 samples")
        if type(interrupt) is not bool or type(force_listen) is not bool:
            raise ValueError("Interruption controls must be booleans")
        # Controller requests are distinct from native model transitions. Break
        # cancels the SDK speaking turn; force_listen bypasses its LISTEN gate.
        if interrupt:
            self.duplex.set_break()
        forced = interrupt or force_listen
        audio = self.np.frombuffer(pcm16, dtype="<i2").astype(self.np.float32) / 32768
        self.duplex.prefill(audio_waveform=audio)
        result = self.duplex.generate(force_listen=forced)
        self.duplex.finalize()
        waveform = (
            self.np.frombuffer(base64.b64decode(result.audio_data), dtype="<f4")
            if result.audio_data
            else self.np.empty(0)
        )
        if not self.np.isfinite(waveform).all():
            raise RuntimeError("MiniCPM generated nonfinite audio")
        pcm = (self.np.clip(waveform, -1, 1) * 32767).astype("<i2").tobytes()
        # A listen after natural turn end drains any waveform still queued.
        cancel = bool(result.is_listen and not (result.end_of_turn or self.turn_ended))
        if result.end_of_turn:
            self.turn_ended = True
        elif not result.is_listen:
            self.turn_ended = False
        return {
            "cancel_pending": cancel,
            "audio_pcm16_b64": base64.b64encode(pcm).decode(),
            "sample_rate": 24000,
            "text": result.text or "",
            "is_listen": result.is_listen,
            "end_of_turn": result.end_of_turn,
            "current_time": result.current_time,
            "cost_all_ms": result.cost_all_ms,
            "control": {
                "source": "external_policy" if forced else "native_runtime",
                "interrupt_requested": interrupt,
                "force_listen": forced,
            },
            "events": [],
        }

    def disconnect(self):
        """Discard session state; never force a late output flush."""
        if getattr(self, "duplex", None) is not None:
            try:
                self.duplex.stop()
            finally:
                self.duplex.cleanup()
                self.duplex = None
                self.unified = None
