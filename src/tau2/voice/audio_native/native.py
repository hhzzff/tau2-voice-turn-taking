"""Real-time PCM bridge for installed adapters using an isolated native worker."""

import asyncio
import base64
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from tau2.config import DEFAULT_DUPLEX_RESPONSE_QUIET_SECONDS
from tau2.data_model.audio import AudioEncoding
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.audio_converter import streaming_audio_converter
from tau2.voice.audio_native.native_transport import SubprocessTransport
from tau2.voice.audio_native.tick_result import UtteranceTranscript
from tau2.voice.utils.audio_activity import pcm16_is_audible


def worker_command(python, source, worker_class):
    """Run a worker module in its own environment without importing tau2 there."""
    return [
        str(python),
        str(Path(__file__).with_name("native_worker.py")),
        str(source),
        worker_class,
    ]


class NativeRealtimeAdapter(DiscreteTimeAdapter):
    """Frame input at the native cadence and collect finished results every 100 ms."""

    def __init__(
        self, *, tick_duration_ms, audio_format, native_width_ms, command, config
    ):
        super().__init__(tick_duration_ms, audio_format)
        if tick_duration_ms != 100:
            raise ValueError(
                "Native realtime sessions require a 100 ms simulation tick"
            )
        if (
            native_width_ms < 1
            or self.audio_format.bytes_per_second * native_width_ms % 1000
        ):
            raise ValueError(
                "Native block duration must represent a whole number of input bytes"
            )
        self.native_width_ms = native_width_ms
        self.command = command
        self.config = config
        self.transport = None
        self.provenance = {}

    @property
    def is_connected(self):
        return self.transport is not None

    def connect(self, system_prompt, tools, vad_config, modality="audio"):
        """Open a fresh worker process and reset both audio clocks."""
        self.disconnect()
        if tools or modality != "audio":
            raise ValueError(
                "Native worker sessions require audio mode with no domain tools"
            )
        self.transport = SubprocessTransport(self.command)
        try:
            self.provenance = self.transport.request(
                "connect", config=self.config, system_prompt=system_prompt
            )
            self.converter = streaming_audio_converter(
                self.audio_format, 16000, self.provenance["sample_rate"]
            )
            self._stop = threading.Event()
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="native-audio"
            )
        except BaseException:
            self.transport.close()
            self.transport = None
            raise
        self._input = bytearray()
        self._pending = deque()
        self._ticks = self._submitted = self._completed = 0
        self._cumulative_user_audio_ms = 0
        self._origin = None
        self._utterance = None
        self._quiet_ms = 0

    def disconnect(self):
        """Cancel queued input and reap the session process, including in-flight inference."""
        if not self.is_connected:
            return
        self._stop.set()
        running = [future for future in self._pending if not future.cancel()]
        try:
            _, unfinished = wait(running, timeout=1)
            if not unfinished:
                self.transport.request("disconnect")
        finally:
            self._close_worker()

    def _close_worker(self):
        self._stop.set()
        try:
            self.transport.close()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self.transport = None
            self.clear_buffers()

    def run_tick(self, user_audio, tick_number=None):
        """Advance one simulation tick, independently of native inference latency."""
        if not self.is_connected:
            raise RuntimeError("Native worker is disconnected")
        if len(user_audio) != self.bytes_per_tick:
            raise ValueError("Expected exactly one simulation tick of audio")
        self._ticks += 1
        try:
            return asyncio.run(
                self._async_run_tick(
                    user_audio, self._ticks if tick_number is None else tick_number
                )
            )
        except BaseException:
            self._close_worker()
            raise

    def _infer(self, raw, deadline):
        if self._stop.wait(max(0, deadline - time.monotonic())):
            return None
        pcm = self.converter.convert_input(raw)
        expected = self.native_width_ms * 32
        # Causal interpolation lacks a right-hand sample only on initial upsampling.
        if pcm and len(pcm) == expected - 2:
            pcm += pcm[-2:]
        if len(pcm) != expected:
            raise ValueError("Wrong native input sample count")
        start = time.monotonic()
        event = self.transport.request(
            "step", audio_pcm16_b64=base64.b64encode(pcm).decode()
        )
        return event, time.monotonic() - start

    async def _execute_tick(self, user_audio, tick_number, result, tick_start):
        if self.audio_format.encoding == AudioEncoding.PCM_S16LE:
            result.silence_byte = b"\x00"
        if self._origin is None:
            self._origin = time.monotonic()
            result.serializable_events.append(
                {"type": "native_session", "provenance": self.provenance}
            )
        self._input.extend(user_audio)
        size = self.audio_format.bytes_per_second * self.native_width_ms // 1000
        while len(self._input) >= size:
            block = bytes(self._input[:size])
            del self._input[:size]
            self._submitted += 1
            deadline = self._origin + self._submitted * self.native_width_ms / 1000
            self._pending.append(self._executor.submit(self._infer, block, deadline))
        deadline = self._origin + self._ticks * self.tick_duration_ms / 1000
        await asyncio.sleep(max(0, deadline - time.monotonic()))
        while self._pending and self._pending[0].done():
            event, duration = self._pending.popleft().result()
            self._completed += 1
            self._process_event(event, result, duration)
        result.serializable_events.append(
            {
                "type": "native_input_progress",
                "confirmed_input_ms": self._completed * self.native_width_ms,
                "pending_blocks": len(self._pending),
            }
        )

    def _process_event(self, event, result, duration):
        if event["sample_rate"] != self.converter.output_sample_rate:
            raise ValueError("Worker changed its output sample rate")
        pcm = base64.b64decode(event["audio_pcm16_b64"], validate=True)
        if len(pcm) % 2:
            raise ValueError("Incomplete native PCM16 sample")
        if event.get("cancel_pending") and result.agent_audio_bytes:
            result.truncated_audio_bytes += result.agent_audio_bytes
            result.agent_audio_chunks.clear()
            result.was_truncated = True
        audio = self.converter.convert_output(pcm)
        if event.get("cancel_pending"):
            self._utterance = None
        if pcm16_is_audible(pcm):
            self._quiet_ms = 0
            if self._utterance is None:
                self._utterance = UtteranceTranscript(
                    item_id=f"native-{self._completed}"
                )
                self._utterance_transcripts[self._utterance.item_id] = self._utterance
        else:
            self._quiet_ms += self.native_width_ms
            if self._quiet_ms >= 1000 * DEFAULT_DUPLEX_RESPONSE_QUIET_SECONDS:
                self._utterance = None
        if audio:
            item = None
            if self._utterance is not None:
                item = self._utterance.item_id
                self._utterance.add_audio(len(audio))
                self._utterance.add_transcript(event.get("text", ""))
            result.agent_audio_chunks.append((audio, item))
        if event.get("end_of_turn"):
            self._utterance = None
        record = {
            "type": "native_generation",
            "native_block": self._completed,
            "native_input_ms": self.native_width_ms,
            "inference_seconds": duration,
            "output_samples": len(pcm) // 2,
            **{
                key: value
                for key, value in event.items()
                if key not in {"audio_pcm16_b64", "events"}
            },
        }
        result.events.append(record)
        result.serializable_events.extend([record, *event.get("events", [])])

    async def _wait_for_tick_end(self, remaining):
        """The native clock already advanced to the absolute tick deadline."""

    async def _flush_pending_tool_results(self):
        if self._pending_tool_results:
            raise ValueError("Native worker sessions cannot accept tool results")
