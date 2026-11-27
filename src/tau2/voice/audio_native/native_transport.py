"""Ordered, session-bound transports to an isolated native model runtime."""

import contextlib
import json
import queue
import subprocess
import threading
import uuid

from tau2 import config


class SubprocessTransport:
    """JSON lines on stdout; runtime diagnostics belong on stderr."""

    def __init__(
        self, command, timeout_seconds=config.DEFAULT_NATIVE_WORKER_REQUEST_TIMEOUT
    ):
        self.command = command
        self.timeout = timeout_seconds
        self.process = None
        self._close_lock = threading.Lock()
        self.session = uuid.uuid4().hex
        self.sequence = 0

    def request(self, op, **payload):
        """Wait for a completed operation, independent of audio time."""
        process = self.process
        if process is None:
            if op != "connect":
                raise RuntimeError("Native runtime is closed")
            self.process = process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self.lines = queue.Queue()
            stdout, lines = process.stdout, self.lines

            def read():
                # A reader draining a closed child must never publish to the
                # replacement process's queue after reconnect.
                try:
                    for line in stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            threading.Thread(target=read, daemon=True).start()
        self.sequence += 1
        request = dict(payload, op=op, session_id=self.session, sequence=self.sequence)
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        timeout = (
            config.DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT
            if op == "disconnect"
            else self.timeout
        )
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError(f"Native runtime {op} exceeded {timeout}s") from exc
        if line is None:
            raise RuntimeError("Native runtime exited before operation completed")
        return validate_response(json.loads(line), self.session, self.sequence)

    def close(self):
        """Terminate and reap the isolated process."""
        with self._close_lock:
            process = self.process
            if process is None:
                return
            self.process = None
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                with contextlib.suppress(BrokenPipeError):
                    process.stdin.close()
                process.stdout.close()


def validate_response(response, session, sequence):
    """Reject stale replies and propagate runtime failures."""
    if response.get("session_id") != session or response.get("sequence") != sequence:
        raise RuntimeError("Native runtime response identity mismatch")
    if "error" in response:
        raise RuntimeError(f"Native runtime failed: {response['error']}")
    return response["result"]
