"""Standalone JSON-lines worker host, runnable in the model's Python environment."""

import base64
import contextlib
import importlib
import json
import os
import sys
import traceback
from pathlib import Path


def serve(source, class_name):
    """Serve one ordered session. Reserve a file descriptor for protocol replies."""
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.path.insert(0, str(source.parent))
    worker = None
    cleanup = contextlib.ExitStack()
    session = None
    sequence = 0
    try:
        for line in sys.stdin:
            request = json.loads(line)
            response = {key: request[key] for key in ("session_id", "sequence")}
            try:
                if request["sequence"] != sequence + 1:
                    raise ValueError("Native worker request out of sequence")
                sequence += 1
                op = request["op"]
                if session is None and op == "connect":
                    worker = getattr(importlib.import_module(source.stem), class_name)()
                    cleanup.callback(worker.disconnect)
                    session = request["session_id"]
                    result = worker.connect(request["config"], request["system_prompt"])
                elif session != request["session_id"] or session is None:
                    raise ValueError("Native worker session mismatch")
                elif op == "step":
                    pcm = base64.b64decode(request["audio_pcm16_b64"], validate=True)
                    result = worker.step(pcm)
                elif op == "disconnect":
                    cleanup.close()
                    worker = None
                    result = {}
                else:
                    raise ValueError("Unknown native worker operation")
                response["result"] = result
            except Exception as exc:
                traceback.print_exc()
                # Finish releasing the worker before the parent receives the error.
                with contextlib.suppress(Exception):
                    cleanup.close()
                response["error"] = f"{type(exc).__name__}: {exc}"
            output.write(json.dumps(response) + "\n")
            if worker is None or "error" in response:
                return
    finally:
        with contextlib.suppress(Exception):
            cleanup.close()
        output.close()


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve(), sys.argv[2])
