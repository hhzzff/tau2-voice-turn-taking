"""Serve one pinned Qwen3-TTS reference on localhost in a separate GPU environment."""

import argparse
import hashlib
import threading
from pathlib import Path

import numpy as np
import soxr
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from faster_qwen3_tts import FasterQwen3TTS
from pydantic import BaseModel, Field


class Request(BaseModel):
    """Match the local simulator's synthesis request."""

    text: str = Field(min_length=1)
    speaker: str
    language: str
    reference_sha256: str
    seed: int = 42
    chunk_size: int = Field(2, ge=1, le=24)


def main():
    """Load the reference once and stream mono 16 kHz PCM to the simulator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--language", required=True, choices=["English", "Chinese"])
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    text = args.transcript.read_text(encoding="utf-8").strip()
    if not text:
        parser.error("The reference transcript is empty")
    sha = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    engine = FasterQwen3TTS.from_pretrained(
        str(args.model),
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=1024,
        local_files_only=True,
    )
    conditioning = engine.model.create_voice_clone_prompt(
        ref_audio=str(args.reference),
        ref_text=text,
        x_vector_only_mode=False,
    )
    lock = threading.Lock()
    app = FastAPI()
    identity = {
        "speaker": args.speaker,
        "language": args.language,
        "reference_sha256": sha,
    }

    @app.get("/health")
    def health():
        return {"ready": True, **identity}

    @app.post("/synthesize")
    def synthesize(request: Request):
        if any(getattr(request, k) != v for k, v in identity.items()):
            raise HTTPException(400, "Speaker, language or reference hash mismatch")

        def pcm():
            with lock:
                torch.manual_seed(request.seed)
                converter = soxr.ResampleStream(
                    24000, 16000, 1, dtype="float32", quality="LQ"
                )
                for chunk, rate, _ in engine.generate_voice_clone_streaming(
                    text=request.text,
                    language=request.language,
                    ref_text=text,
                    voice_clone_prompt=conditioning,
                    non_streaming_mode=True,
                    chunk_size=request.chunk_size,
                    do_sample=True,
                    temperature=0.9,
                    top_p=1.0,
                    max_new_tokens=512,
                ):
                    if rate != 24000:
                        raise ValueError(f"Unexpected synthesis rate {rate}")
                    samples = converter.resample_chunk(
                        np.asarray(chunk, dtype=np.float32).reshape(-1)
                    )
                    if samples.size:
                        yield (
                            (np.clip(samples * 32768, -32768, 32767))
                            .astype("<i2")
                            .tobytes()
                        )
                tail = converter.resample_chunk(np.empty(0, np.float32), last=True)
                if tail.size:
                    yield (np.clip(tail * 32768, -32768, 32767)).astype("<i2").tobytes()

        return StreamingResponse(
            pcm(), media_type="audio/pcm", headers={"x-sample-rate": "16000"}
        )

    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
