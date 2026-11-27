# MiniCPM-o 4.5

Install the adapter in the benchmark environment from the repository root.

```bash
uv sync --extra voice
uv pip install --no-deps ./adapters/minicpm
```

Set up a separate CUDA environment for the official SDK. The adapter uses
`UnifiedProcessor` from the SDK revision below. Download the complete base
checkpoint, including its audio assets. The default voice reference ships in
the SDK. Set `MINICPM_REF_AUDIO` to select a different WAV.

```bash
git clone https://github.com/OpenBMB/MiniCPM-o-Demo.git
git -C MiniCPM-o-Demo checkout 28b60cfb2a4d7156d045121e9ca2d31cd33f5d5d
hf download openbmb/MiniCPM-o-4_5 \
  --revision 44151b35f1b232a280bda5a87ea1a7575d5433fc --local-dir MiniCPM-o-4_5

export MINICPM_SDK="$PWD/MiniCPM-o-Demo"
export MINICPM_CHECKPOINT="$PWD/MiniCPM-o-4_5"
export MINICPM_PYTHON=/absolute/path/to/the/sdk/environment/bin/python
```

Follow the CUDA installation steps for the selected SDK revision and use its
interpreter for `MINICPM_PYTHON`. [SDK deployment guide](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/28b60cfb2a4d7156d045121e9ca2d31cd33f5d5d/docs/en/deployment.md)
and [official model weights](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/44151b35f1b232a280bda5a87ea1a7575d5433fc).

With the user simulator, TTS and judge configured, select the installed adapter
in either benchmark entry point.

```bash
TAU2_DISABLE_DOMAIN_TOOLS=1 .venv/bin/tau2 run --domain mock --audio-native \
  --audio-native-provider open_model --audio-native-model minicpm \
  --tick-duration 0.1 --num-tasks 1 --num-trials 1
.venv/bin/python -m experiments.tau_voice.duplex_bench run \
  --provider open_model --model minicpm --tick-duration 0.1 \
  --events proactive.completion --output runs/minicpm
```

Each session starts its own worker process. The agent delivers a new 100 ms
window every tick. A serial background worker consumes consecutive 1,000 ms
frames of 16 kHz mono PCM. Inference can span multiple ticks. The agent plays
24 kHz PCM by default and caps playback to one tick. A native listen decision
cancels unplayed audio from an unfinished turn. After a natural end of turn,
the queued waveform plays to completion.

The first tick records model provenance. Subsequent native generation records
include input block number, inference time, output sample count and model
controls. Each tick also records simulated audio duration, elapsed tick
processing time (including waiting for the tick deadline), pending block count
and the duration of input confirmed by the worker.
