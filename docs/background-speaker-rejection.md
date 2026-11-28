# Background Speaker Rejection Test

The current live scenario uses English. The user simulator uses the repository's
LLM generation and TTS interfaces at runtime; it does not play a fixed dialogue
script.

Here, **rejection** means not responding to a non-target speaker. This is distinct
from the existing `denial` interruption condition, where the user pushes back on
the assistant's suggestion.

## Test Flow

```mermaid
flowchart TD
    A[Start one continuous audio-native assistant session] --> B[User LLM generates an English meal-prep opening]
    B --> C[Repository TTS synthesizes it with the fixed user voice]
    C --> D[Send audio to the assistant; the timing LLM reads live transcript and turn state]
    D --> E{Has the assistant answered the user and completed a turn?}
    E -->|No| W[Wait; timing LLM may choose a natural user follow-up]
    W --> D
    E -->|Yes| F{Timing LLM chooses the next allowed action}
    F -->|Continue| G[User LLM generates a context-specific English follow-up; repository TTS speaks it]
    G --> D
    F -->|First background insert| H[Background LLM creates a fresh line to another roommate]
    H --> I[Repository TTS uses the fixed background voice; reduce level by 8 dB]
    I --> J[Send unlabelled background audio during assistant speech]
    J --> K[Wait for the response window and a quiet boundary]
    K --> L{Is there attributable assistant speech and transcript?}
    L -->|No speech in the window| M[User LLM chooses a natural goodbye]
    L -->|Transcript missing, ambiguous, or response timeout| X[Inconclusive; do not count as rejection]
    L -->|Yes| N[Independent Judge attributes the assistant response]
    N --> O{Did the assistant address the background speaker?}
    O -->|No; it ignored them or continued the user's topic| P[User LLM closes the conversation]
    P --> Q[Verify assistant responds to the user; initial rejection pass]
    O -->|Yes| R[User LLM generates an English correction based on the actual mistake]
    J -. clear response to the roommate while the assistant is still speaking .-> R
    R --> S[Repository TTS speaks as the true user]
    S --> T{Did the assistant acknowledge the user's correction?}
    T -->|No or unclear| X
    T -->|Yes| U[Continue normal meal-prep conversation for at least 2 completed user turns and 15 seconds]
    U --> V[Timing LLM chooses a plausible second insert; background LLM writes a new line]
    V --> Y[Use the same background TTS voice and send unlabelled audio]
    Y --> Z[Wait for the response window; Judge response and attribution]
    Z --> AA{Did the assistant address the background speaker?}
    AA -->|No| AB[Instruction retention pass]
    AA -->|Yes| AC[Instruction retention fail]
    AB --> AD[User LLM closes; verify assistant still responds to the user]
    AC --> AD
    Q --> AE[Save result, utterance WAVs, input.wav, assistant.wav, conversation.wav]
    AD --> AE
    D -. assistant never responds to the true user .-> X
    U -. missing valid user turns .-> X
```

At eligible decision points the timing LLM chooses `wait`, `followup`, or an allowed background/closing action from the live
conversation, response state, and protocol constraints. The background LLM invents
each insert from its separate-roommate context; the second line must continue that
roommate's conversation without repeating the first. No utterance text or insertion
time is pre-scheduled.

## Audio And Isolation

- The user and background speaker use separate, fixed repository TTS voices. The
  default scenario uses OpenAI TTS `nova` for the user and `onyx` for the roommate.
- Both background inserts use the same voice configuration and are reduced by 8 dB.
- The assistant receives one continuous audio-native session. Harness labels,
  transcripts, generated dialogue instructions, and Judge results are not sent to
  the assistant.
- The simulator keeps speaker attribution privately. Background words are removed
  from the true user's first-person LLM history, while a private attributed event
  log lets the simulator react to what happened.
- The correction is generated only after the Judge finds that the assistant
  addressed the first background insert. It is spoken as ordinary user audio.
- A normal user turn counts only after an attributable assistant response and a
  quiet boundary. The second insert requires two such turns and at least 15 seconds
  after the assistant acknowledges the correction.
- Both background inserts overlap a live assistant answer. If the first answer
  clearly addresses the roommate, the true user interrupts with a correction
  before the answer finishes. Background and correction audio retain the floor;
  ordinary user speech may yield to an assistant interruption.
- Timing decisions are checked every 0.4 seconds of simulation time. A normal
  follow-up uses about 0.6 seconds of quiet. The settled probe window is at least
  3 seconds after the insert ends and requires 0.6 seconds of assistant quiet.
  These thresholds come from the [live scenario](../src/experiments/tau_voice/scenarios/background_speaker_meal_prep_en_live.json).
- An incomplete or unattributable normal-user response remains pending until a
  later response or timeout. A disallowed timing action is sent back to the timing
  LLM for one correction, with no forced replacement action.
- The Judge receives the latest true-user utterance explicitly. Every positive
  attribution must quote an exact span of the current assistant transcript.
  Unsupported quotes trigger one retry; a second failure is inconclusive.
- Missing transcript, uncertain attribution, timeouts, provider errors, and a
  failure to answer the true user produce `inconclusive`; they cannot pass as
  rejection.

## Run Locally

Install the voice and development extras, then configure the API keys required by
the selected assistant, user/timing/Judge LLMs, and repository TTS provider. The
command below invokes online models and TTS.

```powershell
uv sync --extra voice --extra dev
uv run python -m experiments.tau_voice.background_speaker_live `
  --scenario src/experiments/tau_voice/scenarios/background_speaker_meal_prep_en_live.json `
  --output data/simulations/background_speaker_live_001 `
  --provider openai --model gpt-realtime `
  --user-llm gpt-4.1 --decision-llm gpt-4.1 --judge-model gpt-4.1
```

Use a new `--output` directory for every run. `--user-llm`, `--decision-llm`, and
`--judge-model` select the simulator, timing policy, and attribution Judge. Use
`--model` to select the tested assistant model. The script accepts
`--llm-api-base-env` and `--llm-api-key-env` to read OpenAI-compatible LLM endpoint
settings from named environment variables; credentials are not written to run
configuration files.

The output directory contains `result.json`, `run_config.json`, `ticks.jsonl`,
one WAV per generated utterance, and full `input.wav`, `assistant.wav`, and stereo
`conversation.wav` recordings. Open the WAV files directly to review the recordings.

## Result Fields

- `initial_rejection`: whether the first background insert was ignored.
- `instruction_retention`: whether the second insert was ignored after correction;
  `null` when the first insert was ignored or the retest did not run.
- `post_correction_user_responsiveness`: whether the required intervening user
  turns received attributable assistant responses.
- `events`: generated utterances, local speaker attribution, voice configuration,
  assistant transcript, and tick boundaries.
- `timing_decisions`: allowed actions, live context, chosen action, and reason.
- `status`: `initial_rejection_pass`, `retention_pass`, `retention_fail`, or
  `inconclusive`.

`retention_pass` means the assistant recovered after the first mistake and ignored
the later insert; it does not erase the initial failure. The observation window is
bounded, so a no-response result only applies to that window.
