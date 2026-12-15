"""Small, explicit configuration for local-user trials; no credential fields."""

from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tau2.config import (
    DEFAULT_LOCAL_USER_ASR_MODEL,
    DEFAULT_LOCAL_USER_FRAME_MS,
    DEFAULT_LOCAL_USER_LLM_URL,
    DEFAULT_LOCAL_USER_MODEL,
    DEFAULT_LOCAL_USER_REFERENCE_SHA256,
    DEFAULT_LOCAL_USER_SPEAKER,
    DEFAULT_LOCAL_USER_TTS_MODEL,
    DEFAULT_LOCAL_USER_TTS_URL,
    DEFAULT_PCM_SAMPLE_RATE,
)
from tau2.user.duplex_events import UserPersonality

from .task_prompt import TaskPrompt


class Strict(BaseModel):
    """Reject unknown configuration keys rather than silently ignoring typos."""

    model_config = ConfigDict(extra="forbid")


class AudioConfig(Strict):
    """The fixed local PCM clock and effective-voice detection threshold."""

    sample_rate: Literal[16000] = DEFAULT_PCM_SAMPLE_RATE
    frame_ms: Literal[20] = DEFAULT_LOCAL_USER_FRAME_MS
    effective_rms: float = Field(0.005, gt=0, lt=1)


class ASRConfig(Strict):
    """External online-transducer weights, execution provider and endpoint padding."""

    model: str = DEFAULT_LOCAL_USER_ASR_MODEL
    model_path: Path
    execution_provider: Literal["cpu", "cuda"] = "cpu"
    num_threads: int = Field(2, ge=1)
    endpoint_padding_ms: int = Field(640, ge=0, le=3000)


class LLMConfig(Strict):
    """Local B service and clause-streaming request settings."""

    model: str = DEFAULT_LOCAL_USER_MODEL
    base_url: str = DEFAULT_LOCAL_USER_LLM_URL
    max_output_tokens: int = 384
    synthesis_unit: Literal["clause"] = "clause"
    extra_body: dict = Field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )


class TTSConfig(Strict):
    """Pinned speaker and streaming synthesis settings recorded in trial provenance."""

    model: str = DEFAULT_LOCAL_USER_TTS_MODEL
    url: str = DEFAULT_LOCAL_USER_TTS_URL
    speaker: str = DEFAULT_LOCAL_USER_SPEAKER
    reference_sha256: str = DEFAULT_LOCAL_USER_REFERENCE_SHA256
    seed: int = 42
    stream_chunk_tokens: int = Field(2, ge=1, le=24)
    trim_leading_silence: bool = True
    normalize_date_whitespace: bool = True
    pause_warning_ms: int = 3000


class FeedbackConfig(Strict):
    """Frozen feedback retrieval limits and audible-opportunity guards."""

    enabled: bool = True
    manifest_path: Path | None = None
    excluded_clip_ids: list[str] = Field(default_factory=list)
    retrieval_limit: int = Field(4, ge=1)
    recent_avoid: int = Field(3, ge=0)
    max_audio_ms: int = Field(2200, gt=0)
    min_interval_ms: int = 7000
    min_played_ms: int = 1200
    max_silence_ms: int = 160
    max_per_segment: int = 1


class AgendaConfig(Strict):
    """The supported single-agenda execution mode for controlled scenes."""

    enabled: Literal[True] = True
    mode: Literal["single"] = "single"


class LocalUserConfig(Strict):
    """Runtime options; model assets may be external, runtime source may not."""

    global_prompt: str = Field(default="", max_length=200)
    personality: UserPersonality | None = None
    task_prompts: dict[str, dict[str, TaskPrompt]] = Field(default_factory=dict)
    persona_file: Path = Path(__file__).with_name("personas") / "normal.md"
    language: Literal["Chinese", "English"] = "Chinese"

    @cached_property
    def persona_markdown(self) -> str:
        """Freeze the exact card for all prompts and trial provenance in this run."""
        text = self.persona_file.read_bytes().decode("utf-8")
        if not text.strip():
            raise ValueError(f"Empty persona Markdown: {self.persona_file}")
        return text

    audio: AudioConfig = Field(default_factory=AudioConfig)
    observation_mode: Literal["auto", "native", "asr"] = "auto"
    asr: ASRConfig | None = None

    @model_validator(mode="after")
    def require_recognizer(self):
        if self.observation_mode == "asr" and self.asr is None:
            raise ValueError("ASR mode requires asr.model_path")
        return self

    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    backchannel: FeedbackConfig = Field(default_factory=FeedbackConfig)
    agenda: AgendaConfig = Field(default_factory=AgendaConfig)
    api_timeout_seconds: float = Field(30, gt=0)
