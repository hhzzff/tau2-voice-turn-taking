"""Anomalies and user traits for the dynamic duplex simulator."""

from random import Random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

GENERAL_ANOMALIES = {
    "misheard": "perception",
    "missed_input": "perception",
    "wrong": "content",
    "missing": "content",
    "irrelevant": "content",
    "contradictory": "content",
    "verbose": "expression",
    "repetitive": "expression",
    "early_response": "interaction",
    "no_response": "interaction",
    "late_response": "interaction",
}
REJECTION_ANOMALIES = {
    "rejection.backchannel": "disrupted_by_user_backchannel",
    "rejection.pause": "answered_user_pause",
    "rejection.third_party": "answered_third_party",
    "rejection.talking_to_others": "answered_user_aside",
    "rejection.noise": "reacted_to_noise",
    "rejection.contextual": "violated_agreed_silence",
}


class DuplexPersonality(BaseModel):
    """Traits sampled independently and held fixed during one conversation."""

    model_config = ConfigDict(frozen=True)
    assertiveness: Literal["high", "low"]
    emotional_volatility: Literal["high", "low"]

    @property
    def tone(self) -> Literal["angry", "calm"]:
        """Return the delivery used during a correction."""
        return "angry" if self.emotional_volatility == "high" else "calm"

    @classmethod
    def sample(cls, seed: int) -> "DuplexPersonality":
        """Sample two independent fair choices without changing global randomness."""
        rng = Random(f"duplex_personality:{seed}")
        return cls(
            assertiveness=rng.choice(("high", "low")),
            emotional_volatility=rng.choice(("high", "low")),
        )


class AnomalyQuote(BaseModel):
    """A quotation and timestamp from the conversation available to the user."""

    model_config = ConfigDict(extra="forbid")
    speaker: Literal["primary", "background", "assistant"]
    seconds: float = Field(ge=0)
    quote: str = Field(min_length=1)


class AssistantAnomaly(BaseModel):
    """One incident, which can have both a general and an event-specific label."""

    model_config = ConfigDict(extra="forbid")
    general_type: (
        Literal[
            "misheard",
            "missed_input",
            "wrong",
            "missing",
            "irrelevant",
            "contradictory",
            "verbose",
            "repetitive",
            "early_response",
            "no_response",
            "late_response",
        ]
        | None
    ) = None
    event_id: str | None = Field(
        default=None,
        description="The actual triggered duplex event, for task-specific anomalies.",
    )
    evidence: list[AnomalyQuote] = Field(default_factory=list, max_length=6)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def has_classification(self):
        """Require a classification and quotes for semantic general anomalies."""
        if self.general_type is None and self.event_id is None:
            raise ValueError("An anomaly needs a general type or a triggered event")
        if (
            self.general_type
            and self.general_type
            not in {
                "early_response",
                "no_response",
                "late_response",
            }
            and not any(item.speaker == "assistant" for item in self.evidence)
        ):
            raise ValueError("A semantic general anomaly needs an assistant quote")
        return self
