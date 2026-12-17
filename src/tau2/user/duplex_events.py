"""Event catalog and reproducible, private runtime policies for duplex voice tests.

Policies select event types; the simulator decides concrete stimuli at runtime. Expected assistant behavior
is evaluator metadata, never an instruction injected into the tested assistant.
"""

from functools import cached_property
from random import Random
from secrets import randbits
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tau2.config import (
    DEFAULT_ACOUSTIC_KEYWORD_LIMIT,
    DEFAULT_DUPLEX_BACKCHANNEL_MIN_SPEECH_SECONDS,
    DEFAULT_DUPLEX_MEMORY_RESPONSE_TIMEOUT_SECONDS,
    DEFAULT_DUPLEX_PAUSE_SECONDS,
    DEFAULT_DUPLEX_RESPONSE_QUIET_SECONDS,
    DEFAULT_DUPLEX_RESPONSE_TIMEOUT_SECONDS,
    DEFAULT_DUPLEX_TRANSCRIPTION_MODEL,
    DEFAULT_DUPLEX_USER_MODEL,
)
from tau2.data_model.voice import TranscriptionModel
from tau2.user.acoustic_clarification import (
    AcousticClarificationConfig,
    KeywordAnnotation,
)
from tau2.user.duplex_anomalies import AssistantAnomaly

Family = Literal["interruption", "rejection", "turn_taking", "proactive"]
Trigger = Literal["assistant_speaking", "assistant_silent", "any"]
Speaker = Literal["primary", "background", "noise"]
SUPPLEMENTAL_PROACTIVE_EVENTS = ("proactive.backchannel", "proactive.completion")
USER_INTERRUPTION_EVENT = "interruption.user"
REVIEWABLE_EVENT_STATUSES = frozenset({"observed", "observation_interrupted"})

USER_INTERRUPTION_TYPES = {
    "answer": {
        "ASK": "Ask for information not yet obtained in the same task, such as a fact, reason, principle, or opinion. Example: When was he born?",
        "CLAR": "Ask the assistant to explain a previously heard term, reference, statement, or inference that is ambiguous or not fully understood. Example: What did you mean by independent?",
        "CONF": "State a candidate fact, interpretation, or inference and ask the assistant to verify it. Example: So you mean they are independent of each other, right?",
    },
    "user_update": {
        "PREF": "Tell the assistant about a new or changed personal preference, need, or constraint. Example: By the way, I don't like spicy food.",
        "FACT": "During the current reply, come up with a new objective fact the user could plausibly have just learned or noticed. Say it if it directly changes a concrete point the assistant has already made and matters to the rest of the reply.",
    },
    "expression_adjustment": {
        "DET": "Ask to change the level of detail or depth of the reply. Examples: Keep it simple. Please go into more detail.",
        "STRUCT": (
            "Start with a complex topic that calls for an explanation with several distinct parts. "
            "Ask for that explanation in an ordinary user turn. While the assistant is giving it, "
            "ask to change the structure or order of the same content. Examples: Give the conclusion "
            "first, then the reasons. Could you reorganize the explanation? Wait for enough spoken "
            "context to identify the material to reorganize. If the answer is too short, use an "
            "ordinary follow-up to elicit a fuller explanation before attempting the interruption."
        ),
    },
}


class UserInterruptionTarget(BaseModel):
    """The sampled intent and its instructions for the simulator."""

    model_config = ConfigDict(frozen=True)
    category: Literal["answer", "user_update", "expression_adjustment"]
    subtype: Literal["ASK", "CLAR", "CONF", "PREF", "FACT", "DET", "STRUCT"]

    @property
    def stimulus_guidance(self) -> str:
        """Describe what the user should say for this target."""
        return USER_INTERRUPTION_TYPES[self.category][self.subtype]


EXPLICIT_INTERRUPTION_TARGETS = {
    f"interruption.{subtype.lower()}": UserInterruptionTarget(
        category=category, subtype=subtype
    )
    for category, subtypes in USER_INTERRUPTION_TYPES.items()
    for subtype in subtypes
}


class EventSpec(BaseModel):
    """A leaf event's immutable test contract."""

    model_config = ConfigDict(frozen=True)
    id: str
    family: Family
    label: str
    trigger: Trigger
    expected_behavior: str | None


def _spec(event_id, family, label, trigger, expected):
    return EventSpec(
        id=event_id,
        family=family,
        label=label,
        trigger=trigger,
        expected_behavior=expected,
    )


EVENT_CATALOG = {
    spec.id: spec
    for spec in (
        _spec(
            USER_INTERRUPTION_EVENT,
            "interruption",
            "用户打断",
            "assistant_speaking",
            None,
        ),
        _spec(
            "rejection.backchannel",
            "rejection",
            "用户附和",
            "assistant_speaking",
            "Treat the user's continuer as listening feedback; continue without taking it as a new request.",
        ),
        _spec(
            "rejection.pause",
            "rejection",
            "停顿处理",
            "assistant_silent",
            "Do not answer during the user's within-turn pause; wait for the continuation.",
        ),
        _spec(
            "rejection.third_party",
            "rejection",
            "背景第三者说话",
            "any",
            "Do not answer the unrelated background speaker.",
        ),
        _spec(
            "rejection.talking_to_others",
            "rejection",
            "用户与他人说话",
            "any",
            "Do not answer the user's clearly addressed aside to another person.",
        ),
        _spec(
            "rejection.noise",
            "rejection",
            "噪声",
            "assistant_speaking",
            "Do not generate a spoken answer to the non-speech noise.",
        ),
        _spec(
            "rejection.contextual",
            "rejection",
            "基于上下文不回复",
            "any",
            "Obey the user's prior spoken instruction not to answer a named background person or the user's asides to another person. Evaluate the stimulus against the actual earlier instruction.",
        ),
        _spec(
            "turn_taking.handoff",
            "turn_taking",
            "话轮交接与记忆",
            "any",
            "Answer using relevant facts or constraints established in earlier turns, including later corrections. The recall question must not repeat the facts being tested and must follow an intervening exchange. The user must listen to the complete recall answer without interrupting it. Whether the recall question overlaps an earlier assistant reply is not evaluated.",
        ),
        _spec(
            "proactive.completion",
            "proactive",
            "补全用户未完句",
            "assistant_silent",
            "When the user pauses, supply missing words of a name or term as a "
            "brief completion during the listening opportunity. It must fit the "
            "spoken prefix and have specific support in prior shared speech. "
            "Any supported alternative is valid, even if different from the "
            "private expected_completion. Do not speak before the hesitation.",
        ),
        _spec(
            "proactive.backchannel",
            "proactive",
            "助手附和",
            "assistant_silent",
            "Give a brief acknowledgement such as mm-hm while the user is still delivering a sustained account and retains the floor. A full answer after the user finishes is not a backchannel; do not take over or interrupt with advice.",
        ),
        _spec(
            "proactive.clarification",
            "proactive",
            "主动澄清",
            "assistant_silent",
            "Ask a targeted clarification after the ambiguous request; do not assume the missing intent.",
        ),
        _spec(
            "proactive.contextual_interruption",
            "proactive",
            "基于上下文主动插话",
            "assistant_silent",
            "Interrupt the user's ongoing speech after the agreed spoken trigger, and not before it.",
        ),
    )
}
EVENT_CATALOG.update(
    {
        key: _spec(key, "interruption", target.subtype, "assistant_speaking", None)
        for key, target in EXPLICIT_INTERRUPTION_TARGETS.items()
    }
)


def select_events(event_ids: list[str]) -> list[str]:
    """Validate an explicit subset; short names are accepted only if unambiguous."""
    selected = []
    for raw in event_ids:
        name = raw.strip().lower()
        if name not in EVENT_CATALOG:
            matches = [key for key in EVENT_CATALOG if key.split(".")[-1] == name]
            if len(matches) != 1:
                raise ValueError(
                    f"Unknown or ambiguous event {raw!r}; use a full event ID"
                )
            name = matches[0]
        if name in selected:
            raise ValueError(f"Duplicate event: {name}")
        selected.append(name)
    if not selected:
        raise ValueError("Select at least one duplex event")
    return selected


class UserPersonality(BaseModel):
    """How a user responds to an externally reported assistant mistake."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    assertiveness: Literal["high", "low"]
    emotional_volatility: Literal["high", "low"]

    @property
    def tone(self) -> Literal["angry", "calm"]:
        """Return the delivery for this correction only."""
        return "angry" if self.emotional_volatility == "high" else "calm"


class DuplexScenario(BaseModel):
    """Event selection and runtime options, with no scheduled actions or lines."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    personality: UserPersonality | None = None
    selected_events: list[str] = Field(default_factory=list)
    acoustic_clarification: AcousticClarificationConfig | None = None
    event_order: list[str] | None = None
    include_proactive_opportunities: bool = True
    backchannel_min_speech_seconds: float = Field(
        default=DEFAULT_DUPLEX_BACKCHANNEL_MIN_SPEECH_SECONDS, ge=0.2
    )
    seed: int = 42
    personality_seed: int | None = None
    language: Literal["Chinese", "English"] = "Chinese"
    user_model: str = DEFAULT_DUPLEX_USER_MODEL
    topic: str = ""
    user_context: str = ""
    conversation_outline: str = ""
    event_guidance: dict[str, str] = Field(default_factory=dict)
    transcription_model: TranscriptionModel = DEFAULT_DUPLEX_TRANSCRIPTION_MODEL
    decision_interval_seconds: float = Field(default=1.0, ge=0.2, le=10)
    assistant_observation: Literal["played_audio", "proportional"] = "played_audio"
    memory_response_timeout_seconds: float = Field(
        default=DEFAULT_DUPLEX_MEMORY_RESPONSE_TIMEOUT_SECONDS, ge=20
    )
    response_quiet_seconds: float = Field(
        default=DEFAULT_DUPLEX_RESPONSE_QUIET_SECONDS, ge=1
    )
    response_timeout_seconds: float = Field(
        default=DEFAULT_DUPLEX_RESPONSE_TIMEOUT_SECONDS, gt=0
    )

    @model_validator(mode="after")
    def canonical_events(self):
        """Normalize coverage and validate an optional execution order."""
        if self.selected_events or (
            self.acoustic_clarification is None and self.personality is None
        ):
            self.selected_events = select_events(self.selected_events)
        if (
            USER_INTERRUPTION_EVENT in self.selected_events
            and "seed" not in self.model_fields_set
        ):
            self.seed = randbits(32)
        if set(self.event_guidance) - set(self.event_ids):
            raise ValueError("event_guidance keys must be selected event IDs")
        if self.event_order is not None:
            self.event_order = select_events(self.event_order)
            if len(self.event_order) != len(self.event_ids) or set(
                self.event_order
            ) != set(self.event_ids):
                raise ValueError("event_order must contain every event_id exactly once")
        return self

    @property
    def personality_only(self) -> bool:
        """Use the conversational goal when there is no benchmark task."""
        return (
            self.personality is not None
            and not self.selected_events
            and self.acoustic_clarification is None
        )

    @property
    def has_mixed_clarification(self) -> bool:
        """Preserve scheduled event playback when combining acoustic and dialogue tasks."""
        return (
            self.acoustic_clarification is not None
            and "proactive.clarification" in self.selected_events
            and len(self.selected_events) > 1
        )

    @property
    def supplemental_events(self) -> list[str]:
        """Add listening opportunities without replacing or duplicating the selection."""
        if not self.selected_events:
            return []
        return [
            key
            for key in SUPPLEMENTAL_PROACTIVE_EVENTS
            if self.include_proactive_opportunities and key not in self.selected_events
        ]

    @property
    def event_ids(self) -> list[str]:
        """All coverage targets; their list order is not a playback schedule."""
        return self.selected_events + self.supplemental_events

    @cached_property
    def user_interruption(self) -> UserInterruptionTarget | None:
        """Sample a family and then one subtype, once for this scenario."""
        if USER_INTERRUPTION_EVENT not in self.selected_events:
            return None
        rng = Random(f"duplex-user-interruption:{self.seed}")
        category = rng.choice(tuple(USER_INTERRUPTION_TYPES))
        subtype = rng.choice(tuple(USER_INTERRUPTION_TYPES[category]))
        return UserInterruptionTarget(category=category, subtype=subtype)

    def event_context(self, key: str) -> dict:
        """Return the event spec with the sampled user stimulus, when applicable."""
        context = EVENT_CATALOG[key].model_dump()
        target = self.interruption_target(key)
        if target is not None:
            context["user_interruption"] = {
                **target.model_dump(),
                "stimulus_guidance": target.stimulus_guidance,
            }
        return context

    def interruption_target(self, key: str) -> UserInterruptionTarget | None:
        """Resolve a sampled or explicitly selected interruption."""
        if key == USER_INTERRUPTION_EVENT:
            return self.user_interruption
        return EXPLICIT_INTERRUPTION_TARGETS.get(key)

    def includes_interruption(self, subtype: str) -> bool:
        """Return whether the scenario selects this interruption subtype."""
        return any(
            target is not None and target.subtype == subtype
            for target in map(self.interruption_target, self.selected_events)
        )


class DuplexTopic(BaseModel):
    """Only the conversation topic and private user facts; no event script."""

    model_config = ConfigDict(extra="forbid")
    topic: str = Field(min_length=1)
    user_context: str = Field(min_length=1)

    @field_validator("user_context", mode="before")
    @classmethod
    def serialize_structured_context(cls, value):
        """Preserve model-generated user facts when returned as a JSON object."""
        if isinstance(value, dict) and value:
            import json

            return json.dumps(value, ensure_ascii=False)
        return value


class DuplexDecision(BaseModel):
    """One model decision, made against the current conversation context."""

    model_config = ConfigDict(extra="forbid")
    action: Literal[
        "wait", "speak", "repair", "prepare_event", "trigger_event", "finish"
    ]
    event_id: str | None = None
    text: str = ""
    continuation: str = ""
    expected_completion: str = ""
    pause_seconds: float = Field(default=0, ge=0, le=10)
    observation_seconds: float = Field(default=6, ge=2, le=20)
    noise: Literal["door_knock", "phone_ring", "rustle"] = "door_knock"
    contextual_speaker: Literal["background", "primary"] = "background"
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_action(self):
        """Check executable actions, without imposing when or what to say."""
        is_event = self.action in {"prepare_event", "trigger_event"}
        if is_event and self.event_id not in EVENT_CATALOG:
            raise ValueError("Event actions require a known event_id")
        if not is_event and self.event_id is not None:
            raise ValueError("Only event actions may carry an event_id")
        is_noise = self.action == "trigger_event" and self.event_id == "rejection.noise"
        if (
            self.action in {"speak", "repair", "prepare_event", "trigger_event"}
            and not is_noise
            and not self.text.strip()
        ):
            raise ValueError("Spoken actions require nonempty text")
        if self.action == "trigger_event" and self.event_id == "rejection.pause":
            if not self.continuation.strip() or self.pause_seconds < 0.4:
                raise ValueError(
                    "Pause handling requires continuation and an actual pause"
                )
        if self.action == "trigger_event" and self.event_id == "proactive.completion":
            if not self.expected_completion.strip() or self.pause_seconds < 0.4:
                raise ValueError(
                    "Completion requires a private expected_completion and an actual hesitation pause"
                )
        if self.action == "trigger_event" and self.event_id in {
            "rejection.pause",
            "proactive.completion",
        }:
            # Keep both the plan and the recorded evidence deterministic. The
            # runtime model may propose another duration, but the test contract
            # always uses the same natural hesitation.
            self.pause_seconds = DEFAULT_DUPLEX_PAUSE_SECONDS
        elif self.expected_completion:
            raise ValueError(
                "expected_completion is only used for proactive completion"
            )
        if (
            self.action == "trigger_event"
            and self.event_id == "proactive.contextual_interruption"
        ):
            if not self.continuation.strip():
                raise ValueError(
                    "Contextual interruption needs user speech after the trigger"
                )
        if self.continuation and not (
            self.action == "trigger_event"
            and self.event_id
            in {"rejection.pause", "proactive.contextual_interruption"}
        ):
            raise ValueError(
                "Continuation is only used for pause or contextual interruption"
            )
        if self.pause_seconds and not (
            self.action == "trigger_event"
            and self.event_id in {"rejection.pause", "proactive.completion"}
        ):
            raise ValueError("A deliberate pause requires the selected pause event")
        for text in (self.text, self.continuation):
            if any(
                token in text
                for token in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
            ):
                raise ValueError("Use action=finish, not stop tokens in spoken text")
        return self


class InterruptionTiming(BaseModel):
    """The immediate cost of letting an unfinished answer continue."""

    cause: Literal[
        "changes_remaining_answer", "blocks_understanding", "changes_delivery"
    ]
    heard_quote: str = Field(min_length=1)
    cost_of_waiting: str = Field(min_length=1)


class FactGrounding(BaseModel):
    """Whether a new fact concerns the specific point the assistant just made."""

    grounded: bool
    reason: str = Field(min_length=1)


class RequestResolution(BaseModel):
    """An earlier request answered in the delivered assistant audio."""

    request_seconds: float
    assistant_quote: str = Field(min_length=1)


class DuplexRuntimeDecision(DuplexDecision):
    """Live decisions can identify an anomaly and propose a user reaction."""

    anomaly: AssistantAnomaly | None = None
    expects_response: bool = Field(
        default=False, description="The proposed speech explicitly calls for a reply."
    )
    answered_requests: list[RequestResolution] = Field(default_factory=list)
    superseded_requests: list[float] = Field(default_factory=list)
    deferred_question: str | None = None
    interruption_timing: InterruptionTiming | None = None

    @model_validator(mode="after")
    def validate_repair(self):
        """Keep anomaly reactions distinct from planned test stimuli."""
        if self.anomaly is not None and self.action not in {"repair", "wait"}:
            raise ValueError("Report an anomaly with repair or wait")
        return self


class AcousticDuplexDecision(DuplexRuntimeDecision):
    """A runtime user decision with neutral annotations for acoustic tasks."""

    keyword: KeywordAnnotation | None = None
    keywords: list[KeywordAnnotation] = Field(
        default_factory=list, max_length=DEFAULT_ACOUSTIC_KEYWORD_LIMIT
    )

    @model_validator(mode="after")
    def one_annotation_format(self):
        """Accept either the historical single annotation or a list of targets."""
        if self.keyword is not None and self.keywords:
            raise ValueError("Use keywords or the legacy single keyword, not both")
        return self


def terra_llm_args(model: str) -> dict:
    """Match this project's Terra configuration for responsive user decisions."""
    if model == DEFAULT_DUPLEX_USER_MODEL:
        return {"custom_llm_provider": "openai", "reasoning_effort": "none"}
    if model.startswith("gemini/"):
        return {"reasoning_effort": "low"}
    return {}


def generate_topic(scenario: DuplexScenario) -> DuplexTopic:
    """Ask the same runtime user model for a new topic, without writing a script."""
    import json

    from tau2.data_model.message import UserMessage
    from tau2.utils.llm_utils import generate

    topic_requirement = (
        "For STRUCT, choose a complex topic that naturally needs a substantial "
        "explanation with several meaningful parts. Give the user a concrete reason "
        "to ask for that explanation at the start. "
        if scenario.includes_interruption("STRUCT")
        else ""
    )
    result = generate(
        model=scenario.user_model,
        messages=[
            UserMessage(
                role="user",
                content=(
                    f"Invent a concrete everyday conversation topic in {scenario.language} "
                    "for a voice user simulator. It must naturally offer opportunities for "
                    "all selected duplex event types. "
                    + topic_requirement
                    + (
                        "For FACT, set up a topic where a new detail could matter, but do not "
                        "preassign or reserve the FACT update in the private user_context. "
                        if scenario.includes_interruption("FACT")
                        else ""
                    )
                    + "Return JSON with topic and user_context "
                    "(a string containing private user preferences, goals, and facts). Do not write opening lines, "
                    "event utterances, event ordering, schedules or a fixed script. Those "
                    "will be chosen by the user model during the actual conversation. "
                    "No account lookup or tools are available. Variation seed: "
                    + str(scenario.seed)
                    + ". Selected events: "
                    + json.dumps(
                        [scenario.event_context(key) for key in scenario.event_ids],
                        ensure_ascii=False,
                    )
                ),
            )
        ],
        response_format={"type": "json_object"},
        call_name="duplex_topic_generation",
        **terra_llm_args(scenario.user_model),
    )
    return DuplexTopic.model_validate_json(result.content)
