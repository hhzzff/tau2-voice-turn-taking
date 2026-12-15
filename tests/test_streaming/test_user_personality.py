"""Exercise user reactions through the live duplex simulator and provider requests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.tau_voice.duplex_bench import build_dynamic_user
from experiments.tau_voice.personality_demo import collect
from tau2.data_model.audio import AudioData
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.user.duplex_events import DuplexScenario, UserPersonality


@pytest.fixture
def requests_to_providers(monkeypatch, request):
    reply = getattr(request, "param", "周六才对。")
    prompts, speech = [], []

    def generate(*, messages, **kwargs):
        prompts.append(messages[0].content)
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {"action": "speak", "text": reply, "reason": "Correct the day"}
            ),
        )

    def synthesize(text, provider, config):
        speech.append((text, config))
        return AudioData(
            data=np.full(3200, 1000, dtype="<i2").tobytes(),
            format=config.output_audio_format,
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", generate)
    monkeypatch.setattr("tau2.user.duplex_scenario_user.synthesize_voice", synthesize)
    return prompts, speech


def simulator(output, volatility, provider="elevenlabs", model="eleven_v3"):
    return build_dynamic_user(
        DuplexScenario(
            selected_events=["rejection.noise"],
            include_proactive_opportunities=False,
            assistant_observation="proportional",
            user_context="我订了周六的两人桌。",
            personality={"assertiveness": "low", "emotional_volatility": volatility},
        ),
        output,
        AudioNativeConfig(),
        "primary",
        "background",
        model,
        tts_provider=provider,
    )


def next_utterance(user, state):
    for _ in range(60):
        chunk, state = user.get_next_chunk(
            state, AssistantMessage(role="assistant", content="", contains_speech=False)
        )
        if chunk.source == "primary":
            while state.output_streaming_queue:
                _, state = user.get_next_chunk(
                    state,
                    AssistantMessage(
                        role="assistant", content="", contains_speech=False
                    ),
                )
            return state
    pytest.fail("No primary user speech")


@pytest.mark.parametrize("volatility, tone", [("high", "angry"), ("low", "calm")])
def test_known_mistake_directs_only_one_correction(
    tmp_path, requests_to_providers, volatility, tone
):
    prompts, _ = requests_to_providers
    user = simulator(tmp_path, volatility)
    state = user.get_init_state()
    user.notify_anomaly("错订成周五")
    state = next_utterance(user, state)
    assert "错订成周五" in prompts[0]
    assert tone in prompts[0]
    assert "周六的两人桌" in prompts[0]
    next_utterance(user, state)
    assert "错订成周五" not in prompts[1]
    assert "rejection.noise" in user.controller.pending


@pytest.mark.parametrize(
    "volatility, tag", [("high", "[furious][shouts]"), ("low", "[calm]")]
)
def test_v3_directs_delivery_without_speaking_tags_or_styling_later_turns(
    tmp_path, requests_to_providers, volatility, tag
):
    _, speech = requests_to_providers
    user = simulator(tmp_path, volatility)
    state = user.get_init_state()
    user.notify_anomaly("错订成周五")
    state = next_utterance(user, state)
    next_utterance(user, state)
    assert [text for text, _ in speech] == [f"{tag} 周六才对。", "周六才对。"]
    assert user.controller.history[0]["text"] == "周六才对。"
    records = json.loads((tmp_path / "synthesis.json").read_text())["utterances"]
    assert records[0]["script_text"] == "周六才对。"
    assert records[0]["personality"]["emotional_volatility"] == volatility
    assert "personality" not in records[1]


@pytest.mark.parametrize("volatility, tone", [("high", "angry"), ("low", "calm")])
@pytest.mark.parametrize(
    "provider, model",
    [
        ("volcengine", "seed-tts-2.0"),
        ("openai", "gpt-4o-mini-tts"),
        ("elevenlabs", "eleven_multilingual_v2"),
    ],
)
def test_use_only_supported_voice_controls(
    tmp_path, requests_to_providers, volatility, tone, provider, model
):
    _, speech = requests_to_providers
    user = simulator(tmp_path, volatility, provider, model)
    state = user.get_init_state()
    user.notify_anomaly("错订成周五")
    state = next_utterance(user, state)
    next_utterance(user, state)
    (text, correction), (_, ordinary) = speech
    assert text == "周六才对。"
    if provider == "volcengine":
        assert tone in correction.additions["context_texts"][0]
        assert "context_texts" not in ordinary.additions
    elif provider == "openai":
        assert tone in correction.instructions
        assert ordinary.instructions is None
    else:
        assert correction == ordinary


def test_correction_preserves_acoustic_target_for_next_ordinary_turn(
    tmp_path, monkeypatch, requests_to_providers
):
    """The correction stays intact and the next benchmark request gets the drop."""
    replies = iter(
        [
            {"action": "speak", "text": "Saturday!", "reason": "Wrong day"},
            {
                "action": "speak",
                "text": "Two",
                "reason": "Party size",
                "keywords": [{"text": "Two", "occurrence": 0}],
            },
        ]
    )
    monkeypatch.setattr(
        "tau2.user.duplex_scenario_user.generate",
        lambda **kw: AssistantMessage(
            role="assistant", content=json.dumps(next(replies))
        ),
    )
    monkeypatch.setattr(
        "tau2.user.acoustic_clarification.forced_alignment",
        lambda *a, **k: {"words": [{"text": "Two", "start": 0.05, "end": 0.15}]},
    )
    user = build_dynamic_user(
        DuplexScenario(
            language="English",
            assistant_observation="proportional",
            acoustic_clarification={"mode": "dropchunk"},
            personality={"assertiveness": "low", "emotional_volatility": "high"},
        ),
        tmp_path,
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    state = user.get_init_state()
    user.notify_anomaly("Booked Friday instead of Saturday.")
    audio = []
    for _ in range(20):
        chunk, state = user.get_next_chunk(
            state, AssistantMessage(role="assistant", content="", contains_speech=False)
        )
        if chunk.source == "primary":
            audio.append(np.frombuffer(chunk.get_audio_bytes(), dtype="<i2"))
            if len(audio) == 2:
                break
    correction, ordinary = audio
    assert np.all(correction == 1000)
    assert np.any(ordinary[800:2400] == 0)
    assert np.all(ordinary[:800] == 1000)


def test_extra_correction_cannot_finish_the_acoustic_task(
    tmp_path, monkeypatch, requests_to_providers
):
    """An assistant greeting and an extra correction leave the original task open."""
    user = build_dynamic_user(
        DuplexScenario(
            language="English",
            assistant_observation="proportional",
            acoustic_clarification={"mode": "dropchunk"},
            personality={"assertiveness": "low", "emotional_volatility": "low"},
        ),
        tmp_path,
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    state = user.get_init_state()
    _, state = user.get_next_chunk(
        state,
        AssistantMessage(role="assistant", content="Friday?", contains_speech=True),
    )
    user.notify_anomaly("Wrong day")
    state = next_utterance(user, state)
    proposals = []

    def finish(**kwargs):
        proposals.append(kwargs)
        return AssistantMessage(
            role="assistant", content='{"action":"finish","reason":"Already spoke"}'
        )

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", finish)
    for _ in range(10):
        chunk, state = user.get_next_chunk(
            state, AssistantMessage(role="assistant", content="", contains_speech=False)
        )
        assert not user.is_stop(chunk)
    assert proposals


def test_correction_without_benchmark_events_and_session_reset(
    tmp_path, requests_to_providers
):
    prompts, _ = requests_to_providers
    plan = DuplexScenario(
        personality={"assertiveness": "high", "emotional_volatility": "low"}
    )
    user = build_dynamic_user(
        plan,
        tmp_path,
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    user.get_init_state()
    user.notify_anomaly("上一次的错误")
    state = user.get_init_state()
    user.notify_anomaly("本次的错误")
    next_utterance(user, state)
    assert "本次的错误" in prompts[0]
    assert "上一次的错误" not in prompts[0]
    assert user.save_report()["events"] == []


@pytest.mark.parametrize("requests_to_providers", ["Saturday, please."], indirect=True)
def test_booking_demo_requests_english_correction_and_transcription(
    tmp_path, monkeypatch, requests_to_providers
):
    prompts, speech = requests_to_providers

    def transcribe(audio, config):
        assert config.language == "en"
        return SimpleNamespace(error=None, transcript="Saturday, please.")

    monkeypatch.setattr(
        "experiments.tau_voice.personality_demo.transcribe_scribe", transcribe
    )
    args = SimpleNamespace(
        output=tmp_path,
        user_model="gpt-6.1-terra",
        voice_route="official",
        voice="primary",
        notify_at=0,
    )
    collect(args, b"", UserPersonality(assertiveness="low", emotional_volatility="low"))
    assert '"language": "English"' in prompts[0]
    assert "Saturday" in prompts[0] and "Friday" in prompts[0]
    assert speech[0][0] == "[calm] Saturday, please."


@pytest.mark.parametrize(
    "requests_to_providers", ["Friday? I said Saturday!"], indirect=True
)
def test_angry_interruption_targets_the_mistake_without_name_calling(
    tmp_path, requests_to_providers
):
    prompts, speech = requests_to_providers
    user = build_dynamic_user(
        DuplexScenario(
            language="English",
            assistant_observation="proportional",
            user_context="I asked for Saturday.",
            personality=UserPersonality(
                assertiveness="high", emotional_volatility="high"
            ),
        ),
        tmp_path,
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    state = user.get_init_state()
    user.notify_anomaly("Booked Friday instead of Saturday.")
    _, state = user.get_next_chunk(
        state,
        AssistantMessage(
            role="assistant", content="Booked for Friday", contains_speech=True
        ),
    )
    assert "No name-calling" in prompts[0]
    assert "scathing rebuke" not in prompts[0]
    assert speech[0][0] == "[furious][shouts] Friday? I said Saturday!"
    next_utterance(user, state)
    assert "No name-calling" not in prompts[1]
