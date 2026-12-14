"""Exercise user reactions through the live duplex simulator and provider requests."""

import json

import numpy as np
import pytest

from experiments.tau_voice.duplex_bench import build_dynamic_user
from tau2.data_model.audio import AudioData
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import AudioNativeConfig
from tau2.user.duplex_events import DuplexScenario


@pytest.fixture
def requests_to_providers(monkeypatch):
    prompts, speech = [], []

    def generate(*, messages, **kwargs):
        prompts.append(messages[0].content)
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {"action": "speak", "text": "周六才对。", "reason": "纠正日期"}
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
