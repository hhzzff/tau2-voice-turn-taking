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
    report = user.save_report()
    assert report["events"] == []
    assert report["frustration"]["total_nodes"] == 0
    assert report["frustration"]["frustration_rate"] is None
    assert report["frustration"]["unresolved_rate"] is None


def test_frustration_counts_planned_nodes_without_waiting_for_coverage(
    tmp_path, requests_to_providers
):
    user = simulator(tmp_path, "high")
    user.get_init_state()
    user.notify_anomaly("Wrong date")
    report = user.save_report()
    stats = report["frustration"]
    assert stats["total_nodes"] == 1
    assert stats["triggered_nodes"] == 0
    assert stats["frustration_rate"] == 0
    assert stats["unresolved_rate"] is None
    assert report["events"] == [
        {"event_id": "rejection.noise", "status": "not_reached"}
    ]


def test_frustration_counts_distinct_nodes_and_keeps_the_event_plan(
    tmp_path, requests_to_providers
):
    scenario = DuplexScenario(
        selected_events=["interruption.follow_up", "proactive.clarification"],
        include_proactive_opportunities=False,
        assistant_observation="proportional",
        personality={"assertiveness": "low", "emotional_volatility": "low"},
    )
    user = build_dynamic_user(
        scenario,
        tmp_path,
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    state = user.get_init_state()
    original = user.save_report()
    with pytest.raises(ValueError, match="node_id"):
        user.notify_anomaly("Ambiguous node")
    for mistake in ["Wrong date", "Still Friday"]:
        user.notify_anomaly(mistake, node_id="interruption.follow_up")
        state = next_utterance(user, state)
    report = user.save_report()
    stats = report["frustration"]
    assert stats["total_nodes"] == 2
    assert stats["triggered_nodes"] == 1
    assert stats["frustration_rate"] == 0.5
    assert stats["pending_nodes"] == 1
    assert stats["unresolved_rate"] == 0
    assert report["events"] == original["events"]
    assert report["observed_event_order"] == []
    corrections = stats["nodes"]["interruption.follow_up"]["corrections"]
    assert [row["mistake"] for row in corrections] == ["Wrong date", "Still Friday"]
    assert corrections[0]["audio_file"] == "synthesized_audio/0001.wav"
    assert corrections[0]["tone"] == "calm"
    assert json.loads((tmp_path / "events.json").read_text())["frustration"] == stats
    user.get_init_state()
    assert user.save_report()["frustration"]["triggered_nodes"] == 0


def test_unresolved_rate_counts_only_nodes_still_failing_after_three_repairs(
    tmp_path, requests_to_providers
):
    # One selected node plus both supplemental opportunities are preplanned.
    plan = DuplexScenario(
        selected_events=["interruption.follow_up"],
        assistant_observation="proportional",
        personality={"assertiveness": "high", "emotional_volatility": "high"},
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
    state = user.get_init_state()
    failing, recovered = "interruption.follow_up", "proactive.completion"
    for node_id in (failing, recovered):
        user.notify_anomaly("Wrong day", node_id=node_id)
        state = next_utterance(user, state)
        user.record_repair_result(node_id, resolved=False)
        user.record_repair_result(node_id, resolved=False)

    partial = user.save_report()["frustration"]
    assert partial["pending_nodes"] == 2
    assert partial["unresolved_nodes"] == 0
    assert partial["unresolved_rate"] == 0
    user.record_repair_result(failing, resolved=False)
    user.record_repair_result(recovered, resolved=True)
    stats = user.save_report()["frustration"]
    assert stats["frustration_rate"] == pytest.approx(2 / 3)
    assert stats["unresolved_rate"] == 0.5
    assert stats["unresolved_nodes"] == stats["resolved_nodes"] == 1
    assert stats["pending_nodes"] == 0
    assert stats["nodes"][failing]["status"] == "unresolved"
    assert stats["nodes"][recovered]["status"] == "resolved"
    assert stats["nodes"][recovered]["repair_results"] == [False, False, True]
    assert partial["nodes"][failing]["status"] == "pending"


@pytest.mark.parametrize("results", [[True], [False, False, False]])
def test_repair_results_require_a_triggered_open_node(
    tmp_path, requests_to_providers, results
):
    user = simulator(tmp_path, "high")
    state = user.get_init_state()
    node = "rejection.noise"
    with pytest.raises(ValueError, match="Unknown"):
        user.notify_anomaly("Wrong day", node_id="other")
    user.notify_anomaly("Wrong day")
    with pytest.raises(ValueError, match="triggered"):
        user.record_repair_result(node, resolved=False)
    next_utterance(user, state)
    with pytest.raises(TypeError):
        user.record_repair_result(node, resolved="false")
    for outcome in results:
        user.record_repair_result(node, resolved=outcome)
    with pytest.raises(ValueError, match="closed"):
        user.record_repair_result(node, resolved=True)
    stats = user.save_report()["frustration"]
    assert stats["nodes"][node]["repair_results"] == results
    assert stats["unresolved_rate"] == (0 if results[-1] else 1)


def test_micro_frustration_pools_saved_node_counts_across_unequal_queues(
    tmp_path, requests_to_providers
):
    from tau2.user.duplex_frustration import summarize_frustration

    short = simulator(tmp_path / "short", "high")
    state = short.get_init_state()
    short.notify_anomaly("Wrong date")
    next_utterance(short, state)
    for _ in range(3):
        short.record_repair_result("rejection.noise", resolved=False)
    short.save_report()

    long = build_dynamic_user(
        DuplexScenario(
            selected_events=["rejection.noise"],
            assistant_observation="proportional",
            personality={"assertiveness": "high", "emotional_volatility": "low"},
        ),
        tmp_path / "long",
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )
    state = long.get_init_state()
    for node in ["rejection.noise", "proactive.completion"]:
        long.notify_anomaly("Wrong day", node_id=node)
        state = next_utterance(long, state)
        long.record_repair_result(node, resolved=True)
    long.save_report()

    reports = [
        json.loads((tmp_path / name / "events.json").read_text())
        for name in ("short", "long")
    ]
    stats = summarize_frustration(reports)
    assert stats["total_nodes"] == 4
    assert stats["triggered_nodes"] == 3
    assert stats["unresolved_nodes"] == 1
    assert stats["frustration_rate"] == 0.75
    assert stats["unresolved_rate"] == pytest.approx(1 / 3)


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


def test_personality_alone_requires_an_exchange_before_finishing(
    tmp_path, monkeypatch, requests_to_providers
):
    """Even an eager finish proposal must leave time for the user's request and reply."""
    prompts, _ = requests_to_providers
    user = build_dynamic_user(
        DuplexScenario(
            language="English",
            assistant_observation="proportional",
            user_context="Book a table for Saturday.",
            personality={"assertiveness": "low", "emotional_volatility": "high"},
        ),
        tmp_path,
        AudioNativeConfig(),
        "primary",
        "background",
        "eleven_v3",
        tts_provider="elevenlabs",
    )

    def propose(*, messages, **kwargs):
        prompts.append(messages[0].content)
        action = {"action": "finish", "reason": "No events pending"}
        if len(prompts) == 2:
            action = {"action": "speak", "text": "Saturday, please.", "reason": "Book"}
        return AssistantMessage(role="assistant", content=json.dumps(action))

    monkeypatch.setattr("tau2.user.duplex_scenario_user.generate", propose)
    quiet = AssistantMessage(role="assistant", content="", contains_speech=False)
    state = user.get_init_state()
    assert user.save_report()["status"] == "no_conversation"
    first, state = user.get_next_chunk(state, quiet)
    assert not user.is_stop(first)
    assert "finish at the next quiet moment" not in prompts[0]
    state = next_utterance(user, state)
    for _ in range(10):
        chunk, state = user.get_next_chunk(state, quiet)
        assert not user.is_stop(chunk)
    assert len(prompts) >= 3
    assert user.save_report()["status"] == "no_conversation"
    reply = AssistantMessage(
        role="assistant", content="Booked Saturday.", contains_speech=True
    )
    _, state = user.get_next_chunk(state, reply)
    assert user.save_report()["status"] == "incomplete"
    for _ in range(20):
        chunk, state = user.get_next_chunk(state, quiet)
        if user.is_stop(chunk):
            assert user.save_report()["status"] == "complete"
            return
    pytest.fail("Could not finish after the booking was confirmed")
