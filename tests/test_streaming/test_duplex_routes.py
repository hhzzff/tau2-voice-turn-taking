"""Duplex benchmark route selection at the outgoing provider transports."""

import json

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from experiments.tau_voice.duplex_bench import build_parser


@pytest.mark.parametrize(
    "gateway,agent_route,event",
    [
        (False, None, "rejection.noise"),
        (True, None, "rejection.noise"),
        (False, "modelhub", "rejection.noise"),
        (False, None, "proactive.backchannel"),
        (False, None, "proactive.backchannel,rejection.noise"),
    ],
)
def test_benchmark_topic_uses_selected_channel(
    tmp_path, monkeypatch, gateway, agent_route, event
):
    """Both keys and a stale SDK base URL must not decide a trial's channel."""
    monkeypatch.setenv("TERUMI_BT_AK", "fixture-internal")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-official")
    monkeypatch.setenv("OPENAI_API_BASE", "https://unused.invalid")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    requests = []

    def send(client, request, **kwargs):
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "fake-topic",
                "model": json.loads(request.content)["model"],
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "{}"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    argv = [
        "run",
        "--events",
        event,
        "--output",
        str(tmp_path),
        "--judge-model",
        "gpt-4.1-mini",
    ]
    if gateway:
        argv.append("--byted-gateway")
    else:
        argv.extend(["--user-model", "openai/gpt-4o-mini"])
    if agent_route:
        argv.extend(["--agent-route", agent_route])
    args = build_parser().parse_args(argv)
    # The deliberately incomplete topic response ends the trial before synthesis.
    with pytest.raises(ValidationError):
        args.func(args)
    assert len(requests) == 1
    req = requests[0]
    saved = json.loads((tmp_path / "run_config.json").read_text())
    assert saved["audio_native_config"]["tick_duration_seconds"] == 0.1
    if gateway:
        assert req.url.host == "aidp.bytedance.net"
        assert req.headers["api-key"] == "fixture-internal"
        assert json.loads(req.content)["model"] == "gpt-6.1-terra"
        assert json.loads(req.content)["reasoning_effort"] == "none"
        assert saved["route"] == "modelhub"
    else:
        assert req.url.host == "api.openai.com"
        assert req.headers["authorization"] == "Bearer fixture-official"
        assert saved["route"] == "official"
    assert saved["audio_native_config"]["byted_gateway"] is (
        gateway or agent_route == "modelhub"
    )
    if not gateway:
        # Supplemental opportunities must not change the other turns' TTS.
        assert saved["tts_provider"] == "volcengine"
        assert saved["backchannel_tts"] == dict(
            provider="elevenlabs",
            model="eleven_flash_v2_5",
            voice="EXAVITQu4vr4xnSDxMaL",
        )
    else:
        assert "backchannel_tts" not in saved
    assert saved["judge_model"] == "gpt-4.1-mini"
    assert all("fixture-" not in f.read_text() for f in tmp_path.rglob("*.json"))


def test_isolated_backchannel_uses_elevenlabs_without_switching_voices():
    from experiments.tau_voice.duplex_bench import _resolve_voice_options
    from tau2.user.duplex_events import DuplexScenario

    args = build_parser().parse_args(
        [
            "run",
            "--events",
            "proactive.backchannel",
            "--no-proactive-opportunities",
        ]
    )
    plan = DuplexScenario(
        selected_events=[args.events],
        include_proactive_opportunities=args.proactive_opportunities,
    )
    _resolve_voice_options(args, plan, False)
    assert args.tts_provider == "elevenlabs"
    assert args.tts_model == "eleven_flash_v2_5"
    assert args.primary_voice == "EXAVITQu4vr4xnSDxMaL"


@pytest.mark.parametrize("gateway", [False, True])
def test_native_agent_sends_audio_to_selected_websocket(monkeypatch, gateway):
    import asyncio
    import base64
    from collections import deque

    from websockets.protocol import State

    from tau2.agent.discrete_time_audio_native_agent import DiscreteTimeAudioNativeAgent
    from tau2.data_model.audio import AudioEncoding, AudioFormat, audio_bytes_to_string
    from tau2.data_model.message import UserMessage

    sent, connections = [], []

    class Socket:
        state = State.OPEN

        def __init__(self):
            self.queue = deque(
                [{"type": "session.created", "session": {"id": "test-session"}}]
            )

        async def send(self, value):
            event = json.loads(value)
            sent.append(event)
            if event["type"] == "session.update":
                self.queue.append({"type": "session.updated", "session": {}})

        async def recv(self):
            if self.queue:
                return json.dumps(self.queue.popleft())
            await asyncio.sleep(10)

        async def close(self):
            self.state = State.CLOSED

    async def connect(url, **kwargs):
        connections.append((url, kwargs))
        return Socket()

    monkeypatch.setenv("TERUMI_BT_AK", "secret-native-key")
    monkeypatch.setenv("OPENAI_API_KEY", "official-native-key")
    monkeypatch.setattr("websockets.connect", connect)
    agent = DiscreteTimeAudioNativeAgent(
        tools=[],
        domain_policy="Speak naturally.",
        model="gpt-realtime-2.1",
        byted_gateway=gateway,
        tick_duration_ms=200,
        send_audio_instant=True,
    )
    state = agent.get_init_state()
    try:
        _, state = agent.get_next_chunk(
            state,
            UserMessage(
                role="user",
                content="",
                is_audio=True,
                audio_content=audio_bytes_to_string(bytes([41]) * 1600),
                audio_format=AudioFormat(encoding=AudioEncoding.ULAW, sample_rate=8000),
                contains_speech=True,
            ),
        )
    finally:
        agent.stop(state=state)
    url, options = connections[0]
    assert url == (
        "wss://aidp.bytedance.net/openai/realtime?model=gpt-realtime-2.1"
        if gateway
        else "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1"
    )
    assert options["additional_headers"] == (
        {"Api-Key": "secret-native-key"}
        if gateway
        else {"Authorization": "Bearer official-native-key"}
    )
    audio = b"".join(
        base64.b64decode(item["audio"])
        for item in sent
        if item["type"] == "input_audio_buffer.append"
    )
    assert audio == bytes([41]) * 1600


@pytest.mark.parametrize("gateway", [False, True])
def test_benchmark_user_speaks_and_hears_through_selected_route(
    tmp_path, monkeypatch, gateway
):
    import requests

    from experiments.tau_voice.duplex_bench import build_dynamic_user
    from tau2.data_model.audio import AudioEncoding, AudioFormat, audio_bytes_to_string
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.simulation import AudioNativeConfig
    from tau2.user.duplex_events import DuplexScenario
    from tau2.utils.llm_utils import duplex_text_route

    monkeypatch.setenv("TERUMI_BT_AK", "fixture-internal")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-official")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    samples = (
        (8000 * np.sin(2 * np.pi * 440 * np.arange(24000) / 24000))
        .astype("<i2")
        .tobytes()
    )
    paths = []

    def send(client, request, **kwargs):
        path = request.url.path
        paths.append(path)
        assert request.url.host == (
            "aidp.bytedance.net" if gateway else "api.openai.com"
        )
        if path.endswith("chat/completions"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "d",
                    "model": "gpt-4o-mini",
                    "object": "chat.completion",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "speak",
                                        "text": "Hello",
                                        "reason": "Greet.",
                                    }
                                ),
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )
        if gateway:
            assert request.url.params["ak"] == "fixture-internal"
            if path.endswith("/speech-to-text"):
                assert b"RIFF" in request.read()
                return httpx.Response(200, json={"text": "heard"}, request=request)
            assert path.endswith("/text-to-speech/voice-id")
        else:
            assert request.headers["authorization"] == "Bearer fixture-official"
            assert path.endswith("/audio/speech")
        return httpx.Response(
            200, content=samples, headers={"content-type": "audio/pcm"}, request=request
        )

    def send_whisper(session, request, **kwargs):
        assert request.url == "https://api.openai.com/v1/audio/transcriptions"
        assert request.headers["authorization"] == "Bearer fixture-official"
        assert b"RIFF" in request.body
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"text":"heard"}'
        paths.append("/audio/transcriptions")
        return response

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(requests.Session, "send", send_whisper)
    scenario = DuplexScenario(
        selected_events=["rejection.noise"],
        language="English",
        user_model="gpt-4o-mini",
        topic="Day trip",
        user_context="Meet a friend",
    )
    user = build_dynamic_user(
        scenario,
        tmp_path,
        AudioNativeConfig(),
        "voice-id" if gateway else "nova",
        "other",
        "eleven_multilingual_v2" if gateway else "gpt-4o-mini-tts",
        gateway=gateway,
        tts_provider="elevenlabs" if gateway else "openai",
    )
    state = user.get_init_state()
    quiet = AssistantMessage(role="assistant", content="", contains_speech=False)
    with duplex_text_route("modelhub" if gateway else "official"):
        for _ in range(8):
            sent, state = user.get_next_chunk(state, quiet)
            if sent.contains_speech:
                break
    assert sent.contains_speech and any(sent.get_audio_bytes())
    heard = AssistantMessage(
        role="assistant",
        content="",
        contains_speech=True,
        is_audio=True,
        audio_content=audio_bytes_to_string(samples),
        audio_format=AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000),
    )
    user.perception.observe(heard, 2)
    assert user.perception.history([], 3)[0]["text"] == "heard"
    assert len(paths) == 3


def test_full_rejection_run_budgets_nine_opportunities(tmp_path, monkeypatch):
    """The default trial budget includes both states of each dual-state task."""
    from experiments.tau_voice import duplex_bench

    def stop_before_synthesis(*args, **kwargs):
        raise RuntimeError("budget saved")

    monkeypatch.setattr(duplex_bench, "generate_topic", stop_before_synthesis)
    args = build_parser().parse_args(
        [
            "run",
            "--events",
            "rejection.pause,rejection.backchannel,rejection.noise,rejection.third_party,"
            "rejection.talking_to_others,rejection.contextual",
            "--no-proactive-opportunities",
            "--output",
            str(tmp_path),
            "--background-voice",
            "background",
        ]
    )
    with pytest.raises(RuntimeError, match="budget saved"):
        args.func(args)
    saved = json.loads((tmp_path / "run_config.json").read_text())
    assert saved["audio_native_config"]["max_steps_seconds"] == 735
