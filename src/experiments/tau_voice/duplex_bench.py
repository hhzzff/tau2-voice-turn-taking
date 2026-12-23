"""Prepare, execute and score a selected subset of duplex events.

Specify only event types. Terra generates a topic, then chooses the event,
timing and content during the live conversation. Preparation saves policy only.
"""

import argparse
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from tau2.user.acoustic_clarification import AcousticClarificationConfig
from tau2.user.duplex_events import (
    EVENT_CATALOG,
    DuplexScenario,
    generate_topic,
)


@contextmanager
def conversation_environment(language):
    """Scope existing free-conversation hooks without exposing the private plan."""
    updates = {
        "TAU2_DISABLE_DOMAIN_TOOLS": "1",
        "TAU2_FREE_CONVERSATION_USER_INSTRUCTIONS": "Private dynamic voice conversation.",
        "TAU2_FREE_CONVERSATION_AGENT_POLICY": (
            "You are a helpful voice assistant having an ordinary conversation. "
            f"Speak {language}. Respond naturally to the user."
        ),
        "TAU2_CONTEXTUAL_TURN_TAKING_PLAN": "",
        "TAU2_INTERRUPT_EXPERIMENT_SEQUENCE": "",
        "TAU2_INTERRUPT_EXPERIMENT_TYPE": "",
    }
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _load_scenario(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    # Historical recordings must not acquire opportunities that were never run.
    data.setdefault("include_proactive_opportunities", False)
    return DuplexScenario.model_validate(data)


def _acoustic_config(args, current=None):
    """Apply the same acoustic options and validation for prepare and run."""
    if args.acoustic_clarification:
        current = (current or AcousticClarificationConfig()).model_copy(
            update={"mode": args.acoustic_clarification}
        )
    if args.dns_noise_path:
        if current is None:
            raise ValueError("--dns-noise-path requires an acoustic task")
        current.noise_path = args.dns_noise_path
    return current


def prepare(args):
    """Save event types and options, without event content, ordering or timing."""
    if args.output.exists():
        raise FileExistsError(f"Scenario already exists: {args.output}")
    scenario = DuplexScenario(
        selected_events=[
            value.strip() for value in (args.events or "").split(",") if value.strip()
        ],
        acoustic_clarification=_acoustic_config(args),
        seed=args.seed,
        language=args.language,
        user_model=args.user_model,
        assistant_observation=args.assistant_observation,
        anomaly_detection=args.anomaly_detection,
        include_proactive_opportunities=args.proactive_opportunities,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(scenario.model_dump_json(indent=2), encoding="utf-8")
    print(f"Prepared event policy (no API calls or fixed script): {args.output}")
    return 0


def prepare_agenda(args):
    """Freeze an editable task projection before starting any voice services."""
    from tau2.user.duplex_agenda import compile_agenda, generate_agenda

    scenario = _load_scenario(args.scenario)
    data = scenario.model_dump()
    if args.output.exists():
        raise FileExistsError(f"Scenario already exists: {args.output}")
    if args.planner_no_thinking and not args.planner_model:
        raise ValueError("--planner-no-thinking requires --planner-model")
    if args.planner_model:
        data["task_agenda"] = generate_agenda(
            scenario, args.planner_model, no_thinking=args.planner_no_thinking
        )
    elif args.tasks:
        data["task_agenda"] = json.loads(args.tasks.read_text(encoding="utf-8"))
        if data["task_agenda"] is None:
            raise ValueError("Expected a task agenda object")
    elif scenario.task_agenda is None:
        data["task_agenda"] = compile_agenda(scenario)
    prepared = DuplexScenario.model_validate(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(prepared.model_dump_json(indent=2) + "\n")
    print(f"Prepared {len(prepared.task_agenda.tasks)} tasks: {args.output}")
    return 0


def _backchannel_only(scenario):
    return (
        scenario.selected_events == ["proactive.backchannel"]
        and scenario.acoustic_clarification is None
    )


def _default_tts_provider(scenario, gateway):
    if gateway or _backchannel_only(scenario):
        return "elevenlabs"
    if scenario.acoustic_clarification is not None:
        return "openai"
    return "volcengine"


def build_dynamic_user(
    scenario,
    output,
    config,
    primary_voice,
    background_voice,
    tts_model,
    gateway=False,
    tts_provider=None,
    x_asr_model_path=None,
):
    """Disable unrelated random effects for attribution to the selected events."""
    from tau2.data_model.audio_effects import (
        ChannelEffectsConfig,
        SourceEffectsConfig,
        SpeechEffectsConfig,
    )
    from tau2.data_model.voice import (
        ElevenLabsTTSConfig,
        OpenAITTSConfig,
        SpeechEnvironment,
        SynthesisConfig,
        TranscriptionConfig,
        VoiceSettings,
        VolcengineTTSConfig,
    )
    from tau2.user.duplex_scenario_user import DuplexUserSimulator

    tts_provider = tts_provider or _default_tts_provider(scenario, gateway)
    if gateway and tts_provider != "elevenlabs":
        raise ValueError("--byted-gateway requires ElevenLabs TTS")
    if tts_provider == "elevenlabs":
        provider_config = ElevenLabsTTSConfig(
            model_id=tts_model,
            voice_id=primary_voice,
            gateway=gateway,
            seed=scenario.seed,
        )
    elif tts_provider == "openai":
        provider_config = OpenAITTSConfig(model=tts_model, voice=primary_voice)
    elif tts_provider == "volcengine":
        provider_config = VolcengineTTSConfig(
            resource_id=tts_model, speaker=primary_voice
        )
    else:
        raise ValueError(f"Unsupported user TTS provider: {tts_provider}")
    settings = VoiceSettings(
        transcription_config=None,
        synthesis_config=SynthesisConfig(
            provider=tts_provider,
            provider_config=provider_config,
            channel_effects_config=ChannelEffectsConfig(enable_frame_drops=False),
            source_effects_config=SourceEffectsConfig(
                enable_background_noise=False, enable_burst_noise=False
            ),
            speech_effects_config=SpeechEffectsConfig(
                enable_dynamic_muffling=False,
                enable_vocal_tics=False,
                enable_non_directed_phrases=False,
                speech_insert_events_per_minute=0,
            ),
        ),
        speech_environment=SpeechEnvironment(
            complexity="control",
            use_llm_backchannel=False,
            telephony_enabled=scenario.acoustic_clarification is None,
        ),
    )
    prefix_recognizer = None
    if x_asr_model_path:
        from experiments.tau_voice.duplex_x_asr import StreamingPrefixASR

        prefix_recognizer = StreamingPrefixASR(x_asr_model_path)
    return DuplexUserSimulator(
        prefix_recognizer=prefix_recognizer,
        scenario=scenario,
        output_dir=output,
        primary_voice=primary_voice,
        background_voice=background_voice,
        tts_model=tts_model,
        perception_config=TranscriptionConfig(
            model="scribe_v1" if gateway else scenario.transcription_model,
            language="zh" if scenario.language == "Chinese" else "en",
            gateway=gateway,
        ),
        instructions=scenario.user_context,
        tools=[],
        llm=scenario.user_model,
        voice_settings=settings,
        chunk_size=config.user_chunk_size,
        tick_duration_seconds=config.tick_duration_seconds,
        use_llm_backchannel=False,
    )


def run(args):
    """Record every topic, runtime and judge request/response for this trial."""
    from tau2.utils.llm_utils import duplex_text_route, llm_log_dir, llm_log_mode

    directory_token = llm_log_dir.set(args.output / "llm_calls")
    mode_token = llm_log_mode.set("all")
    try:
        with duplex_text_route(getattr(args, "route", "official")):
            return _run(args)
    finally:
        llm_log_mode.reset(mode_token)
        llm_log_dir.reset(directory_token)


def _resolve_voice_options(args, scenario, gateway):
    """Resolve and record the voice IDs and model for the selected TTS service."""
    from tau2.config import (
        BYTED_DEFAULT_TTS_MODEL,
        DEFAULT_DUPLEX_BACKCHANNEL_TTS_MODEL,
        DEFAULT_DUPLEX_BACKGROUND_VOICE,
        DEFAULT_DUPLEX_ELEVENLABS_VOICE,
    )
    from tau2.data_model.voice import (
        ElevenLabsTTSConfig,
        OpenAITTSConfig,
        VolcengineTTSConfig,
    )

    args.tts_provider = args.tts_provider or _default_tts_provider(scenario, gateway)
    if gateway and args.tts_provider != "elevenlabs":
        raise ValueError("--byted-gateway requires ElevenLabs TTS")
    if args.tts_provider == "volcengine":
        defaults = VolcengineTTSConfig()
        args.primary_voice = args.primary_voice or defaults.speaker
        args.background_voice = args.background_voice or DEFAULT_DUPLEX_BACKGROUND_VOICE
        args.tts_model = args.tts_model or defaults.resource_id
    elif args.tts_provider == "openai":
        defaults = OpenAITTSConfig()
        args.primary_voice = args.primary_voice or defaults.voice
        args.background_voice = args.background_voice or "onyx"
        args.tts_model = args.tts_model or defaults.model
    else:
        args.primary_voice = args.primary_voice or DEFAULT_DUPLEX_ELEVENLABS_VOICE
        if not args.tts_model:
            if gateway:
                args.tts_model = BYTED_DEFAULT_TTS_MODEL
            elif _backchannel_only(scenario):
                args.tts_model = DEFAULT_DUPLEX_BACKCHANNEL_TTS_MODEL
            else:
                args.tts_model = ElevenLabsTTSConfig().model_id
    if (
        args.tts_provider == "elevenlabs"
        and not args.background_voice
        and set(scenario.selected_events)
        & {"rejection.third_party", "rejection.contextual"}
    ):
        raise ValueError(
            "Provide a distinct available ElevenLabs --background-voice ID for background speaker events"
        )
    args.background_voice = args.background_voice or "unused-background"


def _run(args):
    """Run the runtime user policy and preserve partial evidence on failure."""
    from dotenv import load_dotenv

    from tau2.config import BYTED_DEFAULT_REALTIME_MODEL, resolve_audio_native_model
    from tau2.data_model.simulation import AudioNativeConfig
    from tau2.data_model.tasks import Task, UserScenario
    from tau2.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator
    from tau2.runner.build import build_agent, build_environment
    from tau2.user.completion_evidence import collect_completion_evidence
    from tau2.user.duplex_evaluation import (
        assess_report,
        attach_asr_evidence,
        finalize_acoustic_evidence,
        judge_report,
    )
    from tau2.user.rejection_plan import RejectionPlan
    from tau2.voice.synthesis.conversation_builder import generate_simulation_audio

    load_dotenv()
    scenario = (
        _load_scenario(args.scenario)
        if args.scenario
        else DuplexScenario(
            selected_events=[
                value.strip()
                for value in (args.events or "").split(",")
                if value.strip()
            ],
            acoustic_clarification=_acoustic_config(args),
        )
    )
    if args.scenario:
        scenario.acoustic_clarification = _acoustic_config(
            args, scenario.acoustic_clarification
        )
    if args.user_model:
        scenario.user_model = args.user_model
    if args.language:
        scenario.language = args.language
    if args.assistant_observation:
        scenario.assistant_observation = args.assistant_observation
    if args.anomaly_detection is not None:
        scenario.anomaly_detection = args.anomaly_detection
    if args.proactive_opportunities is not None:
        scenario.include_proactive_opportunities = args.proactive_opportunities
    scenario = DuplexScenario.model_validate(scenario.model_dump())
    x_asr_path = getattr(args, "x_asr_model_path", None)
    if x_asr_path and scenario.assistant_observation != "played_audio":
        raise ValueError("X-ASR requires played_audio observation")
    # Refuse accidental reuse of artifacts, including an interrupted earlier run.
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output directory for a new trial")
    args.output.mkdir(parents=True, exist_ok=True)
    gateway = args.route == "modelhub"
    _resolve_voice_options(args, scenario, gateway)
    agent_route = getattr(args, "agent_route", None) or args.route
    realtime_gateway = agent_route == "modelhub" and args.provider != "open_model"
    if realtime_gateway and (args.provider != "openai" or args.model == "gpt-live-1"):
        raise ValueError("ModelHub realtime supports the OpenAI Realtime protocol")
    config = AudioNativeConfig(
        byted_gateway=realtime_gateway,
        provider=args.provider,
        model=resolve_audio_native_model(
            args.provider,
            args.model or (BYTED_DEFAULT_REALTIME_MODEL if realtime_gateway else None),
        ),
        tick_duration_seconds=args.tick_duration,
        max_steps_seconds=args.max_seconds
        or (60 + 75 * len(RejectionPlan(scenario).missing())),
    )
    (args.output / "scenario.json").write_text(
        scenario.model_dump_json(indent=2), encoding="utf-8"
    )
    (args.output / "run_config.json").write_text(
        json.dumps(
            {
                "audio_native_config": config.model_dump(),
                "primary_voice": args.primary_voice,
                "background_voice": args.background_voice,
                "tts_model": args.tts_model,
                "tts_provider": args.tts_provider,
                "asr_model": "x-asr"
                if x_asr_path
                else ("scribe_v1" if gateway else scenario.transcription_model),
                "route": args.route,
                "agent_route": "native"
                if args.provider == "open_model"
                else agent_route,
                "user_model": scenario.user_model,
                "judge_model": args.judge_model,
                "judge_route": args.judge_route or args.route,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    user = None
    agent = None
    orchestrator = None
    simulation = None
    assessment = None
    try:
        if not scenario.topic and scenario.task_agenda is None:
            topic = generate_topic(scenario)
            scenario.topic = topic.topic
            scenario.user_context = topic.user_context
            (args.output / "scenario.json").write_text(
                scenario.model_dump_json(indent=2), encoding="utf-8"
            )
        with conversation_environment(scenario.language):
            environment = build_environment("mock")
            task = Task(
                id="duplex_event_subset",
                user_scenario=UserScenario(instructions=scenario.user_context),
            )
            user = build_dynamic_user(
                scenario,
                args.output,
                config,
                args.primary_voice,
                args.background_voice,
                args.tts_model,
                gateway=gateway,
                tts_provider=args.tts_provider,
                x_asr_model_path=x_asr_path,
            )
            user.online_judge_model = args.judge_model
            user.online_judge_route = args.judge_route or args.route
            agent = build_agent(
                "discrete_time_audio_native_agent",
                environment,
                audio_native_config=config,
                audio_taps_dir=args.output / "agent_audio"
                if scenario.acoustic_clarification is not None
                or "proactive.completion" in scenario.event_ids
                else None,
            )
            orchestrator = FullDuplexOrchestrator(
                domain="mock",
                agent=agent,
                user=user,
                environment=environment,
                task=task,
                max_steps=config.max_steps_ticks,
                tick_duration_seconds=config.tick_duration_seconds,
                seed=scenario.seed,
            )
            simulation = orchestrator.run()
            (args.output / "simulation.json").write_text(
                simulation.model_dump_json(indent=2), encoding="utf-8"
            )
            generate_simulation_audio(simulation, args.output / "audio")
    except Exception as exc:
        (args.output / "error.json").write_text(
            json.dumps({"error_type": type(exc).__name__}), encoding="utf-8"
        )
        raise
    finally:
        # Save local evidence before any remote judge call can fail or hang.
        if orchestrator is not None and orchestrator.ticks:
            (args.output / "ticks.json").write_text(
                json.dumps(
                    [tick.model_dump(mode="json") for tick in orchestrator.ticks],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            if simulation is None:
                from types import SimpleNamespace

                partial = SimpleNamespace(mode="full_duplex", ticks=orchestrator.ticks)
                generate_simulation_audio(partial, args.output / "audio")
        if agent is not None and scenario.acoustic_clarification is not None:
            (args.output / "agent_input_conversion.json").write_text(
                json.dumps(agent.input_audio_conversions, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if user is not None:
            report = user.save_report()
            if user.perception is not None:
                report = attach_asr_evidence(report, user.perception.snapshots)
                (args.output / "events.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if "proactive.completion" in scenario.event_ids:
                collect_completion_evidence(
                    report,
                    args.output,
                    orchestrator.ticks if orchestrator else [],
                    config.tick_duration_seconds,
                    user.perception_config,
                )
                (args.output / "events.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if scenario.acoustic_clarification is not None:
                reason = (
                    simulation.termination_reason.value
                    if simulation is not None
                    else "run_error"
                )
                report["conversation"] = {
                    "status": "complete"
                    if reason in {"user_stop", "agent_stop"}
                    else "incomplete",
                    "termination_reason": reason,
                }
                report = finalize_acoustic_evidence(
                    scenario,
                    report,
                    args.output,
                    config.tick_duration_seconds,
                    orchestrator.ticks if orchestrator is not None else [],
                    transcription_config=user.perception.config
                    if user.perception is not None
                    else getattr(user, "perception_config", None),
                )
                (args.output / "events.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            assessment = assess_report(scenario, report, config.tick_duration_seconds)
            (args.output / "assessment.json").write_text(
                json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if args.judge_model:
                from tau2.utils.llm_utils import duplex_text_route

                with duplex_text_route(args.judge_route or args.route):
                    assessment = judge_report(
                        scenario, assessment, args.judge_model, reuse_online=True
                    )
            (args.output / "assessment.json").write_text(
                json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    print(f"Saved trajectory, audio, events and assessment: {args.output}")
    return 0 if assessment and assessment["status"] == "complete" else 1


def assess(args):
    """Preserve every reassessment request/response alongside existing evidence."""
    from tau2.utils.llm_utils import duplex_text_route, llm_log_dir, llm_log_mode

    directory_token = llm_log_dir.set(args.output / "llm_calls")
    mode_token = llm_log_mode.set("all")
    try:
        with duplex_text_route(args.judge_route or "official"):
            return _assess(args)
    finally:
        llm_log_mode.reset(mode_token)
        llm_log_dir.reset(directory_token)


def _assess(args):
    """Reassess saved evidence without opening an agent session or synthesizing."""
    from tau2.user.duplex_evaluation import (
        assess_report,
        attach_asr_evidence,
        judge_report,
    )

    scenario = _load_scenario(args.output / "scenario.json")
    report = json.loads((args.output / "events.json").read_text(encoding="utf-8"))
    perception_path = args.output / "perception.json"
    if perception_path.exists():
        perception = json.loads(perception_path.read_text(encoding="utf-8"))
        report = attach_asr_evidence(report, perception["snapshots"])
    config = json.loads((args.output / "run_config.json").read_text(encoding="utf-8"))
    assessment = assess_report(
        scenario, report, config["audio_native_config"]["tick_duration_seconds"]
    )
    if args.judge_model:
        from dotenv import load_dotenv

        load_dotenv()
        assessment = judge_report(scenario, assessment, args.judge_model)
    (args.output / "assessment.json").write_text(
        json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(assessment["summary"], ensure_ascii=False))
    return 0


def _frustration(args):
    """Pool one saved events report per run without contacting a provider."""
    from tau2.user.duplex_frustration import summarize_frustration

    paths = [(run / "events.json").resolve() for run in args.runs]
    if len(set(paths)) != len(paths):
        raise ValueError("Pass each run directory only once")
    summary = summarize_frustration(
        json.loads(path.read_text(encoding="utf-8")) for path in paths
    )
    print(json.dumps({"runs": len(paths), **summary}, indent=2))
    return 0


def build_parser():
    """Expose event selection, preparation, execution and offline assessment."""
    from experiments.tau_voice.local_user_cli import add_parser as add_local_user_parser
    from tau2.config import (
        DEFAULT_DUPLEX_ANOMALY_DETECTION,
        DEFAULT_DUPLEX_TICK_DURATION_SECONDS,
        DEFAULT_DUPLEX_USER_MODEL,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_local_user_parser(commands)
    listing = commands.add_parser("list", help="List supported event IDs")
    listing.set_defaults(
        func=lambda args: print(
            "\n".join(f"{key}\t{spec.label}" for key, spec in EVENT_CATALOG.items())
        )
        or 0
    )
    planning = commands.add_parser(
        "prepare", help="Save event types and runtime options, with no fixed script"
    )
    planning.add_argument(
        "--events",
        help="Comma-separated event subset; execution order is chosen at runtime",
    )
    planning.add_argument(
        "--acoustic-clarification",
        choices=["dropchunk", "dns_noise"],
        help="Degrade one complete primary user utterance; can run without semantic events",
    )
    planning.add_argument(
        "--dns-noise-path", help="DNS WAV file or directory to preload for dns_noise"
    )
    planning.add_argument("--seed", type=int, default=42)
    planning.add_argument(
        "--language", choices=["Chinese", "English"], default="Chinese"
    )
    planning.add_argument("--user-model", default=DEFAULT_DUPLEX_USER_MODEL)
    planning.add_argument(
        "--assistant-observation",
        choices=["played_audio", "proportional"],
        default="played_audio",
        help="Default: transcribe already played assistant audio before Terra decisions",
    )
    planning.add_argument("--output", type=Path, required=True)
    planning.add_argument(
        "--proactive-opportunities",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add assistant backchannel and completion opportunities alongside the selected events",
    )
    planning.set_defaults(func=prepare)
    agenda = commands.add_parser(
        "prepare-agenda", help="Compile a private task agenda from a scenario offline"
    )
    agenda.add_argument("--scenario", type=Path, required=True)
    source_agenda = agenda.add_mutually_exclusive_group()
    source_agenda.add_argument(
        "--planner-model",
        help="Plan tasks from the outline and events with one model call",
    )
    source_agenda.add_argument(
        "--tasks", type=Path, help="JSON opening and tasks keyed by event ID"
    )
    agenda.add_argument(
        "--planner-no-thinking",
        action="store_true",
        help="Use a compatible local chat template with enable_thinking=false",
    )
    agenda.add_argument("--output", type=Path, required=True)
    agenda.set_defaults(func=prepare_agenda)
    execution = commands.add_parser(
        "run", help="Let Terra choose live duplex actions against a voice model"
    )
    for subcommand in (planning, execution):
        subcommand.add_argument(
            "--anomaly-detection",
            action=argparse.BooleanOptionalAction,
            default=DEFAULT_DUPLEX_ANOMALY_DETECTION
            if subcommand is planning
            else None,
            help="Assess played assistant speech without triggering reactions",
        )
    source = execution.add_mutually_exclusive_group()
    source.add_argument("--scenario", type=Path)
    source.add_argument(
        "--events",
        help="Comma-separated event types; no scripted content or trigger timing",
    )
    execution.add_argument(
        "--acoustic-clarification",
        choices=["dropchunk", "dns_noise"],
        help="Enable an acoustic clarification input with optional semantic events",
    )
    execution.add_argument(
        "--dns-noise-path", help="Override DNS preload WAV file or directory"
    )
    execution.add_argument(
        "--output",
        type=Path,
        default=Path("data/simulations")
        / datetime.now().strftime("duplex_%Y%m%d_%H%M%S"),
    )
    execution.add_argument(
        "--user-model",
        help=f"Runtime timing and content model; default {DEFAULT_DUPLEX_USER_MODEL}",
    )
    execution.add_argument(
        "--language",
        choices=["Chinese", "English"],
        help="Conversation language; defaults to the scenario language or Chinese",
    )
    execution.add_argument(
        "--x-asr-model-path",
        type=Path,
        help="Run incremental X-ASR on played audio and use bounded transcript hints",
    )
    execution.add_argument(
        "--assistant-observation",
        choices=["played_audio", "proportional"],
        help="Override scenario perception; default uses ASR of already played audio",
    )
    execution.add_argument(
        "--provider",
        choices=["openai", "gemini", "nova", "xai", "qwen", "doubao", "open_model"],
        default="openai",
    )
    execution.add_argument(
        "--model", help="Default: configured model for the chosen provider"
    )
    execution.add_argument(
        "--tts-provider", choices=["volcengine", "openai", "elevenlabs"]
    )
    execution.add_argument(
        "--primary-voice", help="Primary speaker ID for this TTS provider"
    )
    execution.add_argument("--background-voice", help="Distinct background speaker ID")
    execution.add_argument("--tts-model", help="TTS model or Volcengine resource ID")
    execution.add_argument(
        "--tick-duration",
        type=float,
        default=DEFAULT_DUPLEX_TICK_DURATION_SECONDS,
        help="Simulation tick duration in seconds (default: %(default)s)",
    )
    execution.add_argument("--max-seconds", type=int)
    execution.add_argument(
        "--proactive-opportunities",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override supplemental opportunities; new event selections enable both by default",
    )
    execution.add_argument(
        "--judge-model",
        default=DEFAULT_DUPLEX_USER_MODEL,
        help="Semantic judge; defaults to the project's Terra model",
    )
    execution.add_argument(
        "--no-semantic-judge",
        dest="judge_model",
        action="store_const",
        const=None,
        help="Save timing and transcript evidence for later semantic judging",
    )
    execution.add_argument(
        "--route",
        choices=["official", "modelhub"],
        default="official",
        help="Choose the channel for realtime audio, user text, speech and alignment",
    )
    execution.add_argument(
        "--agent-route",
        choices=["official", "modelhub"],
        help="Override the realtime agent channel independently of the user services",
    )
    execution.add_argument(
        "--byted-gateway",
        dest="route",
        action="store_const",
        const="modelhub",
        help="Alias for --route modelhub",
    )
    execution.add_argument(
        "--judge-route",
        choices=["official", "modelhub"],
        help="Judge channel, defaults to the run channel",
    )
    execution.set_defaults(func=run)
    scoring = commands.add_parser("assess", help="Assess an existing run")
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--judge-model")
    scoring.add_argument("--judge-route", choices=["official", "modelhub"])
    scoring.set_defaults(func=assess)
    frustration = commands.add_parser(
        "frustration",
        help="Compute micro frustration and unresolved rates over saved runs",
    )
    frustration.add_argument(
        "runs", type=Path, nargs="+", help="Run directories containing events.json"
    )
    frustration.set_defaults(func=_frustration)
    return parser


def main():
    """Run the selected command."""
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
