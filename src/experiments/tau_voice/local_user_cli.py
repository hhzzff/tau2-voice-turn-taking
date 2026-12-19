"""Dependency-light registration for the optional local-user experiment."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING

from tau2.config import DEFAULT_LOCAL_USER_TARGET_MODEL

if TYPE_CHECKING:
    from experiments.tau_voice.local_user.config import LocalUserConfig


def load_config(args: argparse.Namespace) -> "LocalUserConfig":
    """Validate file settings, with an explicit ASR path overriding the file."""
    from experiments.tau_voice.local_user.config import LocalUserConfig

    values = json.loads(args.config.read_text()) if args.config else {}
    if args.config:
        if "persona_file" in values:
            values["persona_file"] = args.config.parent / values["persona_file"]
        feedback = values.get("backchannel", {})
        if feedback.get("manifest_path"):
            feedback["manifest_path"] = args.config.parent / feedback["manifest_path"]
    if getattr(args, "persona", None):
        values["persona_file"] = args.persona
    if getattr(args, "observation_mode", None):
        values["observation_mode"] = args.observation_mode
    if args.asr_model_path is not None:
        if values.get("asr") is None:
            values["asr"] = {}
        values["asr"]["model_path"] = args.asr_model_path
    return LocalUserConfig.model_validate(values)


def _run(args: argparse.Namespace) -> int:
    from experiments.tau_voice.local_user_bench import run_suite

    return asyncio.run(run_suite(args))


def add_parser(commands: argparse._SubParsersAction) -> None:
    """Register options without importing optional ASR or audio libraries."""
    parser = commands.add_parser(
        "local", help="Run controlled local-user scenes on continuous real clocks"
    )
    parser.add_argument(
        "--scenes",
        help="Comma-separated IDs; defaults to scenes compatible with the configured voice, language and feedback",
    )
    parser.add_argument(
        "--persona",
        type=Path,
        help="UTF-8 Markdown card (overrides config.persona_file)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Inspect the effective persona, voice and scenes offline",
    )
    parser.add_argument(
        "--output", type=Path, help="New trial directory (required for live runs)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON LocalUserConfig for ASR and local service settings",
    )
    parser.add_argument(
        "--observation-mode",
        choices=["auto", "native", "asr"],
        help="Prefer playback-aligned output text (auto, default), require native text, or force local ASR",
    )
    parser.add_argument(
        "--asr-model-path",
        type=Path,
        help="X-ASR weights for auto fallback or forced asr mode",
    )
    parser.add_argument("--model", default=DEFAULT_LOCAL_USER_TARGET_MODEL)
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="Override each selected scene's real deadline; recorded in case.json",
    )
    parser.add_argument(
        "--target-max-output-tokens",
        type=int,
        help="Override target output cap; recorded in case.json and session acknowledgement",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.set_defaults(func=_run)
