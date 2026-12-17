"""Acoustic-only and mixed scenarios through the public benchmark."""

import json

from experiments.tau_voice.duplex_bench import build_parser
from tau2.user.duplex_events import DuplexScenario


def test_prepare_preserves_selected_and_supplemental_event_denominators(tmp_path):
    for events, expected in [
        ([], []),
        (
            ["--events", "interruption.user"],
            ["interruption.user", "proactive.backchannel", "proactive.completion"],
        ),
    ]:
        scenario_path = tmp_path / f"scenario-{len(expected)}.json"
        args = build_parser().parse_args(
            [
                "prepare",
                "--acoustic-clarification",
                "dropchunk",
                "--output",
                str(scenario_path),
                *events,
            ]
        )
        args.func(args)
        scenario = DuplexScenario.model_validate(json.loads(scenario_path.read_text()))
        assert scenario.event_ids == expected
        assert scenario.acoustic_clarification.mode == "dropchunk"
