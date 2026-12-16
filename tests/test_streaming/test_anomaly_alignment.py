"""Replay delivered audio and fallible ASR through the streaming user."""

import json

from .anomaly_fixtures import agent, providers, simulator


def tick(text="", *, value=1000, uid="reply", truncated=False):
    """Use quarter-second frames for the playback boundary checks."""
    return agent(text, value=value, uid=uid, truncated=truncated, tick_seconds=0.25)


def replay(tmp_path, monkeypatch, ticks, transcripts):
    """Flag Friday only when the assistant's wording reaches the user."""

    def propose(payload):
        response = {"action": "wait", "reason": "listen"}
        if "observation" in payload["decision_schema"]["properties"]:
            response["observation"] = (
                "Incorrect" if "Friday" in str(payload) else "Normal"
            )
        return response

    providers(monkeypatch, transcripts, propose)
    user = simulator(tmp_path, interval=0.25, tick_seconds=0.25)
    _, state = user.get_next_chunk(user.get_init_state(), tick(value=0, uid=None))
    for incoming in ticks:
        _, state = user.get_next_chunk(state, incoming)
    user.save_report()
    return json.loads((tmp_path / "events.json").read_text())["anomaly_observations"]


def test_agent_wording_becomes_evidence_only_as_it_plays(tmp_path, monkeypatch):
    observations = replay(
        tmp_path,
        monkeypatch,
        [tick("I've booked Friday."), tick()],
        ["i’ve booked", "i’ve booked friday"],
    )
    assert [(o["heard_text"], o["label"]) for o in observations] == [
        ("I've booked", "Normal"),
        ("I've booked Friday.", "Incorrect"),
    ]


def test_silent_early_transcript_blocks_an_asr_only_conflicting_date(
    tmp_path, monkeypatch
):
    observations = replay(
        tmp_path,
        monkeypatch,
        [
            tick("Hi, how can I help?", value=0, uid=None),
            tick("Booked for Saturday.", value=0),
            tick(),
        ],
        ["Booked for Friday."],
    )
    (row,) = observations
    assert row["status"] == "alignment_uncertain"
    assert row["label"] is None
    assert row["heard_text"] == "Booked for"
    assert row["native_text"] == "Booked for Saturday."
    assert row["asr_text"] == "Booked for Friday."


def test_truncated_reply_cannot_supply_words_to_the_next_audio(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [
            tick("Booked for Friday.", uid=None),
            tick(value=0, uid=None, truncated=True),
            tick("Which day?", uid=None),
        ],
        ["Booked for", "Which day?"],
    )
    assert [row["heard_text"] for row in rows] == ["Booked for", "Which day?"]
    assert rows[1]["native_text"] == "Which day?"
    assert all(row["label"] == "Normal" for row in rows)


def test_revised_asr_of_incomplete_word_waits_for_matching_native_delta(
    tmp_path, monkeypatch
):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("It's booked for Fri"), tick("day."), tick()],
        [
            "It’s booked for Friday",
            "It's booked for Saturday",
            "It’s booked for Friday",
        ],
    )
    assert [(row["heard_text"], row["label"]) for row in rows] == [
        ("It's booked for", None),
        ("It's booked for", None),
        ("It's booked for Friday.", "Incorrect"),
    ]


def test_speech_without_native_text_uses_revised_asr(tmp_path, monkeypatch):
    rows = replay(tmp_path, monkeypatch, [tick(), tick()], ["", "Booked for Friday."])
    assert rows[0]["status"] == "missing_evidence"
    assert rows[0]["label"] is None
    assert rows[1]["text_source"] == "asr_of_played_audio"
    assert rows[1]["heard_text"] == "Booked for Friday."
    assert rows[1]["label"] == "Incorrect"


def test_partial_amount_cannot_expose_a_larger_native_amount(tmp_path, monkeypatch):
    rows = replay(
        tmp_path, monkeypatch, [tick("Your fare is $9,500.")], ["Your fare is $9"]
    )
    assert rows[0]["heard_text"] == "Your fare is"
    assert rows[0]["status"] == "alignment_uncertain"


def test_chinese_does_not_require_spaces_to_identify_a_heard_prefix(
    tmp_path, monkeypatch
):
    rows = replay(tmp_path, monkeypatch, [tick("已预订周五的机票。")], ["已预订周五"])
    assert rows[0]["heard_text"] == "已预订周五"
    assert rows[0]["status"] == "ok"


def test_silent_tail_does_not_advance_the_evidence_clock(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("Booked for"), tick(" Friday.", value=0)],
        ["Booked for", "Booked for Friday."],
    )
    assert rows[-1]["evidence_seconds"] == 0.25
    assert all(row["heard_text"] == "Booked for" for row in rows)


def test_unheard_sign_and_amount_stay_together(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("Balance: -50."), tick(), tick(), tick("−$5", uid="next")],
        ["Balance", "Balance 50", "Balance -50", "$5"],
    )
    assert [row["heard_text"] for row in rows] == [
        "Balance:",
        "Balance:",
        "Balance: -50.",
        "",
    ]
    assert rows[1]["status"] == rows[3]["status"] == "alignment_uncertain"
    assert rows[2]["status"] == "ok"


def test_punctuation_only_transcript_uses_asr_with_correct_attribution(
    tmp_path, monkeypatch
):
    (row,) = replay(tmp_path, monkeypatch, [tick("…")], ["Booked for Friday."])
    assert row["text_source"] == "asr_of_played_audio"
    assert row["heard_text"] == "Booked for Friday."
    assert row["native_text"] == "…"


def test_spoken_number_keeps_native_spelling(tmp_path, monkeypatch):
    rows = replay(
        tmp_path,
        monkeypatch,
        [tick("In 5 to 10 days."), tick("In five to ten days.", uid="next")],
        ["In five to ten days", "In 5 to 10 days"],
    )
    assert [row["heard_text"] for row in rows] == [
        "In 5 to 10 days.",
        "In five to ten days.",
    ]
    assert all(row["status"] == "ok" for row in rows)


def test_early_anonymous_text_prevents_asr_only_correction(tmp_path, monkeypatch):
    (row,) = replay(
        tmp_path,
        monkeypatch,
        [tick("Booked for Saturday.", value=0, uid=None), tick(uid=None)],
        ["Booked for Friday."],
    )
    assert row["native_text"] == "Booked for Saturday."
    assert row["heard_text"] == "Booked for"
    assert row["status"] == "alignment_uncertain"
    assert row["label"] is None


def test_initial_silent_greeting_does_not_bind_to_anonymous_reply(
    tmp_path, monkeypatch
):
    greeting = tick("Hi! How can I help?", value=0, uid=None)
    greeting.chunk_id = 0
    greeting.is_audio = False
    (row,) = replay(
        tmp_path, monkeypatch, [greeting, tick(uid=None)], ["Booked for Friday."]
    )
    assert row["native_text"] == ""
    assert row["heard_text"] == "Booked for Friday."
