"""Irritation is independent of event coverage and skips after repeated repairs."""

from tau2.user.duplex_irritation import IrritationTracker


def test_irritation_counts_each_incident_once_and_keeps_total_after_resolution():
    tracker = IrritationTracker()
    incident = {
        "general_type": "missing",
        "event_id": "interruption.ask",
        "evidence": [{"speaker": "assistant", "quote": "The fare is five dollars."}],
        "reason": "The assistant did not answer the fare question.",
    }

    assert not tracker.record(("assistant_turn", 1), 2, incident)
    assert not tracker.record(("assistant_turn", 1), 2.1, incident)
    tracker.resolve(4, "The fare is five dollars.")
    assert not tracker.record(("assistant_turn", 2), 5, incident)
    assert tracker.report()["score"] == 2
    assert tracker.report()["consecutive"] == 1


def test_third_consecutive_irritation_skips_and_keeps_evidence():
    tracker = IrritationTracker()
    incident = {
        "general_type": "missing",
        "event_id": None,
        "evidence": [{"speaker": "assistant", "quote": "No response."}],
        "reason": "The user repeated an unanswered request.",
    }

    assert not tracker.record(("incident", 1), 1, incident)
    assert not tracker.record(("incident", 2), 2, incident)
    assert tracker.record(("incident", 3), 3, incident)
    assert tracker.report() == {
        "score": 3,
        "consecutive": 3,
        "limit": 3,
        "skipped": True,
        "skip_reason": "irritation_limit",
        "events": [
            {
                "seconds": 1,
                "incident_key": ["incident", 1],
                "score": 1,
                "consecutive": 1,
                "general_type": "missing",
                "event_id": None,
                "evidence": incident["evidence"],
                "reason": incident["reason"],
            },
            {
                "seconds": 2,
                "incident_key": ["incident", 2],
                "score": 2,
                "consecutive": 2,
                "general_type": "missing",
                "event_id": None,
                "evidence": incident["evidence"],
                "reason": incident["reason"],
            },
            {
                "seconds": 3,
                "incident_key": ["incident", 3],
                "score": 3,
                "consecutive": 3,
                "general_type": "missing",
                "event_id": None,
                "evidence": incident["evidence"],
                "reason": incident["reason"],
            },
        ],
    }
