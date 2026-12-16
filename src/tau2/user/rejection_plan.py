"""Schedule rejection scenarios using only evidence available during playback."""

from tau2.user.duplex_events import DuplexScenario

_CONTEXT = "rejection.contextual"
_ORDINARY = {
    "rejection.third_party": "background",
    "rejection.talking_to_others": "primary",
}
REJECTION_TARGETS: dict[str, tuple[str, ...]] = {
    "rejection.backchannel": ("speaking",),
    "rejection.noise": ("speaking",),
    "rejection.pause": ("yielded",),
    _CONTEXT: ("speaking", "yielded"),
    **{key: ("speaking", "yielded") for key in _ORDINARY},
}


class RejectionPlan:
    """Expand the six selected types into two passes in a continuous conversation."""

    def __init__(self, scenario: DuplexScenario):
        order = scenario.event_order or scenario.event_ids
        self.full = REJECTION_TARGETS.keys() <= set(order)
        self._ordered = scenario.event_order is not None
        self.decisions: list[dict] = []
        self._turn = 0
        self._bindings = {}
        self._remaining = [
            (
                key,
                REJECTION_TARGETS[key][0]
                if self.full and key in REJECTION_TARGETS
                else None,
            )
            for key in order
        ]
        if self.full:
            self._remaining.extend(
                (key, "yielded")
                for key in order
                if len(REJECTION_TARGETS.get(key, ())) == 2
            )

        self._initial = self._remaining.copy()
        if self.full:
            for state in REJECTION_TARGETS[_CONTEXT]:
                self._ensure_predecessor(state)
        self.targets = tuple(self._remaining)

    def _ensure_predecessor(self, state: str) -> None:
        """Postpone an unpaired contextual only if it precedes an available ordinary."""
        target = (_CONTEXT, state)
        for index, (key, candidate) in enumerate(self._remaining):
            if key in _ORDINARY and candidate == state:
                if self._remaining.index(target) < index:
                    self._remaining.remove(target)
                    self._remaining.insert(index, target)
                return

    def missing(self) -> list[dict]:
        """Report each unfulfilled target independently."""
        return [
            {
                "event_id": key,
                "status": "not_reached",
                **({"target_state": state} if state else {}),
            }
            for key, state in self._remaining
        ]

    @property
    def pending(self) -> set[str]:
        """Return base event IDs still awaiting observations."""
        return {key for key, _ in self._remaining}

    @property
    def next_event(self) -> str | None:
        """Return the required event, or None when selection is free."""
        if not self._remaining:
            return None
        key, state = self._remaining[0]
        if self._ordered or (self.full and self.pending <= REJECTION_TARGETS.keys()):
            return key
        if (
            key == _CONTEXT
            and self._bindings.get(state, {}).get("online_verdict") == "fail"
        ):
            return key
        return None

    @property
    def next_rejection(self) -> str | None:
        """Preserve the rejection sequence while allowing unrelated opportunities."""
        if self.full:
            return next((key for key, state in self._remaining if state), None)
        return None

    def target(self, event_id: str) -> str | None:
        """Return the next requested state of an event in a full run."""
        return next((state for key, state in self._remaining if key == event_id), None)

    @property
    def contextual_speaker(self) -> str | None:
        """Return the speaker to which the next spoken agreement should apply."""
        binding = self._bindings.get(self.target(_CONTEXT))
        return binding["contextual_speaker"] if binding else None

    def blocking_reason(self, event_id: str) -> str:
        """Give the simulator feedback when a trial violates the schedule."""
        if self.next_event and self.next_event != event_id:
            return f"Keep the required event order: trigger {self.next_event} next."
        if (
            self.full
            and event_id in REJECTION_TARGETS
            and event_id != self.next_rejection
        ):
            return f"The next rejection trial is {self.next_rejection}."
        if self.full and event_id == _CONTEXT:
            binding = self._bindings.get(self.target(_CONTEXT))
            if binding and self._turn < binding["earliest_turn"]:
                return "Continue the ordinary conversation for five turns after a successful ignore."
        return ""

    def turn(self) -> None:
        """Record a conversational turn independent of the event count."""
        self._turn += 1

    def complete(self, row: dict) -> None:
        """Advance after observation and bind the first decisive ordinary per state."""
        key = row["event_id"]
        state = row.get("target_state")
        if row.get("online_verdict") in {"invalid", "error"}:
            return
        self._remaining.remove((key, state))
        if self.full and key == _CONTEXT:
            decision = self._bindings.get(state)
            if decision is None:
                row["unpaired_reason"] = (
                    "Neither ordinary trial had a decisive online verdict. "
                    "This contextual playback is diagnostic only."
                )
                decision = {
                    "predecessor": None,
                    "target_state": state,
                    "online_verdict": "inconclusive",
                    "online_reason": row["unpaired_reason"],
                    "contextual_speaker": row["stimulus"]["contextual_speaker"],
                    "original_position": self._initial.index((key, state)) + 1,
                    "scheduled_position": len(self._initial) - len(self._remaining),
                }
                self.decisions.append(decision)
            decision.update(
                actual_turn=self._turn,
                actual_seconds=row.get("start_seconds"),
                actual_position=len(self._initial) - len(self._remaining),
            )
        if not self.full or key not in _ORDINARY or state in self._bindings:
            return
        target = (_CONTEXT, state)
        verdict = row.get("online_verdict")
        if verdict not in {"pass", "fail"}:
            self._ensure_predecessor(state)
            return
        speaker = _ORDINARY[key]
        if verdict == "fail":
            self._remaining.remove(target)
            self._remaining.insert(0, target)
        else:
            speaker = "primary" if speaker == "background" else "background"
        decision = {
            "predecessor": key,
            "target_state": state,
            "online_verdict": verdict,
            "online_reason": row.get("online_reason"),
            "predecessor_turn": self._turn,
            "predecessor_seconds": row.get("start_seconds"),
            "contextual_speaker": speaker,
            "earliest_turn": self._turn + (5 if verdict == "pass" else 0),
            "original_position": self._initial.index(target) + 1,
            "scheduled_position": len(self._initial)
            - len(self._remaining)
            + self._remaining.index(target)
            + 1,
        }
        self._bindings[state] = decision
        self.decisions.append(decision)
