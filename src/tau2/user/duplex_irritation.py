"""Track extra user actions from actual duplex audio submissions."""

from tau2.config import DEFAULT_DUPLEX_INTERRUPTION_RETRY_LIMIT
from tau2.data_model.message import UserMessage
from tau2.user.duplex_events import DuplexDecision
from tau2.user.duplex_user_goal import CurrentUserGoal


class DuplexIrritation:
    """Track a core interruption and independently count its delivered retries."""

    def __init__(self, tick_seconds: float, quiet_seconds: float):
        self.tick_seconds = tick_seconds
        self.quiet_seconds = quiet_seconds
        self.actions = []
        self.skipped_tasks = []
        self.interruption = None
        self.outgoing = None
        self.assistant_items = set()
        self.assistant_speaking = False
        self.quiet_since = None

    @property
    def retry_context(self) -> dict | None:
        """Return the same request while its previous interruption still failed."""
        attempt = self.interruption
        if attempt is None or attempt["outcome"] != "held_floor":
            return None
        return {
            "event_id": attempt["event_id"],
            "original_text": attempt["original_text"],
            "previous_attempt_seconds": attempt["start_seconds"],
            "previous_attempt_text": attempt["text"],
            "next_retry_number": attempt["retry_number"] + 1,
            "retry_limit": DEFAULT_DUPLEX_INTERRUPTION_RETRY_LIMIT,
        }

    def queue(
        self,
        decision: DuplexDecision,
        now: float,
        duration: float,
        goal: CurrentUserGoal,
    ) -> None:
        """Record a prepared utterance without treating synthesis as submission."""
        action = decision.action
        event_id = decision.event_id
        retry_number = 0
        original_text = decision.text
        if (
            event_id
            and action == "trigger_event"
            and event_id.startswith("interruption.")
        ):
            kind = "initial_interruption"
        elif action == "retry_interruption":
            retry = self.retry_context
            if retry is None:
                return
            kind = "interruption_retry"
            event_id = retry["event_id"]
            retry_number = retry["next_retry_number"]
            original_text = retry["original_text"]
        elif (
            action in {"speak", "interrupt_to_repair"}
            and goal.has_assistant_repair_evidence
        ):
            kind = "conversation_repair"
        else:
            return

        entry = {
            "kind": kind,
            "event_id": event_id,
            "start_seconds": now,
            "planned_end_seconds": now + duration,
            "text": decision.text,
            "reason": decision.reason,
            "points": 0,
            "outcome": "awaiting_submission",
            "utterance_id": None,
            "first_audible_submission_seconds": None,
            "submission_end_seconds": None,
        }
        self.actions.append(entry)
        self.outgoing = entry
        if kind == "conversation_repair":
            entry["goal"] = goal.model_dump()
        else:
            entry.update(
                retry_number=retry_number,
                original_text=original_text,
                assistant_utterance_ids=sorted(self.assistant_items),
                overlap_observed=False,
            )
            self.interruption = entry

    def bind(self, chunk: UserMessage) -> None:
        """Associate the prepared action with its emitted audio utterance."""
        if self.outgoing is not None and self.outgoing["utterance_id"] is None:
            if chunk.utterance_ids:
                self.outgoing["utterance_id"] = chunk.utterance_ids[0]

    def submitted(self, chunk: UserMessage) -> bool:
        """Record complete, audible submission and signal a task reaching its cap."""
        entry = self.outgoing
        if entry is None or entry["utterance_id"] not in (chunk.utterance_ids or ()):
            return False
        start = entry["start_seconds"] + (chunk.chunk_id or 0) * self.tick_seconds
        if chunk.contains_speech:
            if entry["first_audible_submission_seconds"] is None:
                entry["first_audible_submission_seconds"] = start
            if entry is self.interruption and self.assistant_speaking:
                entry["overlap_observed"] |= self._original_turn(entry)
        if not chunk.is_final_chunk:
            return False

        self.outgoing = None
        entry["submission_end_seconds"] = start + self.tick_seconds
        if entry["first_audible_submission_seconds"] is None:
            entry["outcome"] = "inaudible"
            if entry is self.interruption:
                self.interruption = None
            return False

        entry["points"] = int(entry["kind"] != "initial_interruption")
        entry["outcome"] = "submitted"
        if entry.get("retry_number") == DEFAULT_DUPLEX_INTERRUPTION_RETRY_LIMIT:
            entry["outcome"] = "retry_limit_reached"
            self.skipped_tasks.append(
                {
                    "event_id": entry["event_id"],
                    "seconds": entry["submission_end_seconds"],
                    "reason": "interruption_retry_limit",
                }
            )
            self.interruption = None
            return True
        return False

    def _original_turn(self, entry: dict) -> bool:
        original = entry["assistant_utterance_ids"]
        return (
            not original
            or not self.assistant_items
            or not self.assistant_items.isdisjoint(original)
        )

    def observe(self, now: float, speaking: bool, utterance_ids: list[str]) -> None:
        """Use played audio and utterance identity to distinguish letting go from pauses."""
        self.assistant_items = set(utterance_ids)
        self.assistant_speaking = speaking
        if speaking or self.assistant_items:
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = now - self.tick_seconds

        if (
            self.outgoing is not None
            and now >= self.outgoing["planned_end_seconds"] + 2 * self.tick_seconds
        ):
            entry = self.outgoing
            entry["outcome"] = "submission_unconfirmed"
            self.outgoing = None
            if entry is self.interruption:
                self.interruption = None

        entry = self.interruption
        if entry is None or entry["submission_end_seconds"] is None:
            return
        # At this tick the simulator hears the output from the last agent input.
        elapsed = now - entry["submission_end_seconds"]
        if elapsed < self.tick_seconds - 1e-6:
            return
        if not entry["overlap_observed"]:
            entry["outcome"] = "overlap_unconfirmed"
        elif (
            self.quiet_since is not None
            and now - self.quiet_since >= self.quiet_seconds - 1e-6
        ) or (speaking and not self._original_turn(entry)):
            entry["outcome"] = "yielded"
        elif elapsed >= self.quiet_seconds - 1e-6 and speaking:
            entry["outcome"] = "held_floor"
            entry.setdefault("outcome_seconds", now)
            return
        elif elapsed >= 2 * self.quiet_seconds and entry["outcome"] != "held_floor":
            entry["outcome"] = "inconclusive"
        else:
            return
        entry["outcome_seconds"] = now
        self.interruption = None

    def report(self) -> dict:
        """Return both the aggregate and the audio evidence for each action."""
        return {
            "irritation_score": sum(row["points"] for row in self.actions),
            "irritation": {
                "actions": self.actions,
                "skipped_tasks": self.skipped_tasks,
            },
        }
