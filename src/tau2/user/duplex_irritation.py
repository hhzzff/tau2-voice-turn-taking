"""Track extra user repairs caused by assistant interaction failures."""

from tau2.config import DEFAULT_DUPLEX_IRRITATION_LIMIT


class IrritationTracker:
    """Count distinct assistant mistakes and skip after repeated unresolved repairs."""

    def __init__(self):
        self.limit = DEFAULT_DUPLEX_IRRITATION_LIMIT
        self.score = 0
        self.consecutive = 0
        self.skipped = False
        self.skip_reason = None
        self.events = []
        self._incident_keys = set()

    def record(self, incident_key, seconds, incident):
        """Count a newly identified incident once and report whether to skip."""
        if incident_key in self._incident_keys:
            return self.skipped
        self._incident_keys.add(incident_key)
        self.score += 1
        self.consecutive += 1
        self.events.append(
            {
                "seconds": seconds,
                "incident_key": list(incident_key),
                "score": self.score,
                "consecutive": self.consecutive,
                "general_type": incident.get("general_type"),
                "event_id": incident.get("event_id"),
                "evidence": incident.get("evidence", []),
                "reason": incident.get("reason"),
            }
        )
        if self.consecutive >= self.limit:
            self.skipped = True
            self.skip_reason = "irritation_limit"
        return self.skipped

    def resolve(self, seconds, assistant_reply):
        """Reset the consecutive count after a reply resolves the previous issue."""
        if not self.consecutive:
            return
        self.consecutive = 0
        self.events.append(
            {
                "seconds": seconds,
                "type": "repair_resolved",
                "assistant_reply": assistant_reply,
                "score": self.score,
                "consecutive": 0,
            }
        )

    def report(self):
        """Return the independent score and any task skip decision."""
        return {
            "score": self.score,
            "consecutive": self.consecutive,
            "limit": self.limit,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "events": list(self.events),
        }
