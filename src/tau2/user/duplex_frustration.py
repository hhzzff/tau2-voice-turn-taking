"""Node-level user frustration, independent of benchmark event coverage."""

from collections import Counter
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field, computed_field


class Correction(BaseModel):
    """An external mistake notification bound to its node before playback."""

    mistake: str
    node_id: str | None


class FrustrationNode(BaseModel):
    """Evidence for one triggered node, regardless of repeated user corrections."""

    corrections: list[dict] = Field(default_factory=list)
    repair_results: list[bool] = Field(default_factory=list)

    @computed_field
    @property
    def status(self) -> Literal["pending", "resolved", "unresolved"]:
        """Only a third unsuccessful assistant repair closes a node as unresolved."""
        if any(self.repair_results):
            return "resolved"
        return "unresolved" if len(self.repair_results) >= 3 else "pending"


class FrustrationTracker:
    """Keep the original plan fixed while recording extra user actions."""

    def __init__(self, node_ids: list[str]):
        self.planned = frozenset(node_ids)
        self.nodes: dict[str, FrustrationNode] = {}

    def trigger(self, correction: Correction, seconds: float, synthesis: dict) -> None:
        """Count a correction only once it has been admitted for playback."""
        if correction.node_id is None:
            return
        node = self.nodes.setdefault(correction.node_id, FrustrationNode())
        node.corrections.append(
            {
                "mistake": correction.mistake,
                "start_seconds": seconds,
                "audio_file": synthesis["audio_file"],
                "tone": synthesis["tone"],
            }
        )

    def record_repair_result(self, node_id: str, resolved: bool) -> None:
        """Record a single externally assessed assistant response."""
        node = self.nodes.get(node_id)
        if node is None:
            raise ValueError(f"Frustration has not triggered on node {node_id}")
        if node.status != "pending":
            raise ValueError(f"Repair assessment is closed for node {node_id}")
        if not isinstance(resolved, bool):
            raise TypeError("Provide a boolean repair result")
        node.repair_results.append(resolved)

    def report(self) -> dict:
        """Return a snapshot with explicit denominators and per-node evidence."""
        counts = Counter(node.status for node in self.nodes.values())
        return {
            **_rates(len(self.planned), counts),
            "nodes": {key: node.model_dump() for key, node in self.nodes.items()},
        }


def _rates(total: int, counts: Counter) -> dict:
    triggered = counts.total()
    return {
        "total_nodes": total,
        "triggered_nodes": triggered,
        "pending_nodes": counts["pending"],
        "resolved_nodes": counts["resolved"],
        "unresolved_nodes": counts["unresolved"],
        "frustration_rate": triggered / total if total else None,
        "unresolved_rate": counts["unresolved"] / triggered if triggered else None,
    }


def summarize_frustration(reports: Iterable[dict]) -> dict:
    """Pool counts from one saved report per run, keeping node IDs local to each run."""
    total = 0
    counts = Counter()
    for report in reports:
        if "frustration" not in report:
            raise ValueError("Expected a duplex report with frustration metrics")
        stats = report["frustration"]
        total += stats["total_nodes"]
        for status in ("pending", "resolved", "unresolved"):
            counts[status] += stats[f"{status}_nodes"]
    return _rates(total, counts)
