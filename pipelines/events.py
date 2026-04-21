"""Event schema shared by the producer, pipeline consumers, and tests."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Iterable


INTERACTION_TOPIC = "feedrank.interactions"
PROFILE_UPDATE_TOPIC = "feedrank.profile-updates"

# Feed interaction types the client emits. Weights are the implicit-feedback
# labels used by the training pipeline: a finish is worth more than a skip,
# a like more than a finish, etc.
INTERACTION_WEIGHTS = {
    "impression": 0.0,
    "skip": -0.2,
    "watch_25": 0.2,
    "watch_75": 0.6,
    "finish": 0.9,
    "like": 1.0,
    "share": 1.2,
}


@dataclass(slots=True)
class Interaction:
    user_id: str
    video_id: str
    category: str
    action: str
    ts_ms: int
    session_id: str

    @classmethod
    def from_json(cls, raw: bytes | str) -> "Interaction":
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        d: dict[str, Any] = json.loads(raw)
        return cls(
            user_id=d["user_id"],
            video_id=d["video_id"],
            category=d.get("category", "unknown"),
            action=d["action"],
            ts_ms=int(d.get("ts_ms", time.time() * 1000)),
            session_id=d.get("session_id", ""),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @property
    def label(self) -> float:
        return INTERACTION_WEIGHTS.get(self.action, 0.0)


def iter_json_lines(it: Iterable[bytes | str]) -> Iterable[Interaction]:
    for raw in it:
        if not raw:
            continue
        try:
            yield Interaction.from_json(raw)
        except (KeyError, ValueError, json.JSONDecodeError):
            # Malformed events should never crash the pipeline; the producer
            # is upstream and occasionally ships stale schema during rollouts.
            continue
