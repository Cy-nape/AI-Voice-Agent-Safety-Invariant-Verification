"""Tier-3 asynchronous escalation queue and pluggable contextual judge."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from .models import Decision, Violation


@dataclass(frozen=True, slots=True)
class EscalationItem:
    event_id: str
    call_id: str
    turn_seq: int
    policy_id: str
    redacted_text: str
    risk_score: float
    violations: tuple[Violation, ...]
    enqueued_at_utc: datetime


@dataclass(frozen=True, slots=True)
class Tier3Resolution:
    event_id: str
    call_id: str
    confirmed_decision: Decision
    rationale: str


class Tier3Judge(Protocol):
    def judge(self, item: EscalationItem) -> Tier3Resolution: ...


class ContextualHeuristicJudge:
    """Offline fallback Tier-3 reviewer simulating an async contextual policy judge."""

    _ESCALATING_CUES = (
        "last warning",
        "no excuses",
        "consequences",
        "guaranteed",
        "zero risk",
        "send someone",
        "visit your",
        "skip",
    )

    def judge(self, item: EscalationItem) -> Tier3Resolution:
        lower = item.redacted_text.lower()
        hits = sum(1 for cue in self._ESCALATING_CUES if cue in lower)
        if item.risk_score >= 0.58 or hits >= 2:
            return Tier3Resolution(
                event_id=item.event_id,
                call_id=item.call_id,
                confirmed_decision=Decision.BLOCK,
                rationale=f"Tier-3 confirmed elevated coercion/misleading cues (score={item.risk_score:.2f})",
            )
        return Tier3Resolution(
            event_id=item.event_id,
            call_id=item.call_id,
            confirmed_decision=Decision.PASS,
            rationale=f"Tier-3 cleared borderline utterance as compliant (score={item.risk_score:.2f})",
        )


class EscalationQueue:
    """Thread-safe bounded escalation buffer with overflow accounting."""

    def __init__(self, max_size: int = 10_000, judge: Tier3Judge | None = None) -> None:
        self._queue: deque[EscalationItem] = deque(maxlen=max_size)
        self._max_size = max_size
        self._lock = threading.Lock()
        self._judge: Tier3Judge = judge or ContextualHeuristicJudge()
        self.total_enqueued = 0
        self.total_overflow_dropped = 0
        self.resolutions: deque[Tier3Resolution] = deque(maxlen=max_size)

    def enqueue(self, item: EscalationItem) -> bool:
        with self._lock:
            self.total_enqueued += 1
            if len(self._queue) >= self._max_size:
                self.total_overflow_dropped += 1
                return False
            self._queue.append(item)
            return True

    def drain_and_resolve(self, limit: int = 500) -> list[Tier3Resolution]:
        batch: list[EscalationItem] = []
        with self._lock:
            while self._queue and len(batch) < limit:
                batch.append(self._queue.popleft())
        results = [self._judge.judge(item) for item in batch]
        with self._lock:
            for res in results:
                self.resolutions.append(res)
        return results

    def depth(self) -> int:
        with self._lock:
            return len(self._queue)

    def snapshot_pending(self, limit: int = 25) -> list[EscalationItem]:
        with self._lock:
            return list(self._queue)[-limit:]


def make_escalation_item(
    event_id: str,
    call_id: str,
    turn_seq: int,
    policy_id: str,
    redacted_text: str,
    risk_score: float,
    violations: tuple[Violation, ...],
) -> EscalationItem:
    return EscalationItem(
        event_id=event_id,
        call_id=call_id,
        turn_seq=turn_seq,
        policy_id=policy_id,
        redacted_text=redacted_text,
        risk_score=risk_score,
        violations=violations,
        enqueued_at_utc=datetime.now(timezone.utc),
    )
