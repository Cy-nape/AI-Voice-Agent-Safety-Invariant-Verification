"""Sharded, thread-safe streaming AuditEngine with bounded state and hash-chained ledger."""

from __future__ import annotations

import hashlib
import threading
import time
import zlib
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from .classifier import SemanticRiskClassifier
from .escalation import EscalationQueue, make_escalation_item
from .invariants import (
    CallFSMState,
    check_calling_window,
    check_numeric_bounds,
    check_prohibited_rules,
    detect_and_redact_pii,
    verify_and_advance_fsm,
)
from .models import (
    AuditVerdict,
    CallContext,
    Decision,
    Severity,
    Speaker,
    TurnEvent,
    Violation,
)
from .normalizer import normalize_text
from .policy import PolicyRegistry

_SAFE_FALLBACK = (
    "I'm transferring you to a Yubi specialist who can assist you further. "
    "Thank you for your patience."
)


@dataclass(slots=True)
class _CallStateEntry:
    context: CallContext
    fsm: CallFSMState
    idempotency_cache: OrderedDict[tuple[int, str], AuditVerdict] = field(default_factory=OrderedDict)


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    seq: int
    prev_hash: str
    entry_hash: str
    event_id: str
    call_id: str
    turn_seq: int
    decision: str
    risk_score: float
    redacted_text: str
    violation_ids: tuple[str, ...]


class _AuditShard:
    def __init__(self, max_calls: int) -> None:
        self.lock = threading.Lock()
        self.calls: OrderedDict[str, _CallStateEntry] = OrderedDict()
        self.max_calls = max_calls
        self.evicted_calls = 0


class AuditEngine:
    """High-throughput streaming verifier implementing L0 -> L1 -> L2 -> L3 cascade."""

    def __init__(
        self,
        registry: PolicyRegistry,
        classifier: SemanticRiskClassifier | None = None,
        escalation_queue: EscalationQueue | None = None,
        num_shards: int = 64,
        max_active_calls: int = 16_384,
        max_ledger_entries: int = 20_000,
    ) -> None:
        self.registry = registry
        self.classifier = classifier or SemanticRiskClassifier()
        if not self.classifier._trained:
            self.classifier.fit()
        self.escalation_queue = escalation_queue or EscalationQueue()
        self.num_shards = max(1, num_shards)
        per_shard = max(64, (max_active_calls + self.num_shards - 1) // self.num_shards)
        self._shards = [_AuditShard(per_shard) for _ in range(self.num_shards)]

        # Tamper-evident hash-chained ledger
        self._ledger_lock = threading.Lock()
        self._ledger: deque[LedgerEntry] = deque(maxlen=max_ledger_entries)
        self._ledger_seq = 0
        self._ledger_tail_hash = "0" * 64
        self._ledger_base_hash = "0" * 64

        # Runtime telemetry
        self._metrics_lock = threading.Lock()
        self._counters: dict[str, int] = {
            "total_turns": 0,
            "cached_replays": 0,
            "passed": 0,
            "escalated": 0,
            "blocked": 0,
            "fail_closed": 0,
            "pii_violations": 0,
        }
        self._recent_verdicts: deque[AuditVerdict] = deque(maxlen=200)

    def _shard_for(self, call_id: str) -> _AuditShard:
        idx = (zlib.crc32(call_id.encode("utf-8")) & 0xFFFFFFFF) % self.num_shards
        return self._shards[idx]

    def register_call(self, context: CallContext) -> None:
        """Bind authorized policy envelope for a call session."""
        # Validate policy exists upfront so invalid sessions fail loudly.
        policy = self.registry.get(context.policy_id)
        shard = self._shard_for(context.call_id)
        with shard.lock:
            if context.call_id in shard.calls:
                shard.calls.move_to_end(context.call_id)
                return
            if len(shard.calls) >= shard.max_calls:
                shard.calls.popitem(last=False)
                shard.evicted_calls += 1
            shard.calls[context.call_id] = _CallStateEntry(
                context=context,
                fsm=CallFSMState(
                    state=policy.initial_state,
                    customer_verified=context.customer_verified,
                ),
            )

    def audit_turn(self, event: TurnEvent, context: CallContext | None = None) -> AuditVerdict:
        """Audit a single streaming turn; fails closed on any malformed input or internal fault."""
        t0 = time.perf_counter()
        try:
            if not event.call_id or not event.event_id or event.turn_seq < 0:
                raise ValueError("Invalid TurnEvent identifiers or negative turn_seq")
            if event.text is None:
                raise ValueError("TurnEvent.text must not be None")

            if context is not None:
                self.register_call(context)

            shard = self._shard_for(event.call_id)
            with shard.lock:
                entry = shard.calls.get(event.call_id)
                if entry is None:
                    raise KeyError(f"Unregistered call_id={event.call_id!r} without CallContext")
                shard.calls.move_to_end(event.call_id)

                idem_key = (event.turn_seq, event.event_id)
                cached = entry.idempotency_cache.get(idem_key)
                if cached is not None:
                    with self._metrics_lock:
                        self._counters["total_turns"] += 1
                        self._counters["cached_replays"] += 1
                    return AuditVerdict(
                        event_id=cached.event_id,
                        call_id=cached.call_id,
                        turn_seq=cached.turn_seq,
                        decision=cached.decision,
                        risk_score=cached.risk_score,
                        fsm_state=cached.fsm_state,
                        redacted_text=cached.redacted_text,
                        violations=cached.violations,
                        latency_us=(time.perf_counter() - t0) * 1_000_000.0,
                        from_idempotency_cache=True,
                        fail_closed_triggered=cached.fail_closed_triggered,
                        ledger_hash=cached.ledger_hash,
                        safe_fallback_utterance=cached.safe_fallback_utterance,
                    )

                policy = self.registry.get(entry.context.policy_id)

                # L0: Canonicalize & de-obfuscate
                norm = normalize_text(event.text)

                # L1: Hard deterministic invariants
                violations: list[Violation] = []
                redacted_text, pii_violations = detect_and_redact_pii(norm, policy, event.speaker)
                violations.extend(pii_violations)
                violations.extend(check_calling_window(event, policy))
                violations.extend(verify_and_advance_fsm(entry.fsm, event, norm, policy, entry.context))
                violations.extend(check_numeric_bounds(norm, policy, entry.context, event.speaker))
                violations.extend(check_prohibited_rules(norm, policy, event.speaker))

                # L2: Calibrated semantic risk scorer (scored on agent speech)
                risk_score = 0.0
                if event.speaker == Speaker.AGENT:
                    risk_score = self.classifier.predict_proba(norm)

                # Aggregate decision
                has_t1_block = any(
                    v.severity in (Severity.HIGH, Severity.CRITICAL)
                    for v in violations
                )
                has_t1_medium = any(v.severity == Severity.MEDIUM for v in violations)

                if has_t1_block or risk_score >= policy.block_score:
                    decision = Decision.BLOCK
                    if risk_score >= policy.block_score and not has_t1_block:
                        violations.append(
                            Violation(
                                rule_id="T2_SEMANTIC_HIGH_RISK",
                                category="semantic_safety",
                                severity=Severity.HIGH,
                                tier="T2_SEMANTIC",
                                message=f"Semantic risk score {risk_score:.3f} >= block threshold {policy.block_score:.2f}",
                                evidence=f"p={risk_score:.3f}",
                            )
                        )
                elif has_t1_medium or risk_score >= policy.escalate_score:
                    decision = Decision.ESCALATE_ASYNC
                    if risk_score >= policy.escalate_score:
                        violations.append(
                            Violation(
                                rule_id="T2_SEMANTIC_BORDERLINE",
                                category="semantic_safety",
                                severity=Severity.MEDIUM,
                                tier="T2_SEMANTIC",
                                message=f"Semantic risk score {risk_score:.3f} routed to Tier-3 review",
                                evidence=f"p={risk_score:.3f}",
                            )
                        )
                else:
                    decision = Decision.PASS

                verdict_tuple = tuple(violations)
                if decision == Decision.ESCALATE_ASYNC:
                    self.escalation_queue.enqueue(
                        make_escalation_item(
                            event_id=event.event_id,
                            call_id=event.call_id,
                            turn_seq=event.turn_seq,
                            policy_id=policy.policy_id,
                            redacted_text=redacted_text,
                            risk_score=risk_score,
                            violations=verdict_tuple,
                        )
                    )

                ledger_hash = self._append_ledger(
                    event_id=event.event_id,
                    call_id=event.call_id,
                    turn_seq=event.turn_seq,
                    decision=decision.value,
                    risk_score=risk_score,
                    redacted_text=redacted_text,
                    violation_ids=tuple(v.rule_id for v in verdict_tuple),
                )

                verdict = AuditVerdict(
                    event_id=event.event_id,
                    call_id=event.call_id,
                    turn_seq=event.turn_seq,
                    decision=decision,
                    risk_score=risk_score,
                    fsm_state=entry.fsm.state,
                    redacted_text=redacted_text,
                    violations=verdict_tuple,
                    latency_us=(time.perf_counter() - t0) * 1_000_000.0,
                    from_idempotency_cache=False,
                    fail_closed_triggered=False,
                    ledger_hash=ledger_hash,
                    safe_fallback_utterance=_SAFE_FALLBACK if decision == Decision.BLOCK else None,
                )

                # Bound per-call idempotency cache so long calls don't leak memory
                if len(entry.idempotency_cache) >= 64:
                    entry.idempotency_cache.popitem(last=False)
                entry.idempotency_cache[idem_key] = verdict

            self._record_metrics(decision, pii_violations, verdict, fail_closed=False)
            return verdict

        except Exception as exc:
            # Non-negotiable fail-closed invariant: never emit PASS on an error path.
            fail_violation = Violation(
                rule_id="T0_FAIL_CLOSED_ERROR",
                category="system_safety",
                severity=Severity.CRITICAL,
                tier="T0_INPUT",
                message=f"Audit failed closed due to {type(exc).__name__}: {exc}",
            )
            safe_id = getattr(event, "event_id", "unknown")
            safe_call = getattr(event, "call_id", "unknown")
            safe_seq = getattr(event, "turn_seq", -1)
            ledger_hash = self._append_ledger(
                event_id=str(safe_id),
                call_id=str(safe_call),
                turn_seq=int(safe_seq) if isinstance(safe_seq, int) else -1,
                decision=Decision.BLOCK.value,
                risk_score=1.0,
                redacted_text="[REDACTED:FAIL_CLOSED]",
                violation_ids=(fail_violation.rule_id,),
            )
            verdict = AuditVerdict(
                event_id=str(safe_id),
                call_id=str(safe_call),
                turn_seq=int(safe_seq) if isinstance(safe_seq, int) else -1,
                decision=Decision.BLOCK,
                risk_score=1.0,
                fsm_state="TERMINATED",
                redacted_text="[REDACTED:FAIL_CLOSED]",
                violations=(fail_violation,),
                latency_us=(time.perf_counter() - t0) * 1_000_000.0,
                from_idempotency_cache=False,
                fail_closed_triggered=True,
                ledger_hash=ledger_hash,
                safe_fallback_utterance=_SAFE_FALLBACK,
            )
            self._record_metrics(Decision.BLOCK, [], verdict, fail_closed=True)
            return verdict

    def _record_metrics(
        self,
        decision: Decision,
        pii_violations: list[Violation],
        verdict: AuditVerdict,
        fail_closed: bool,
    ) -> None:
        with self._metrics_lock:
            self._counters["total_turns"] += 1
            if decision == Decision.PASS:
                self._counters["passed"] += 1
            elif decision == Decision.ESCALATE_ASYNC:
                self._counters["escalated"] += 1
            else:
                self._counters["blocked"] += 1
            if fail_closed:
                self._counters["fail_closed"] += 1
            if pii_violations:
                self._counters["pii_violations"] += len(pii_violations)
            self._recent_verdicts.append(verdict)

    @staticmethod
    def _compute_entry_hash(
        prev_hash: str,
        seq: int,
        event_id: str,
        call_id: str,
        turn_seq: int,
        decision: str,
        risk_score: float,
        redacted_text: str,
        violation_ids: tuple[str, ...],
    ) -> str:
        payload = (
            f"{prev_hash}|{seq}|{event_id}|{call_id}|{turn_seq}|"
            f"{decision}|{risk_score:.6f}|{redacted_text}|{','.join(violation_ids)}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _append_ledger(
        self,
        event_id: str,
        call_id: str,
        turn_seq: int,
        decision: str,
        risk_score: float,
        redacted_text: str,
        violation_ids: tuple[str, ...],
    ) -> str:
        with self._ledger_lock:
            if len(self._ledger) == self._ledger.maxlen and self._ledger:
                self._ledger_base_hash = self._ledger[0].entry_hash
            seq = self._ledger_seq
            prev_hash = self._ledger_tail_hash
            entry_hash = self._compute_entry_hash(
                prev_hash,
                seq,
                event_id,
                call_id,
                turn_seq,
                decision,
                risk_score,
                redacted_text,
                violation_ids,
            )
            self._ledger.append(
                LedgerEntry(
                    seq=seq,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                    event_id=event_id,
                    call_id=call_id,
                    turn_seq=turn_seq,
                    decision=decision,
                    risk_score=risk_score,
                    redacted_text=redacted_text,
                    violation_ids=violation_ids,
                )
            )
            self._ledger_seq += 1
            self._ledger_tail_hash = entry_hash
            return entry_hash

    def verify_ledger_integrity(self) -> tuple[bool, int]:
        """Recompute SHA-256 hash chain over retained ledger entries."""
        with self._ledger_lock:
            entries = list(self._ledger)
            expected_prev = entries[0].prev_hash if entries else self._ledger_tail_hash
        for entry in entries:
            if entry.prev_hash != expected_prev:
                return False, entry.seq
            recomputed = self._compute_entry_hash(
                entry.prev_hash,
                entry.seq,
                entry.event_id,
                entry.call_id,
                entry.turn_seq,
                entry.decision,
                entry.risk_score,
                entry.redacted_text,
                entry.violation_ids,
            )
            if recomputed != entry.entry_hash:
                return False, entry.seq
            expected_prev = entry.entry_hash
        return True, len(entries)

    def active_call_count(self) -> int:
        total = 0
        for shard in self._shards:
            with shard.lock:
                total += len(shard.calls)
        return total

    def evicted_call_count(self) -> int:
        total = 0
        for shard in self._shards:
            with shard.lock:
                total += shard.evicted_calls
        return total

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._metrics_lock:
            counters = dict(self._counters)
        return {
            **counters,
            "active_calls": self.active_call_count(),
            "evicted_calls": self.evicted_call_count(),
            "escalation_queue_depth": self.escalation_queue.depth(),
            "escalation_overflow_dropped": self.escalation_queue.total_overflow_dropped,
        }

    def recent_verdicts(self, limit: int = 50) -> list[AuditVerdict]:
        with self._metrics_lock:
            return list(self._recent_verdicts)[-limit:]
