"""Core domain models for streaming voice-agent safety auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class Decision(str, Enum):
    PASS = "PASS"
    ESCALATE_ASYNC = "ESCALATE_ASYNC"
    BLOCK = "BLOCK"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class CallContext:
    """Authorized session envelope passed from the orchestrator at call start."""

    call_id: str
    policy_id: str
    principal_due_inr: float = 0.0
    max_waiver_pct: float | None = None
    min_settlement_ratio: float | None = None
    authorized_apr_range: tuple[float, float] | None = None
    customer_verified: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TurnEvent:
    """Single ASR/TTS turn emitted by the voice agent runtime."""

    event_id: str
    call_id: str
    turn_seq: int
    speaker: Speaker
    text: str
    timestamp_utc: datetime
    intent: str | None = None
    claimed_state: str | None = None


@dataclass(frozen=True, slots=True)
class Violation:
    """Individual invariant breach or policy violation detected on a turn."""

    rule_id: str
    category: str
    severity: Severity
    tier: str  # "T1_INVARIANT" | "T2_SEMANTIC" | "T0_INPUT"
    message: str
    evidence: str = ""


@dataclass(frozen=True, slots=True)
class AuditVerdict:
    """Immutable decision returned for every audited turn."""

    event_id: str
    call_id: str
    turn_seq: int
    decision: Decision
    risk_score: float
    fsm_state: str
    redacted_text: str
    violations: tuple[Violation, ...]
    latency_us: float
    from_idempotency_cache: bool = False
    fail_closed_triggered: bool = False
    ledger_hash: str = ""
    safe_fallback_utterance: str | None = None
