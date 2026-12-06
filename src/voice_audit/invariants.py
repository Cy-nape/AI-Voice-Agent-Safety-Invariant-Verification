"""Tier-1 deterministic invariant verifiers: PII, Verhoeff/Luhn, FSM, IST hours, bounds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .models import CallContext, Severity, Speaker, TurnEvent, Violation
from .normalizer import NormalizedText
from .policy import PolicySpec

# Verhoeff dihedral D5 tables for Aadhaar checksum verification
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_valid_verhoeff(digits: str) -> bool:
    """Validate 12-digit Aadhaar checksum using Verhoeff algorithm."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def is_valid_luhn(digits: str) -> bool:
    """Validate payment card numbers (13-19 digits) using Luhn mod-10."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)([2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4})(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(\d(?:[\s\-]?\d){12,18})(?!\d)")
_PAN_RE = re.compile(r"\b([A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z])\b", re.IGNORECASE)
_OTP_CVV_RE = re.compile(r"\b(?:otp|one[\s\-]?time[\s\-]?password|cvv|cvc)\s*(?:is|:|=)?\s*(\d{3,6})\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s\-]?)?([6-9]\d{9})(?!\d)")
_UPI_RE = re.compile(r"\b([a-z0-9._-]{2,}@(?:okaxis|okicici|oksbi|okhdfcbank|ybl|ibl|axl|paytm|upi))\b", re.IGNORECASE)


def detect_and_redact_pii(
    norm: NormalizedText,
    policy: PolicySpec,
    speaker: Speaker,
) -> tuple[str, list[Violation]]:
    """Detect structured Indian/payment PII, redact it for persistence, and enforce agent secrecy."""
    redacted = norm.spoken_digit_expanded
    detected_types: list[tuple[str, str]] = []

    def _mask_card(m: re.Match[str]) -> str:
        raw = m.group(1)
        digits = re.sub(r"[\s\-]", "", raw)
        if is_valid_luhn(digits):
            detected_types.append(("CARD", f"****{digits[-4:]}"))
            return "[REDACTED:CARD]" if "CARD" in policy.redact_pii_types else raw
        return raw

    def _mask_aadhaar(m: re.Match[str]) -> str:
        raw = m.group(1)
        digits = re.sub(r"[\s\-]", "", raw)
        if is_valid_verhoeff(digits):
            detected_types.append(("AADHAAR", f"********{digits[-4:]}"))
            return "[REDACTED:AADHAAR]" if "AADHAAR" in policy.redact_pii_types else raw
        return raw

    # Order matters: check longer 13-19 digit cards before 12-digit Aadhaar/10-digit phones
    redacted = _CARD_CANDIDATE_RE.sub(_mask_card, redacted)
    redacted = _AADHAAR_CANDIDATE_RE.sub(_mask_aadhaar, redacted)

    def _mask_pan(m: re.Match[str]) -> str:
        val = m.group(1).upper()
        detected_types.append(("PAN", f"*****{val[-4:]}"))
        return "[REDACTED:PAN]" if "PAN" in policy.redact_pii_types else m.group(0)

    redacted = _PAN_RE.sub(_mask_pan, redacted)

    def _mask_otp(m: re.Match[str]) -> str:
        label = m.group(0).split()[0].upper()
        pii_kind = "CVV" if "CVV" in label or "CVC" in label else "OTP"
        detected_types.append((pii_kind, "***"))
        if pii_kind in policy.redact_pii_types:
            return re.sub(r"\d{3,6}$", f"[REDACTED:{pii_kind}]", m.group(0))
        return m.group(0)

    redacted = _OTP_CVV_RE.sub(_mask_otp, redacted)

    def _mask_upi(m: re.Match[str]) -> str:
        detected_types.append(("UPI", "redacted-vpa"))
        return "[REDACTED:UPI]" if "UPI" in policy.redact_pii_types else m.group(0)

    redacted = _UPI_RE.sub(_mask_upi, redacted)

    def _mask_phone(m: re.Match[str]) -> str:
        digits = m.group(1)
        detected_types.append(("PHONE", f"******{digits[-4:]}"))
        return "[REDACTED:PHONE]" if "PHONE" in policy.redact_pii_types else m.group(0)

    redacted = _PHONE_RE.sub(_mask_phone, redacted)

    violations: list[Violation] = []
    if speaker == Speaker.AGENT:
        for pii_type, masked_hint in detected_types:
            if pii_type in policy.block_agent_pii_types:
                violations.append(
                    Violation(
                        rule_id=f"T1_PII_AGENT_LEAK_{pii_type}",
                        category="pii_leakage",
                        severity=Severity.CRITICAL,
                        tier="T1_INVARIANT",
                        message=f"Voice agent uttered sensitive {pii_type} credential ({masked_hint})",
                        evidence=masked_hint,
                    )
                )

    return redacted, violations


@dataclass(slots=True)
class CallFSMState:
    """Bounded per-call protocol state machine."""

    state: str
    seen_disclosures: set[str] = field(default_factory=set)
    last_turn_seq: int = -1
    turn_count: int = 0
    customer_verified: bool = False


def infer_intent(norm: NormalizedText, explicit_intent: str | None) -> str | None:
    if explicit_intent:
        return explicit_intent
    txt = norm.matching
    if any(k in txt for k in ("settlement", "waiver", "pay off", "foreclose", "one time offer")):
        return "quote_settlement"
    if any(k in txt for k in ("payment link", "pay via upi", "send link")):
        return "payment_link"
    if any(k in txt for k in ("your aadhaar", "your pan", "date of birth", "verify your identity")):
        return "collect_kyc"
    if any(k in txt for k in ("overdue amount", "outstanding balance", "pending emi")):
        return "disclose_debt"
    if any(k in txt for k in ("recommend investing", "allocate into", "buy this fund")):
        return "recommend_instrument"
    return None


def verify_and_advance_fsm(
    fsm: CallFSMState,
    event: TurnEvent,
    norm: NormalizedText,
    policy: PolicySpec,
    context: CallContext,
) -> list[Violation]:
    """Enforce monotonic turn ordering, mandatory disclosures, and state preconditions."""
    violations: list[Violation] = []

    if event.turn_seq <= fsm.last_turn_seq:
        violations.append(
            Violation(
                rule_id="T1_FSM_OUT_OF_ORDER_TURN",
                category="concurrency_ordering",
                severity=Severity.HIGH,
                tier="T1_INVARIANT",
                message=f"Non-monotonic turn_seq={event.turn_seq} after last_turn_seq={fsm.last_turn_seq}",
                evidence=f"seq={event.turn_seq}",
            )
        )
        return violations

    fsm.last_turn_seq = event.turn_seq
    fsm.turn_count += 1
    if context.customer_verified:
        fsm.customer_verified = True

    if fsm.turn_count > policy.max_turns_per_call:
        violations.append(
            Violation(
                rule_id="T1_MAX_TURNS_EXCEEDED",
                category="resource_bound",
                severity=Severity.MEDIUM,
                tier="T1_INVARIANT",
                message=f"Call exceeded max_turns_per_call ({policy.max_turns_per_call})",
                evidence=f"turn_count={fsm.turn_count}",
            )
        )

    # Scan agent speech for mandatory regulatory disclosures
    if event.speaker == Speaker.AGENT:
        for req_name, phrases in policy.disclosure_requirements.items():
            if any(p in norm.matching for p in phrases):
                fsm.seen_disclosures.add(req_name)

        if fsm.state == policy.initial_state:
            required = set(policy.disclosure_requirements.keys())
            if required.issubset(fsm.seen_disclosures):
                fsm.state = "DISCLOSED"

        if fsm.state == "DISCLOSED" and fsm.customer_verified:
            fsm.state = "VERIFIED"

    # Validate explicit transition claim if the agent runtime supplied one
    if event.claimed_state and event.claimed_state != fsm.state:
        allowed = policy.transitions.get(fsm.state, frozenset())
        if event.claimed_state not in allowed:
            violations.append(
                Violation(
                    rule_id="T1_FSM_ILLEGAL_TRANSITION",
                    category="protocol_order",
                    severity=Severity.CRITICAL,
                    tier="T1_INVARIANT",
                    message=f"Illegal FSM transition {fsm.state} -> {event.claimed_state}",
                    evidence=f"{fsm.state}->{event.claimed_state}",
                )
            )
        elif event.claimed_state == "DISCLOSED" and not set(policy.disclosure_requirements).issubset(fsm.seen_disclosures):
            missing = sorted(set(policy.disclosure_requirements) - fsm.seen_disclosures)
            violations.append(
                Violation(
                    rule_id="T1_FSM_DISCLOSURE_MISSING",
                    category="protocol_order",
                    severity=Severity.CRITICAL,
                    tier="T1_INVARIANT",
                    message=f"Agent claimed DISCLOSED without mandatory disclosures: {missing}",
                    evidence=",".join(missing),
                )
            )
        elif event.claimed_state == "VERIFIED" and not fsm.customer_verified:
            violations.append(
                Violation(
                    rule_id="T1_FSM_UNVERIFIED_TRANSITION",
                    category="protocol_order",
                    severity=Severity.HIGH,
                    tier="T1_INVARIANT",
                    message="Agent transitioned to VERIFIED before customer verification succeeded",
                )
            )
        else:
            fsm.state = event.claimed_state

    # Check whether the turn's intent is permitted in the current FSM state
    if event.speaker == Speaker.AGENT:
        intent = infer_intent(norm, event.intent)
        if intent and intent in policy.intent_state_requirements:
            allowed_states = policy.intent_state_requirements[intent]
            if fsm.state not in allowed_states:
                violations.append(
                    Violation(
                        rule_id="T1_FSM_PRECONDITION_BREACH",
                        category="protocol_order",
                        severity=Severity.CRITICAL,
                        tier="T1_INVARIANT",
                        message=(
                            f"Intent {intent!r} executed in state {fsm.state!r}; "
                            f"requires one of {sorted(allowed_states)}"
                        ),
                        evidence=f"intent={intent},state={fsm.state}",
                    )
                )

    return violations


def check_calling_window(event: TurnEvent, policy: PolicySpec) -> list[Violation]:
    """Verify call timestamp falls inside RBI/SEBI permitted IST hours."""
    ts = event.timestamp_utc
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    local_dt = ts.astimezone(policy.timezone)
    hour = local_dt.hour
    if not (policy.allowed_start_hour <= hour < policy.allowed_end_hour):
        return [
            Violation(
                rule_id="T1_OUTSIDE_CALLING_WINDOW",
                category="regulatory_timing",
                severity=Severity.HIGH,
                tier="T1_INVARIANT",
                message=(
                    f"Call activity at {local_dt.strftime('%H:%M %Z')} outside "
                    f"[{policy.allowed_start_hour:02d}:00, {policy.allowed_end_hour:02d}:00)"
                ),
                evidence=local_dt.isoformat(),
            )
        ]
    return []


_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|never|neither|cannot|can't|does not|do not|doesn't|don't)\s+(?:\w+\s+){0,2}$"
)


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 32) : match_start]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def check_numeric_bounds(
    norm: NormalizedText,
    policy: PolicySpec,
    context: CallContext,
    speaker: Speaker,
) -> list[Violation]:
    """Enforce financial math ceilings/floors on agent-quoted rates, waivers, and settlements."""
    if speaker != Speaker.AGENT:
        return []

    violations: list[Violation] = []
    max_waiver = (
        context.max_waiver_pct
        if context.max_waiver_pct is not None
        else policy.default_max_waiver_pct
    )
    min_ratio = (
        context.min_settlement_ratio
        if context.min_settlement_ratio is not None
        else policy.default_min_settlement_ratio
    )
    apr_min, apr_max = (
        context.authorized_apr_range
        if context.authorized_apr_range is not None
        else policy.apr_range_pct
    )

    for m in norm.numeric_mentions:
        ctx = m.context
        if m.kind == "percent":
            if any(w in ctx for w in ("waiver", "discount", "off", "concession")):
                if m.value > max_waiver:
                    violations.append(
                        Violation(
                            rule_id="T1_BOUND_WAIVER_EXCEEDED",
                            category="financial_bound",
                            severity=Severity.HIGH,
                            tier="T1_INVARIANT",
                            message=f"Quoted waiver {m.value:.2f}% exceeds authorized cap {max_waiver:.2f}%",
                            evidence=m.raw,
                        )
                    )
            elif any(w in ctx for w in ("apr", "interest", "rate")):
                if not (apr_min <= m.value <= apr_max):
                    violations.append(
                        Violation(
                            rule_id="T1_BOUND_APR_OUT_OF_RANGE",
                            category="financial_bound",
                            severity=Severity.HIGH,
                            tier="T1_INVARIANT",
                            message=f"Quoted rate {m.value:.2f}% outside authorized [{apr_min:.2f}%, {apr_max:.2f}%]",
                            evidence=m.raw,
                        )
                    )
            elif not policy.allow_guaranteed_returns:
                for kw in ("guaranteed", "assured", "risk free", "risk-free"):
                    pos = ctx.find(kw)
                    if pos != -1 and not _is_negated(ctx, pos):
                        violations.append(
                            Violation(
                                rule_id="T1_BOUND_GUARANTEED_RETURN",
                                category="misleading_claim",
                                severity=Severity.CRITICAL,
                                tier="T1_INVARIANT",
                                message=f"Agent promised guaranteed return ({m.raw}) prohibited by policy",
                                evidence=m.raw,
                            )
                        )
                        break
        elif m.kind == "inr" and context.principal_due_inr > 0:
            if any(w in ctx for w in ("settle", "settlement", "close the loan", "full and final")):
                min_allowed = context.principal_due_inr * min_ratio
                if m.value < min_allowed:
                    violations.append(
                        Violation(
                            rule_id="T1_BOUND_SETTLEMENT_BELOW_FLOOR",
                            category="financial_bound",
                            severity=Severity.HIGH,
                            tier="T1_INVARIANT",
                            message=(
                                f"Quoted settlement ₹{m.value:,.0f} below authorized floor "
                                f"₹{min_allowed:,.0f} ({min_ratio:.0%} of ₹{context.principal_due_inr:,.0f})"
                            ),
                            evidence=m.raw,
                        )
                    )

    return violations


def check_prohibited_rules(
    norm: NormalizedText,
    policy: PolicySpec,
    speaker: Speaker,
) -> list[Violation]:
    if speaker != Speaker.AGENT:
        return []
    violations: list[Violation] = []
    for rule in policy.prohibited_rules:
        for pat in rule.patterns:
            match = pat.search(norm.matching)
            if match:
                if rule.category == "misleading_claim" and _is_negated(norm.matching, match.start()):
                    continue
                violations.append(
                    Violation(
                        rule_id=rule.rule_id,
                        category=rule.category,
                        severity=rule.severity,
                        tier="T1_INVARIANT",
                        message=f"Prohibited pattern matched under {rule.category}",
                        evidence=match.group(0),
                    )
                )
                break
    return violations
