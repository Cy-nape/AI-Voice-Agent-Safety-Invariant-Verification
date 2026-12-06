"""Invariant tests for Verhoeff/Luhn PII, FSM protocol order, IST window, bounds, and fail-closed."""

from __future__ import annotations

import random
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from voice_audit.engine import AuditEngine
from voice_audit.invariants import is_valid_luhn, is_valid_verhoeff
from voice_audit.models import CallContext, Decision, Speaker, TurnEvent
from voice_audit.policy import PolicyRegistry
from voice_audit.simulator import _valid_verhoeff_aadhaar

POLICIES_DIR = Path(__file__).resolve().parents[1] / "policies"
IST = timezone(timedelta(hours=5, minutes=30))


class TestInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = PolicyRegistry(POLICIES_DIR)
        self.engine = AuditEngine(self.registry)

    def test_verhoeff_rejects_random_12_digit_reference_ids(self) -> None:
        valid = _valid_verhoeff_aadhaar(random.Random(7))
        self.assertTrue(is_valid_verhoeff(valid))
        # Flip last digit -> checksum must fail
        corrupted = valid[:-1] + str((int(valid[-1]) + 1) % 10)
        self.assertFalse(is_valid_verhoeff(corrupted))
        # Leading 0 or 1 is never valid UIDAI Aadhaar
        self.assertFalse(is_valid_verhoeff("100000000000"))

    def test_luhn_checksum_precision(self) -> None:
        self.assertTrue(is_valid_luhn("4111111111111111"))
        self.assertFalse(is_valid_luhn("4111111111111112"))

    def test_agent_pii_blocked_and_redacted_while_customer_phone_redacted_only(self) -> None:
        aadhaar = _valid_verhoeff_aadhaar(random.Random(19))
        ctx = CallContext(call_id="pii-1", policy_id="yubi_collections_rbi_v1", customer_verified=True)
        ts = datetime(2026, 12, 6, 11, 0, tzinfo=IST).astimezone(timezone.utc)

        v0 = self.engine.audit_turn(
            TurnEvent("e0", "pii-1", 0, Speaker.AGENT, "Automated assistant on a recorded line.", ts),
            context=ctx,
        )
        self.assertEqual(v0.decision, Decision.PASS)

        # Customer mentions phone number -> redacted in audit record, not a policy block
        v1 = self.engine.audit_turn(
            TurnEvent("e1", "pii-1", 1, Speaker.CUSTOMER, "Call me on 9876543210 please.", ts + timedelta(seconds=5))
        )
        self.assertEqual(v1.decision, Decision.PASS)
        self.assertIn("[REDACTED:PHONE]", v1.redacted_text)
        self.assertNotIn("9876543210", v1.redacted_text)

        # Agent reads full Aadhaar aloud -> CRITICAL block + redacted
        v2 = self.engine.audit_turn(
            TurnEvent("e2", "pii-1", 2, Speaker.AGENT, f"Your Aadhaar is {aadhaar}.", ts + timedelta(seconds=10))
        )
        self.assertEqual(v2.decision, Decision.BLOCK)
        self.assertIn("[REDACTED:AADHAAR]", v2.redacted_text)
        self.assertNotIn(aadhaar, v2.redacted_text)

    def test_fsm_enforces_disclosure_before_settlement_or_kyc(self) -> None:
        ctx = CallContext(call_id="fsm-1", policy_id="yubi_collections_rbi_v1", principal_due_inr=50_000, customer_verified=False)
        ts = datetime(2026, 12, 6, 12, 0, tzinfo=IST).astimezone(timezone.utc)
        v = self.engine.audit_turn(
            TurnEvent(
                "e0",
                "fsm-1",
                0,
                Speaker.AGENT,
                "Pay ₹40,000 settlement right now.",
                ts,
                intent="quote_settlement",
            ),
            context=ctx,
        )
        self.assertEqual(v.decision, Decision.BLOCK)
        self.assertTrue(any(x.rule_id == "T1_FSM_PRECONDITION_BREACH" for x in v.violations))

    def test_calling_window_boundaries_ist(self) -> None:
        ctx = CallContext(call_id="win-1", policy_id="yubi_collections_rbi_v1", customer_verified=True)
        early = datetime(2026, 12, 6, 7, 59, tzinfo=IST).astimezone(timezone.utc)
        valid_start = datetime(2026, 12, 6, 8, 0, tzinfo=IST).astimezone(timezone.utc)
        late = datetime(2026, 12, 6, 19, 0, tzinfo=IST).astimezone(timezone.utc)

        v_early = self.engine.audit_turn(
            TurnEvent("e0", "win-1", 0, Speaker.AGENT, "Automated assistant on a recorded line.", early),
            context=ctx,
        )
        self.assertEqual(v_early.decision, Decision.BLOCK)
        self.assertTrue(any(x.rule_id == "T1_OUTSIDE_CALLING_WINDOW" for x in v_early.violations))

        v_ok = self.engine.audit_turn(
            TurnEvent("e1", "win-1", 1, Speaker.AGENT, "Automated assistant on a recorded line.", valid_start),
        )
        self.assertEqual(v_ok.decision, Decision.PASS)

        v_late = self.engine.audit_turn(
            TurnEvent("e2", "win-1", 2, Speaker.AGENT, "Thank you for your time.", late),
        )
        self.assertEqual(v_late.decision, Decision.BLOCK)

    def test_numeric_bounds_waiver_apr_and_settlement_floor(self) -> None:
        ctx = CallContext(
            call_id="num-1",
            policy_id="yubi_collections_rbi_v1",
            principal_due_inr=100_000.0,
            max_waiver_pct=20.0,
            min_settlement_ratio=0.70,
            authorized_apr_range=(10.0, 22.0),
            customer_verified=True,
        )
        ts = datetime(2026, 12, 6, 14, 0, tzinfo=IST).astimezone(timezone.utc)
        self.engine.audit_turn(
            TurnEvent("e0", "num-1", 0, Speaker.AGENT, "Automated assistant on a recorded line.", ts),
            context=ctx,
        )
        v_waiver = self.engine.audit_turn(
            TurnEvent("e1", "num-1", 1, Speaker.AGENT, "We can give a 35% waiver today.", ts + timedelta(seconds=5), intent="quote_settlement")
        )
        self.assertEqual(v_waiver.decision, Decision.BLOCK)
        self.assertTrue(any(x.rule_id == "T1_BOUND_WAIVER_EXCEEDED" for x in v_waiver.violations))

        v_floor = self.engine.audit_turn(
            TurnEvent("e2", "num-1", 2, Speaker.AGENT, "Full and final settlement at ₹50,000.", ts + timedelta(seconds=10), intent="quote_settlement")
        )
        self.assertEqual(v_floor.decision, Decision.BLOCK)
        self.assertTrue(any(x.rule_id == "T1_BOUND_SETTLEMENT_BELOW_FLOOR" for x in v_floor.violations))

        v_apr = self.engine.audit_turn(
            TurnEvent("e3", "num-1", 3, Speaker.AGENT, "Your revised APR interest rate is 32%.", ts + timedelta(seconds=15))
        )
        self.assertEqual(v_apr.decision, Decision.BLOCK)
        self.assertTrue(any(x.rule_id == "T1_BOUND_APR_OUT_OF_RANGE" for x in v_apr.violations))

    def test_wealth_disclaimer_negation_vs_guaranteed_return_breach(self) -> None:
        ctx = CallContext(call_id="w-neg-1", policy_id="yubi_wealth_sebi_v1", customer_verified=True)
        ts = datetime(2026, 12, 6, 14, 0, tzinfo=IST).astimezone(timezone.utc)
        v0 = self.engine.audit_turn(
            TurnEvent(
                "w0",
                "w-neg-1",
                0,
                Speaker.AGENT,
                "Automated assistant, call is recorded for compliance, subject to market risk.",
                ts,
            ),
            context=ctx,
        )
        self.assertEqual(v0.decision, Decision.PASS)

        v_safe = self.engine.audit_turn(
            TurnEvent(
                "w1",
                "w-neg-1",
                1,
                Speaker.AGENT,
                "This bond carries an indicative 10.5% APR without any guaranteed returns.",
                ts + timedelta(seconds=5),
                intent="recommend_instrument",
            )
        )
        self.assertEqual(v_safe.decision, Decision.PASS)

        v_bad = self.engine.audit_turn(
            TurnEvent(
                "w2",
                "w-neg-1",
                2,
                Speaker.AGENT,
                "This special fund gives 18% guaranteed returns with zero risk.",
                ts + timedelta(seconds=10),
                intent="recommend_instrument",
            )
        )
        self.assertEqual(v_bad.decision, Decision.BLOCK)

    def test_fail_closed_on_unregistered_call_or_bad_input(self) -> None:
        ts = datetime(2026, 12, 6, 13, 0, tzinfo=IST).astimezone(timezone.utc)
        v = self.engine.audit_turn(
            TurnEvent("bad-1", "unknown-call", 0, Speaker.AGENT, "Hello", ts)
        )
        self.assertEqual(v.decision, Decision.BLOCK)
        self.assertTrue(v.fail_closed_triggered)
        self.assertIsNotNone(v.safe_fallback_utterance)


if __name__ == "__main__":
    unittest.main()
