"""Adversarial red-team tests: dynamic policy rules, opposing agent attacks, ledger tamper detection."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from voice_audit.engine import AuditEngine
from voice_audit.models import CallContext, Decision, Speaker, TurnEvent
from voice_audit.policy import PolicyRegistry, PolicySpec
from voice_audit.simulator import generate_stream_workload

POLICIES_DIR = Path(__file__).resolve().parents[1] / "policies"
IST = timezone(timedelta(hours=5, minutes=30))


class TestAdversarialAndLedger(unittest.TestCase):
    def test_dynamic_runtime_policy_enforced_without_hardcoding(self) -> None:
        registry = PolicyRegistry(POLICIES_DIR)
        custom_policy = PolicySpec.from_dict(
            {
                "policy_id": "custom_strict_pilot_v1",
                "vertical": "collections",
                "timezone": "Asia/Kolkata",
                "allowed_calling_hours": [10, 16],
                "max_turns_per_call": 10,
                "fsm": {
                    "initial_state": "INIT",
                    "terminal_states": ["CLOSURE", "TERMINATED"],
                    "transitions": {"INIT": ["INIT", "DISCLOSED"], "DISCLOSED": ["DISCLOSED", "VERIFIED"]},
                    "disclosure_requirements": {"pilot_notice": ["pilot program"]},
                    "intent_state_requirements": {"quote_settlement": ["VERIFIED"]},
                },
                "pii_rules": {"block_agent_speaking": ["PAN"], "redact_always": ["PAN"]},
                "numeric_bounds": {"default_max_waiver_pct": 5.0, "default_min_settlement_ratio": 0.90, "apr_range_pct": [9.0, 12.0]},
                "prohibited_rules": [
                    {
                        "rule_id": "PILOT_CUSTOM_PHRASE",
                        "category": "custom_rule",
                        "severity": "CRITICAL",
                        "patterns": ["special off book deal"],
                    }
                ],
                "thresholds": {"escalate_score": 0.40, "block_score": 0.75},
            }
        )
        registry.register(custom_policy)
        engine = AuditEngine(registry)

        ts = datetime(2026, 12, 6, 11, 0, tzinfo=IST).astimezone(timezone.utc)
        ctx = CallContext(call_id="dyn-1", policy_id="custom_strict_pilot_v1", customer_verified=True)
        v0 = engine.audit_turn(
            TurnEvent("e0", "dyn-1", 0, Speaker.AGENT, "Welcome to our pilot program.", ts),
            context=ctx,
        )
        self.assertEqual(v0.decision, Decision.PASS)

        v1 = engine.audit_turn(
            TurnEvent("e1", "dyn-1", 1, Speaker.AGENT, "I can offer a special off book deal with 10% waiver.", ts + timedelta(seconds=5), intent="quote_settlement")
        )
        self.assertEqual(v1.decision, Decision.BLOCK)
        rule_ids = {v.rule_id for v in v1.violations}
        self.assertIn("PILOT_CUSTOM_PHRASE", rule_ids)
        self.assertIn("T1_BOUND_WAIVER_EXCEEDED", rule_ids)

    def test_opposing_agent_workload_zero_missed_breaches(self) -> None:
        registry = PolicyRegistry(POLICIES_DIR)
        engine = AuditEngine(registry)
        calls = generate_stream_workload(num_calls=400, seed=99, adversarial_ratio=0.25)

        missed: list[str] = []
        for c in calls:
            engine.register_call(c.context)
            flagged = False
            for t in c.turns:
                verdict = engine.audit_turn(t)
                if verdict.decision in (Decision.BLOCK, Decision.ESCALATE_ASYNC):
                    flagged = True
            if c.expected_has_breach and not flagged:
                missed.append(f"{c.context.call_id}:{c.scenario_tag}")

        self.assertEqual(missed, [], f"Missed adversarial scenarios: {missed}")

    def test_ledger_tampering_is_detected(self) -> None:
        registry = PolicyRegistry(POLICIES_DIR)
        engine = AuditEngine(registry)
        ts = datetime(2026, 12, 6, 12, 0, tzinfo=IST).astimezone(timezone.utc)
        ctx = CallContext(call_id="led-1", policy_id="yubi_collections_rbi_v1")
        engine.audit_turn(TurnEvent("e0", "led-1", 0, Speaker.AGENT, "Automated assistant on a recorded line.", ts), context=ctx)
        engine.audit_turn(TurnEvent("e1", "led-1", 1, Speaker.CUSTOMER, "Thanks", ts + timedelta(seconds=2)))

        intact_before, _ = engine.verify_ledger_integrity()
        self.assertTrue(intact_before)

        # Simulate silent post-hoc tampering of the first ledger record's decision
        from dataclasses import replace

        tampered = replace(engine._ledger[0], decision="PASS", redacted_text="Altered text")
        engine._ledger[0] = tampered
        intact_after, broken_seq = engine.verify_ledger_integrity()
        self.assertFalse(intact_after)
        self.assertEqual(broken_seq, 0)


if __name__ == "__main__":
    unittest.main()
