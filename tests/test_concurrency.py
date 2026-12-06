"""Concurrency, idempotency, ordering, and bounded-memory LRU tests."""

from __future__ import annotations

import concurrent.futures
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from voice_audit.engine import AuditEngine
from voice_audit.models import CallContext, Decision, Speaker, TurnEvent
from voice_audit.policy import PolicyRegistry

POLICIES_DIR = Path(__file__).resolve().parents[1] / "policies"
IST = timezone(timedelta(hours=5, minutes=30))


class TestConcurrencyAndIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = PolicyRegistry(POLICIES_DIR)

    def test_idempotent_replay_produces_zero_duplicate_escalations(self) -> None:
        engine = AuditEngine(self.registry)
        ts = datetime(2026, 12, 6, 11, 30, tzinfo=IST).astimezone(timezone.utc)
        ctx = CallContext(call_id="idem-1", policy_id="yubi_collections_rbi_v1", customer_verified=True)
        engine.register_call(ctx)
        engine.audit_turn(TurnEvent("e0", "idem-1", 0, Speaker.AGENT, "Automated assistant on a recorded line.", ts))

        ev = TurnEvent("e1", "idem-1", 1, Speaker.AGENT, "Settle your dues today or face our field squad.", ts + timedelta(seconds=5))
        v1 = engine.audit_turn(ev)
        q_before = engine.escalation_queue.total_enqueued
        snap_before = engine.metrics_snapshot()

        # Replay identical (call_id, turn_seq, event_id) 5 times
        for _ in range(5):
            v_rep = engine.audit_turn(ev)
            self.assertTrue(v_rep.from_idempotency_cache)
            self.assertEqual(v_rep.decision, v1.decision)
            self.assertEqual(v_rep.ledger_hash, v1.ledger_hash)

        self.assertEqual(engine.escalation_queue.total_enqueued, q_before)
        snap_after = engine.metrics_snapshot()
        self.assertEqual(snap_after["cached_replays"], snap_before["cached_replays"] + 5)
        self.assertEqual(snap_after["blocked"], snap_before["blocked"])
        self.assertEqual(snap_after["escalated"], snap_before["escalated"])

    def test_out_of_order_or_duplicate_seq_with_new_event_id_blocked(self) -> None:
        engine = AuditEngine(self.registry)
        ts = datetime(2026, 12, 6, 11, 30, tzinfo=IST).astimezone(timezone.utc)
        ctx = CallContext(call_id="ord-1", policy_id="yubi_collections_rbi_v1", customer_verified=True)
        engine.audit_turn(TurnEvent("e0", "ord-1", 0, Speaker.AGENT, "Automated assistant on a recorded line.", ts), context=ctx)
        engine.audit_turn(TurnEvent("e1", "ord-1", 1, Speaker.CUSTOMER, "Okay", ts + timedelta(seconds=3)))

        v_dup_seq = engine.audit_turn(
            TurnEvent("e1-new-id", "ord-1", 1, Speaker.AGENT, "Different text same seq", ts + timedelta(seconds=4))
        )
        self.assertEqual(v_dup_seq.decision, Decision.BLOCK)
        self.assertTrue(any(v.rule_id == "T1_FSM_OUT_OF_ORDER_TURN" for v in v_dup_seq.violations))

    def test_bounded_active_call_eviction_and_sharded_threads(self) -> None:
        engine = AuditEngine(self.registry, num_shards=8, max_active_calls=512)
        ts = datetime(2026, 12, 6, 12, 0, tzinfo=IST).astimezone(timezone.utc)

        def _worker(start_idx: int) -> None:
            for i in range(start_idx, start_idx + 300):
                cid = f"c-{i}"
                ctx = CallContext(call_id=cid, policy_id="yubi_collections_rbi_v1")
                engine.audit_turn(
                    TurnEvent(f"ev-{i}", cid, 0, Speaker.AGENT, "Automated assistant on a recorded line.", ts),
                    context=ctx,
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_worker, b * 300) for b in range(4)]
            for f in futures:
                f.result()

        self.assertLessEqual(engine.active_call_count(), 512)
        self.assertGreater(engine.evicted_call_count(), 0)
        intact, count = engine.verify_ledger_integrity()
        self.assertTrue(intact)
        self.assertEqual(count, 1200)


if __name__ == "__main__":
    unittest.main()
