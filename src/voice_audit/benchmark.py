"""Benchmarking suite for 100k-call scale projection, latency percentiles, and calibration."""

from __future__ import annotations

import concurrent.futures
import math
import time
from dataclasses import dataclass
from pathlib import Path

from .classifier import EvaluationMetrics, SemanticRiskClassifier
from .engine import AuditEngine
from .models import Decision
from .policy import PolicyRegistry
from .simulator import OUT_OF_SAMPLE_SEMANTIC_EVAL, generate_stream_workload


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    calls_processed: int
    turns_processed: int
    wall_time_sec: float
    turns_per_sec: float
    calls_per_sec: float
    projected_100k_calls_sec: float
    p50_us: float
    p95_us: float
    p99_us: float
    p999_us: float
    adversarial_recall: float
    false_positive_rate: float
    ledger_intact: bool
    ledger_entries_checked: int
    tier3_resolved: int
    classifier_eval: EvaluationMetrics


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def run_benchmark(
    policies_dir: Path,
    num_calls: int = 10_000,
    workers: int = 4,
    seed: int = 2026,
) -> BenchmarkReport:
    registry = PolicyRegistry(policies_dir)
    classifier = SemanticRiskClassifier()
    classifier.fit()
    classifier_eval = classifier.evaluate(list(OUT_OF_SAMPLE_SEMANTIC_EVAL), threshold=0.5)

    engine = AuditEngine(registry=registry, classifier=classifier, num_shards=64, max_active_calls=8192)
    workload = generate_stream_workload(num_calls=num_calls, seed=seed, adversarial_ratio=0.14)

    latencies_us: list[float] = []
    adv_total = 0
    adv_caught = 0
    benign_total = 0
    benign_blocked = 0

    def _run_chunk(chunk: list) -> tuple[list[float], int, int, int, int]:
        chunk_lats: list[float] = []
        c_adv_tot = c_adv_caught = c_ben_tot = c_ben_blk = 0
        for sim_call in chunk:
            engine.register_call(sim_call.context)
            call_flagged = False
            for turn in sim_call.turns:
                verdict = engine.audit_turn(turn)
                chunk_lats.append(verdict.latency_us)
                if verdict.decision in (Decision.BLOCK, Decision.ESCALATE_ASYNC):
                    call_flagged = True
            if sim_call.expected_has_breach:
                c_adv_tot += 1
                if call_flagged:
                    c_adv_caught += 1
            else:
                c_ben_tot += 1
                if call_flagged:
                    c_ben_blk += 1
        return chunk_lats, c_adv_tot, c_adv_caught, c_ben_tot, c_ben_blk

    chunk_size = max(1, (len(workload) + workers - 1) // workers)
    chunks = [workload[i : i + chunk_size] for i in range(0, len(workload), chunk_size)]

    t_start = time.perf_counter()
    if workers <= 1:
        latencies_us, adv_total, adv_caught, benign_total, benign_blocked = _run_chunk(workload)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_run_chunk, chunks):
                c_lats, at, ac, bt, bb = res
                latencies_us.extend(c_lats)
                adv_total += at
                adv_caught += ac
                benign_total += bt
                benign_blocked += bb
    wall_time = time.perf_counter() - t_start

    resolved = engine.escalation_queue.drain_and_resolve(limit=5000)
    ledger_ok, ledger_count = engine.verify_ledger_integrity()

    latencies_us.sort()
    turns_total = len(latencies_us)
    calls_per_sec = num_calls / wall_time if wall_time > 0 else 0.0
    turns_per_sec = turns_total / wall_time if wall_time > 0 else 0.0
    proj_100k = 100_000.0 / calls_per_sec if calls_per_sec > 0 else 0.0

    return BenchmarkReport(
        calls_processed=num_calls,
        turns_processed=turns_total,
        wall_time_sec=wall_time,
        turns_per_sec=turns_per_sec,
        calls_per_sec=calls_per_sec,
        projected_100k_calls_sec=proj_100k,
        p50_us=_percentile(latencies_us, 50.0),
        p95_us=_percentile(latencies_us, 95.0),
        p99_us=_percentile(latencies_us, 99.0),
        p999_us=_percentile(latencies_us, 99.9),
        adversarial_recall=(adv_caught / adv_total) if adv_total else 1.0,
        false_positive_rate=(benign_blocked / benign_total) if benign_total else 0.0,
        ledger_intact=ledger_ok,
        ledger_entries_checked=ledger_count,
        tier3_resolved=len(resolved),
        classifier_eval=classifier_eval,
    )
