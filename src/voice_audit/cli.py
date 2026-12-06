"""CLI entrypoint for end-to-end verification, benchmarking, and console serving."""

from __future__ import annotations

import argparse
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

from .benchmark import run_benchmark
from .server import serve_console


def _default_policies_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "policies"


def _cmd_run(args: argparse.Namespace) -> int:
    policies_dir = Path(args.policies)
    print(f"[1/3] Running invariant & adversarial test suite...")
    tests_dir = Path(__file__).resolve().parents[2] / "tests"
    if tests_dir.is_dir():
        suite = unittest.defaultTestLoader.discover(str(tests_dir))
        runner = unittest.TextTestRunner(verbosity=1)
        result = runner.run(suite)
        if not result.wasSuccessful():
            print("Test suite failed; aborting benchmark.", file=sys.stderr)
            return 1

    print(f"\n[2/3] Running {args.calls:,}-call streaming audit benchmark ({args.workers} worker threads)...")
    report = run_benchmark(
        policies_dir=policies_dir,
        num_calls=args.calls,
        workers=args.workers,
        seed=args.seed,
    )

    print("\n[3/3] Empirical Benchmark & Calibration Summary")
    print("-" * 64)
    print(f"Calls audited             : {report.calls_processed:,}")
    print(f"Turns audited             : {report.turns_processed:,}")
    print(f"Wall time                 : {report.wall_time_sec:.3f} s")
    print(f"Throughput                : {report.calls_per_sec:,.0f} calls/s ({report.turns_per_sec:,.0f} turns/s)")
    print(f"100k-call projected time  : {report.projected_100k_calls_sec:.2f} s")
    print(
        f"Turn latency (us)         : p50={report.p50_us:.1f}  p95={report.p95_us:.1f}  "
        f"p99={report.p99_us:.1f}  p99.9={report.p999_us:.1f}"
    )
    print(f"Adversarial recall        : {report.adversarial_recall:.2%}")
    print(f"Benign false-positive rate: {report.false_positive_rate:.2%}")
    print(
        f"Tier-2 Out-of-Sample Eval : P={report.classifier_eval.precision:.3f}  "
        f"R={report.classifier_eval.recall:.3f}  F1={report.classifier_eval.f1:.3f}  "
        f"AUROC={report.classifier_eval.auroc:.3f}  Brier={report.classifier_eval.brier_score:.4f}  "
        f"ECE={report.classifier_eval.ece:.4f}"
    )
    print(f"Tier-3 Escalations closed : {report.tier3_resolved}")
    print(f"SHA-256 Ledger Integrity  : {'INTACT' if report.ledger_intact else 'CORRUPTED'} ({report.ledger_entries_checked:,} entries)")
    print("-" * 64)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"Wrote JSON report -> {out_path}")

    return 0 if report.ledger_intact and report.adversarial_recall >= 0.99 else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-audit", description="Yubi AI Voice Agent Safety & Invariant Framework")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run tests + streaming scale benchmark end-to-end")
    p_run.add_argument("--policies", default=str(_default_policies_dir()), help="Policy directory path")
    p_run.add_argument("--calls", type=int, default=10_000, help="Number of calls to simulate and audit")
    p_run.add_argument("--workers", type=int, default=4, help="Concurrent worker threads")
    p_run.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    p_run.add_argument("--out", default="artifacts/benchmark_report.json", help="Output JSON report path")

    p_srv = sub.add_parser("serve", help="Start interactive Audit Operations Console")
    p_srv.add_argument("--policies", default=str(_default_policies_dir()), help="Policy directory path")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        return _cmd_run(args)
    if args.cmd == "serve":
        serve_console(Path(args.policies), host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
