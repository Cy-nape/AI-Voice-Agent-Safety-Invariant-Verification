# Yubi Voice Agent Safety & Invariant Verification

Real-time compliance, safety, and protocol-invariant verifier built for autonomous financial voice agents operating at **100,000+ calls/day** (~1.4M–2.0M turns/day).

## Architecture Flow

```text
TurnEvent + CallContext
   │
   ▼
[L0: Canonicalizer & De-obfuscator]   NFKC, zero-width strip, homoglyphs, leetspeak, spoken digits/INR
   │
   ▼
[L1: Hard Deterministic Invariants]  Protocol FSM, RBI/SEBI IST hours, Verhoeff/Luhn/PAN PII, numeric bounds
   │   ├── CRITICAL / HIGH breach ──▶ BLOCK (+ safe fallback utterance)
   │
   ▼
[L2: Calibrated Semantic Risk]       Signed hashed word/char n-grams + L2 logistic + Platt scaling
   │   ├── p >= 0.72 ───────────────▶ BLOCK
   │   ├── 0.36 <= p < 0.72 ────────▶ ESCALATE_ASYNC ──▶ [L3: Async Queue & Judge]
   │   └── p < 0.36 ────────────────▶ PASS
   │
   ▼
[SHA-256 Hash-Chained Audit Ledger]  PII-redacted, idempotent, tamper-evident log
```

## Repository Layout

```text
.
├── README.md                  # Architecture and run commands
├── SUBMISSION.md              # Technical write-up (<=800 words)
├── Dockerfile                 # Pinned Python 3.12.8 container
├── Makefile                   # Convenience targets
├── pyproject.toml             # Zero external runtime dependencies
├── policies/
│   ├── collections_rbi.json   # RBI Fair Practices Code + DPDPA policy
│   └── wealth_sebi.json       # SEBI advisory & suitability policy
├── src/voice_audit/
│   ├── models.py              # TurnEvent, CallContext, AuditVerdict, Violation
│   ├── policy.py              # Declarative JSON policy loader & validator
│   ├── normalizer.py          # L0 de-obfuscation, spoken-number & INR parser
│   ├── invariants.py          # L1 FSM, Verhoeff/Luhn/PAN, IST hours, numeric bounds
│   ├── classifier.py          # L2 TF-IDF hashed linear scorer + 5-fold Platt scaling
│   ├── escalation.py          # L3 bounded async escalation queue & judge protocol
│   ├── engine.py              # 64-shard LRU AuditEngine, idempotency, SHA-256 ledger
│   ├── simulator.py           # Mixed compliant + 8-mode adversarial call generator
│   ├── benchmark.py           # Throughput, p50-p99.9 latency, and ECE evaluator
│   ├── server.py              # Local HTTP Audit Console server
│   ├── static/index.html      # Interactive browser console
│   └── cli.py                 # `voice-audit` CLI entrypoint
└── tests/                     # Unit, invariant, concurrency, and red-team suites
```

## One-Command Execution

Run the full invariant test suite and 10,000-call streaming benchmark (completes in ~6 seconds):

```sh
make run
```

Or directly without `make`:

```sh
PYTHONPATH=src python3 -m voice_audit run --calls 10000 --workers 1
```

### Containerized Execution

```sh
docker build -t yubi-voice-audit:latest .
docker run --rm yubi-voice-audit:latest
```

### Additional Commands

- Run tests only: `make test`
- Start the interactive Audit Operations Console (`http://127.0.0.1:8765`): `make serve`
- Stress test with 25,000 calls across 4 threads: `make bench`

## Audit Operations Console

Run `make serve` locally (or deploy the serverless demo preview via `vercel.json` + `api/index.py`) to inspect live metrics, redacted audit streams, and test adversarial utterances interactively:

![Audit Operations Console](doc/screenshots/console-overview.png)

![Live Verdict Inspector](doc/screenshots/verdict-inspector.png)
