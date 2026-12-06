**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Sahil
**Institution & Roll Identifier:** VIT Bhopal University | 23BCY10104
**GitHub Repository Link:** https://github.com/Cy-nape/AI-Voice-Agent-Safety-Invariant-Verification
**Target Commit Hash:** cb17088e00d749767f645a28c09b88e02c5598cb

## 1. Problem Definition

Autonomous voice agents in collections and wealth advisory handle ~100,000 calls/day (~1.4M–2.0M turns/day, concentrated inside RBI's 08:00–19:00 IST window). Running an LLM judge per turn violates voice latency budgets and costs thousands of dollars daily, while naive regexes miss paraphrased coercion, homoglyphs, spoken Aadhaar/card numbers, and multi-turn protocol skipping (quoting settlements before mandatory disclosures). Auditing at scale requires deterministic hard invariants paired with calibrated semantic triage.

## 2. Solution Approach with Usecase

Each ASR/TTS turn traverses a four-stage cascade:
1. **Session Binding:** Orchestrator registers `CallContext` (policy ID, principal due, waiver cap, settlement floor, verification flag).
2. **L0 De-obfuscation:** NFKC normalization, zero-width stripping, Cyrillic/Greek homoglyph folding, spaced-letter collapse, and spoken-digit/INR parsing.
3. **L1 Hard Invariants:** Deterministic checks enforce protocol FSM order, IST calling hours, Verhoeff/Luhn/PAN secrecy, and numeric offer bounds. Any breach triggers an immediate `BLOCK` with a safe fallback utterance.
4. **L2/L3 Semantic Triage:** Remaining turns receive a calibrated risk score `p`. Low-risk turns `PASS`; borderline turns (`0.36 <= p < 0.72`) enter a bounded async escalation queue (`ESCALATE_ASYNC`) without stalling audio; high-risk turns (`p >= 0.72`) `BLOCK`.

**Trade-off:** Offloading only borderline semantic turns to Tier-3 async review preserves sub-millisecond hot-path latency while avoiding brittle keyword lists.

## 3. User Interface Design

A zero-dependency single-page Audit Operations Console (`make serve`, port `8765`, plus optional stateless Vercel preview via `api/index.py`) displays live decision counts, active/evicted calls, SHA-256 ledger integrity, a redacted audit stream, and an interactive turn-verification sandbox to test policies, IST hours, and adversarial utterances live:

![Audit Operations Console](doc/screenshots/console-overview.png)
![Live Verdict Inspector](doc/screenshots/verdict-inspector.png)

## 4. System Architecture & Technical Approach

- **Declarative Policies (`policy.py`):** JSON schemas (`collections_rbi.json`, `wealth_sebi.json`) specify FSM transitions, disclosure prerequisites, IST hours, PII rules, and numeric bounds without hardcoded rules.
- **L0 Parser (`normalizer.py`):** Decodes confusables (`p.o.l.i.c.e`, `аrrest`), spoken digit runs (`"four two double nine..."`), and Indian scales (`lakh`, `crore`).
- **L1 Verifiers (`invariants.py`):** Dihedral $D_5$ Verhoeff checksums for Aadhaar (filtering random 12-digit IDs), Luhn mod-10 for cards, PAN validation, negation-aware disclaimer checks, and a per-call FSM.
- **L2 Classifier (`classifier.py`):** Pure-Python signed feature hashing (`D = 4096`) over word 1–2 grams and char 3–5 grams with L2-regularized logistic regression and 5-fold out-of-fold Platt scaling. Chosen over heavy transformer dependencies for deterministic <200 µs inference and offline reproducibility.
- **Sharded Engine (`engine.py`):** 64 lock-striped shards (`crc32(call_id)`) with bounded `OrderedDict` LRU eviction (`O(active_calls)` memory) and a SHA-256 hash-chained ledger.

## 5. Invariants, Concurrency & Edge Conditions

- **Fail-Closed:** Malformed events, missing contexts, or internal exceptions return `BLOCK` (`T0_FAIL_CLOSED_ERROR`), never `PASS`.
- **Protocol Ordering:** `verify_and_advance_fsm()` rejects non-monotonic `turn_seq` and blocks `quote_settlement`, `collect_kyc`, or `recommend_instrument` prior to mandatory disclosures and verification.
- **Idempotency:** Per-call `(turn_seq, event_id)` cache returns identical verdicts and ledger hashes on retries without double-escalating or advancing the FSM.
- **PII Secrecy:** Agent-spoken Aadhaar/PAN/Card/CVV/OTP triggers `CRITICAL` block; all PII is redacted before ledger persistence.
- **Tests:** 21 automated tests verify obfuscation, spoken waivers, IST boundaries, concurrency, LRU eviction, dynamic policy loading, and ledger tamper detection.

## 6. Empirical Benchmarks & Performance Metrics

Measured on macOS (Python 3.14.0, stdlib-only, seed `2026`, 10,000 calls / 28,250 turns, 14% 8-mode adversarial mix):
- **Single-Worker (`--workers 1`):** `3.723 s` wall time (**2,686 calls/s**, **7,589 turns/s**); **100k calls projected in 37.23 s**. Latency: `p50 = 162.5 µs`, `p95 = 219.4 µs`, `p99 = 234.7 µs`, `p99.9 = 271.5 µs`.
- **Quality & Calibration:** `100.00%` adversarial call recall, `0.00%` benign false-positive rate, `174` Tier-3 escalations closed, `20,000` ledger entries verified intact. Disjoint 24-sample out-of-sample semantic evaluation: `Precision = 1.000`, `Recall = 0.750`, `F1 = 0.857`, `AUROC = 0.972`, `Brier = 0.0901`, `ECE = 0.1455`.

## 7. Trade-Off Analysis & Scalability Limits

- **GIL vs. Shards:** 4 threads inside one Python process (`--workers 4`) yielded `2,711 calls/s` but inflated `p99` from `234.7 µs` to `11.88 ms` due to GIL and ledger-lock contention.
- **10× Scale (1M+ calls/day):** Bottlenecks at 10× are CPython's GIL and central `_ledger_lock`. Remediation: shard Kafka/gRPC streams by `call_id` across independent single-threaded worker processes (one GIL per core) with per-partition ledger segments merged asynchronously.

## 8. AI Assistance Audit Log

- **Tools Used:** Antigravity (Gemini 4 Hydrogen).
- **Bugs Caught & Fixed:** Unit tests exposed two defects in generated `normalizer.py`: (1) `_PERCENT_NUM_RE` used `%\b`, failing on `"35% "` because `%` is `\W` before whitespace; (2) `expand_spoken_digits()` flushed converted digits (`"2"`, `"1"`) instead of raw tokens for runs `< 4`, turning `"two options"` into `"2 options"`. Fixed via `(?:%|(?:percent|...)\b)` and a parallel `raw_buf`. Additionally, naive calibration flagged `"without any guaranteed returns"` (`0.720`); fixed via 5-fold out-of-fold Platt scaling and negation-prefix guards.
