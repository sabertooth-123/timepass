# Engine versions and results

One entry per engine version. Every number is a median of 3 timed trials on a Colab Tesla T4
unless marked otherwise. Times in seconds (s) or milliseconds (ms).
"Score /70" = 30 exactness + 20 Burst latency + 20 Pressure latency, computed against the
baseline **of the same session** (baselines vary 9–12 s between sessions, so only compare
numbers from the same session).

Full-points targets: Burst p95 TTFT ≤ half the fresh baseline; Pressure p95 worst gap ≤ half
the fresh baseline (and < 236 ms). A trace earns latency points only if every request is exact.

## Summary

| Ver | Name | Code | Exact? (60 seeded traces) | Burst p95 TTFT | Pressure worst gap | Best score /70 | Status |
|---|---|---|---|---|---|---|---|
| v0 | Baseline | `engine/baseline.py` | yes (reference) | 9.1–9.7 s | 425–474 ms | 50.0 | reference |
| v1 | Plain batched | `engine/batched.py` @ `0d6cb78` | **no**: 18/60 traces had a wrong token | 3.0–3.2 s | 145–154 ms | (70 on public only) | rejected: inexact |
| v1a | Ablation (batching off) | `BatchedEngine(batch_decode=False)` | yes | 8.97 s | 488 ms | — | report ablation |
| v2 | Exact batched | `engine/exact.py` @ `114908f` | 0/30 failed (seeds 106–120), but has a bug | 7.71 s | 367 ms | — | superseded by v2.1 |
| v2.1 | Exact batched + KV-head fix ("patched") | v2 + `head_stride` fix | yes, 60/60 | 7.38–7.62 s | 337–347 ms | 54.57 | current `optimized` |
| v3 | Capped serial (decode_limit 2/3/4) | `scripts/pressure_scheduler_experiment.py` | yes (cap4 60/60) | 9.55–10.70 s | 182–315 ms | 58.52 (cap2) | explored |
| v4 | Hybrid | same file, `AdaptiveExactEngine(2, oldest_first, hybrid)` | yes, 60/60 (812 req, 18,803 tokens) | 10.66 s | 140 ms | **58.56** | best measured |
| v5 | Slot-release + prefix reuse | `engine/slot_release.py` | CPU test only | *pending* (model ≈ 4.45 s) | *pending* (model ≈ 125 ms) | *pending* | candidate |

## v0 — Baseline
- **Design:** FIFO admit up to 8. Each step: one forward per decoding request, then one 128-token prefill chunk for the oldest request in prefill. One request per forward.
- **Results:**
  - 2026-12-04: Burst TTFT 8.98 s, makespan 13.10 s; Pressure TTFT 13.65 s, makespan 15.43 s, gap 448 ms.
  - 2026-12-10 practice run: Burst TTFT 9.67 s, makespan 13.31 s; Pressure TTFT 13.65 s, makespan 15.30 s, gap 443 ms.
  - Scheduler session (hybrid run): Burst TTFT 9.12 s, makespan 12.72 s; Pressure TTFT 13.34 s, makespan 14.86 s, gap 425 ms.
  - KV-fix session: Burst TTFT 12.07 s (noisy trials 8.5–16.1 s), makespan 15.67 s; Pressure gap 471 ms.

## v1 — Plain batched decode (not exact)
- **Design:** all decoding requests in one forward; KV caches left-padded to the same length, attention mask + position IDs, padding stripped on write-back.
- **Results:** 2026-12-08: Burst TTFT 3.20 s, makespan 4.55 s; Pressure TTFT 4.51 s, makespan 5.72 s, gap 154 ms. KV-fix session: Burst 3.05 s, makespan 4.66 s; Pressure gap 145 ms.
- **Problem:** batched fp16 logits differ by 1–2 fp16 steps; tokens flip at near-ties. 18 of 60 seeded traces (18 of 812 requests) had a wrong token. Public traces happened to stay exact.

## v1a — Ablation (batching off)
- **Design:** same engine, `batch_decode=False`.
- **Results:** 2026-12-10: Burst TTFT 8.97 s, makespan 12.88 s; Pressure TTFT 13.71 s, makespan 15.23 s, gap 488 ms.

## v2 — Exact batched decode
- **Design:** linear layers, RMSNorm and attention run row by row inside the batched decode forward (`exact_ops`), in the single-request shapes.
- **Results:** 2026-12-10 practice run: Burst TTFT 7.71 s, makespan 11.47 s; Pressure TTFT 11.32 s, makespan 13.08 s, gap 367 ms. Exact batched forward at 8 rows ≈ 214 ms (vs ≈ 50 ms plain).
- **Bug found later:** with equal-length rows (no padding) transformers keeps the native 2 KV heads, but the code skipped every 6th head anyway → wrong tokens (regression `[129, 129]`).

## v2.1 — Exact batched + KV-head fix ("patched")
- **Change:** `head_stride = n_rep if k.shape[1] == q.shape[1] else 1`.
- **Results:**
  - KV-fix session: Burst TTFT 7.38 s, makespan 10.84 s; Pressure TTFT 11.02 s, makespan 12.65 s, gap 347 ms. 60/60 seeded traces exact.
  - Scheduler session: Burst TTFT 7.62 s, makespan 10.73 s; Pressure TTFT 10.86 s, makespan 12.55 s, gap 337 ms. Score 54.57/70.

## v3 — Capped serial decode
- **Design:** decode one request per forward (single-request path), and only let a request finish prefill (emit its first token) while fewer than `decode_limit` requests are decoding.
- **Results (scheduler session):** cap4: Burst 9.55 s, Pressure gap 315 ms, 53.05/70. cap2: Burst 10.70 s, Pressure gap 182.5 ms, 58.52/70. cap3 (screen, 1 run): gap 232 ms.
- **Earlier pressure session:** cap5-batched gap 306 ms, Burst 8.91 s; cap4-serial gap 261 ms.

## v4 — Hybrid (best measured)
- `make_engine(context, "optimized")` now selects v4. Seeded validation combined traces 1–36 from the timing session with traces 37–60 from a second T4 session. The public timing medians below come from the first session.
- **Design:** v3 with decode_limit 2, oldest-waiting stream decoded first, and switches to exact batched decode when nobody is queued and at most one prefill is pending.
- **Results (scheduler session):** Burst TTFT 10.66 s, makespan 12.84 s; Pressure TTFT 13.21 s, makespan 14.80 s, gap 140.4 ms. Score 58.56/70 (Burst 8.56, Pressure 20). Seeded: 60/60 traces, 812/812 requests, 18,803/18,803 tokens exact.
- **Weakness:** Burst. Requests are blocked from emitting their first token while 2 others decode (≈ 5.5 s of the worst TTFT).

## v5 — Slot-release + exact prefix reuse (candidate)
- **Design:** only 1–2 requests decode at a time, so slots free up early for queued requests; everyone else gets its first token as soon as its prefill finishes, then waits (parked). Requests that arrive in an idle engine (steady streams) are never parked. Whole 128-token prefill chunks already computed in the same replay are reused (bit-identical).
- **Verified (CPU, tiny random model):** 184/184 requests exact vs oracle, reused caches bit-identical to fresh prefill, no running stream ever paused, full runner incl. 60 seeded traces OK.
- **Model prediction (not measured):** Burst ≈ 4.45 s, Pressure gap ≈ 125 ms.
- **T4 results:** *pending* — run `scripts/burst_candidate_benchmark.py` (Colab cell `colab_burst_candidate_cell.py`).
