# context.md: project state (as of 2026-12-11)

## The task
"Drafts on Two Clocks" (IICPC winter AI hackathon). Build an inference engine for Qwen2.5-1.5B fp16 on one Colab T4. Deadline ~2026-12-28.

Scoring (100): exact greedy output 30, Burst p95 time-to-first-token (TTFT) 20, Pressure p95 worst inter-token gap 20, reproducible experiment + report 20, live code walkthrough 10.
Latency points per family ≈ 20 × min(1, baseline / (2 × ours)) (our reading; check `kit/.../evaluation.md`). A trace is latency-eligible only if every request is exact in all 3 optimized runs and median makespan ≤ 125% of baseline. Private judging uses 8 unseen traces (4 Burst, 4 Pressure).

Workloads:
- **Burst:** 12 requests arriving close together (public prompts 128–512 tokens). Metric: p95 TTFT.
- **Pressure:** 4 steady streams (128-token prompts, 48 outputs) at t=0; when the first commits its 4th token, eight 768-token prompts arrive in pairs at +0/+40/+100/+160 ms. Metric: p95 of each steady stream's worst gap between consecutive tokens.

Reference baseline: FIFO admit ≤ 8; each step = one forward per decoding request, then one 128-token prefill chunk for the oldest prefilling request.

## Design history
1. **Baseline** implemented, exact.
2. **Plain batched decode** (Orca-style selective batching): all decoding requests in one forward per step; per-request KV caches left-padded to the longest, attention mask + explicit position_ids, padding stripped on write-back. ~3x faster than baseline. Bug fixed early: argmax with `nonzero()` misaligned rows on fp16 ties; now `torch.where(logits==max, idx, V).min()` per row.
3. **Exactness problem:** batched fp16 logits differ from single-request by 0.016–0.047 → token flips at near-ties. 18 of 60 random traces had one wrong request (18/812 requests). Public traces stayed exact by luck.
4. **Root cause** (module-by-module comparison): three batch-dependent ops:
   - `nn.Linear`: 1-row vs n-row input picks different kernels.
   - Attention: single-request path has no mask → SDPA with unexpanded K/V and `enable_gqa=True`; batched path has a mask → repeat_kv to 12 heads + masked SDPA.
   - `Qwen2RMSNorm`: float32 mean over 1536 values depends on row count.
   Rejected alternatives: re-running low-margin rows alone (cache already drifted), replay-on-flag (stalls Pressure).
5. **Exact batched decode** (`engine/exact.py`, current optimized variant): those three ops run row by row in oracle shapes during the batched decode forward; attention per row slices `K/V[i, ::n_rep, -keep:, :]`, no mask, `enable_gqa=True`; row lengths passed from Python (no GPU syncs). Verified: all 368 module outputs and K/V cache diff 0.0, logits diff 0.0 over 12 steps, 0/30 random traces wrong (same seeds had 9 failing before).

## Measurements (Colab T4)
- Weights 2.88 GiB (~10 ms to read once).
- 1-token decode ~40 ms, 128-token prefill chunk ~45 ms (context 512) → forward cost is dominated by fixed per-forward overhead (kernel launches / Python), not bandwidth.
- Plain batched decode at 2/4/8 rows: ~52/51/39 ms forward + 4/5/11 ms pad+concat.
- Exact batched decode at 2/4/8 rows: ~74 / ~152 / ~214 ms (vs ~320 ms for 8 separate forwards). ~25–36 ms per extra row.
- Counters (plain batched): Burst 59 decode steps (mean ~4.7 rows) + 30 prefill chunks; Pressure 66 decode steps + 52 chunks. Forwards vs baseline: Burst 306 → 89, Pressure 360 → 118.
- Public prefix sharing: Burst b8–b11 share 128/256/512/128 tokens with b0–b3 (8/30 chunks reusable); Pressure p2–p5 share 128 with s0–s3 (4/52).

## Practice run (`results/practice.json`, committed 1bef090). Medians of 3, all 18 runs exact = 1.0
| Metric (s) | Baseline | Optimized (exact batched) | Ablation (batching off) |
|---|---|---|---|
| Burst p95 TTFT | 9.67 | 7.71 | 8.97 |
| Burst makespan | 13.31 | 11.47 | 12.88 |
| Pressure p95 TTFT | 13.65 | 11.32 | 13.71 |
| Pressure makespan | 15.30 | 13.08 | 15.23 |
| Pressure p95 worst gap | 0.443 | 0.367 | 0.488 |
Peak memory ~3.07 GB baseline, ~3.34–3.46 GB optimized.
Non-exact plain batched (earlier session, for comparison): Burst TTFT 3.2 s, makespan 4.55 s, Pressure gap 0.154 s.
Estimated latency score now ≈ 12.5 + 12 of 40. Full points need Burst p95 TTFT ≲ 4.8 s and Pressure worst gap ≲ 0.22 s.

## Current goal: make the EXACT path faster without breaking bit-exactness
Candidate ideas, in priority order:
1. **CUDA graphs** for the fixed-shape per-row work (linears, norms, MLP); attention varies with cache length, may stay eager. First test: does a captured graph replay give bit-identical outputs to eager? (Colab test cell exists: capture layer-0 MLP for one row, compare 20 random inputs with `torch.equal`, time eager vs graph.)
2. Batch-friendly formulations that hit the same 1-row kernel (e.g. bmm of 1-row matrices): check `torch.equal` against per-row `F.linear`.
3. Cheaper RMSNorm: only the reduction row by row.
4. Scheduling (numerics unchanged): prefill/decode interleaving and admission order, guided by cost model step ≈ T_decode(rows) + 45 ms if a chunk runs.
5. Prefix reuse of whole 128-token chunks within a replay (small gain, ~8/30 Burst chunks).

## Remaining deliverables
- `report.pdf` (3–5 pages, hand-typed by the team: hypothesis, design, measurements, analysis, contributions incl. AI assistance and reused kit code).
- Update README design bullet (now bit-exact) and research-log entries (team's voice).
- Rename GitHub repo `timepass` → `Drafts-on-Two-Clocks`, make public, submit URL + commit SHA.
- Remove `scratch_*.py` before the judged commit.
- Rehearse live walkthrough (`_step`, `decode_batch`, `pad_and_cat`, `write_back`, `exact_ops`).
