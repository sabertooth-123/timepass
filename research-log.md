# Research log

Each entry: source / measurement -> claim -> how it changed the design.

## 2026-12-04: baseline floor on the T4

**Source / measurement (Colab T4, fp16, 3 timed trials per workload, every request exact = 1.0)**

| Workload | Metric | Trials | Median |
|---|---|---|---|
| Burst | p95 TTFT | 9263, 8939, 8983 ms | 8983 ms |
| Burst | makespan | 13505, 13098, 13019 ms | 13098 ms |
| Pressure | p95 TTFT | 13578, 13772, 13646 ms | 13646 ms |
| Pressure | makespan | 15469, 15434, 15128 ms | 15434 ms |
| Pressure | p95 worst gap | 428, 448, 463 ms | 448 ms |

An earlier session gave similar medians (Burst 9596 ms TTFT, Pressure gap 433 ms). Peak allocated memory was about 3071 MiB (Burst) and 3084 MiB (Pressure), with peak stats reset after warmup. Raw data is saved on Drive (`baseline_raw.json`, `raw_all_variants.json`). Separately measured forward times: one decode token about 31 ms, flat up to roughly 128 tokens.

**Claim**
The baseline's numerical floor is a Burst p95 TTFT of about 9 s and a Pressure worst gap of about 450 ms, with trial-to-trial spread of a few percent (the gap spreads more, about 8%). The gap is consistent with the step structure: each step runs one forward per decoding request, at about 31 ms each, plus one 128-token prefill chunk, so a step with many decoders takes several hundred milliseconds.

**Design effect**
These medians are the numbers any scheduling change has to beat, and the 2x targets follow from them: Burst p95 TTFT of at most about 4.5 s and a Pressure worst gap of at most about 225 ms. The cost structure (forward cost roughly flat per call, one call per decoder) is what pointed to batching the decode forwards first.

## 2026-12-04: batched decode, a wrong-token bug and its fix

**Source / measurement (Colab T4, fp16, transformers 5.15.1)**
- Batched decode vs one-request-at-a-time logits on identical history: max |difference| is exactly 0.0 for n=1 and 0.016 to 0.047 for n=2..8, with no growth over 12 steps. So the padded batch, the mask, the position ids and the cache write-back are correct, and n>=2 is not bit-identical (rounding noise only).
- Engine vs oracle on the first k Burst requests: k<=5 exact; k=6 fails (b5, first wrong token at index 5); k=7 and 8 also fail (b6 at index 3). The oracle's top-2 logit gap at those steps was 7.75 and 9.33, far larger than the 0.05 rounding noise, so these were not near-tie flips.
- Shadow check inside the engine: logits matched an independent single-request run at all 38 steps, every prefill cache equalled a fresh prefill (difference 0.0), yet one emitted token disagreed (step 19, b5: engine 279, shadow 16555). The token did not match the logits it came from.

**Claim**
`pick_rows` used `(logits == max).nonzero()[:, 1]`, which returns one entry per tied position, not one per row. fp16 logits do have exact ties at the maximum. When one row tied, the token list became longer than the batch and every later row received a neighbouring row's token. `zip` hid the length mismatch.

**Design effect**
`pick_rows` now builds the lowest tied index per row with `torch.where(logits == max, index, vocab).min(dim=-1)` and returns exactly n ints; `decode_batch` asserts `len(toks) == len(decoders)`. After the fix the first 8 Burst requests are exact and both public traces give exact = 1.0.

**Result (single trial, not yet the final 3-trial numbers)**

| Workload | Metric | Baseline (median of 3) | Batched |
|---|---|---|---|
| Burst | p95 TTFT | 9596 ms | 3340 ms |
| Burst | makespan | 13405 ms | 4625 ms |
| Pressure | p95 TTFT | 14071 ms | 4694 ms |
| Pressure | makespan | 15978 ms | 6008 ms |
| Pressure | p95 worst gap | 433 ms | 134 ms |

Open risk: because n>=2 batched logits differ from the oracle's by up to about 0.05, a top-2 gap below that on some other trace could still flip a token.

## 2026-12-04: reading notes, five techniques against our setting

Setting for "applicability": one T4, Qwen2.5-1.5B fp16, at most 8 active requests, output must equal the oracle exactly (oracle prefills in 128-token chunks, one request alone, decodes one token per forward). Paper speedups were not reproduced: they were measured on other models and GPUs. What was checked here is whether each paper's mechanism assumptions hold on our hardware and trace, using our own measurements and the public workload file.

**1. Orca (OSDI 2022): iteration-level scheduling and selective batching**
- Claim: schedule one model iteration at a time so a new request waits one iteration, not a whole batch; batch only the operations that can be batched (attention over different lengths is not).
- Applicability: our baseline engine is already iteration-level (admit and retire every step). The new part is selective batching: batching the decode forwards of all decoding requests. Measured here: one decode forward about 31 ms, a batch of 8 about 41 ms (1.3x cost for 8x the tokens). Orca avoids padding by running attention per request; we pad the caches instead, which wastes some attention work and costs a cache rebuild every step (not yet measured).
- Design effect: batched decode is the main mechanism of the optimized variant (2.9x to 4.2x on the public traces).

**2. Sarathi-Serve (OSDI 2024): chunked prefill and stall-free batching**
- Claim: split prefills into chunks and add them to decode batches so ongoing decodes are not paused; decodes are low-utilization and batch well, prefills saturate compute.
- Applicability: we already use 128-token chunks (the oracle requires them), and a step is decode forwards then one chunk. Our measurement agrees with the compute picture: about 32 ms flat up to 128 tokens, rising at 256 tokens or more. Stall-free fusion would put the decoders and the chunk in one forward, but a standard [batch, seq] forward cannot mix 1-token rows with a 128-token row without padding the decode rows to 128, which makes it compute-bound; it needs a flat, variable-length attention path. That is a large change and it alters the prefill chunk's numerics, which risks exactness.
- Design effect: not implemented. Remaining step cost is two forwards (decode batch plus chunk); fusion is the main untested lever for the worst gap.

**3. PagedAttention / vLLM (SOSP 2023): paged KV cache**
- Claim: fixed-size KV blocks remove fragmentation and allow sharing, so more requests fit and throughput rises.
- Applicability: our KV cache is about 28 KiB per token (28 layers x K and V x 2 KV heads x 128 x 2 bytes). For 8 requests of about 600 tokens that is roughly 130 MiB, against about 3.1 GB of weights and a measured peak of 3.3 to 3.4 GB on a 15 GB T4. Memory is not the limit and max_active is fixed at 8, so the benefit does not apply. It also needs a non-contiguous attention kernel.
- Design effect: skipped.

**4. Speculative decoding (Leviathan et al., ICML 2023) and EAGLE**
- Claim: draft several tokens cheaply and verify them in one target forward; greedy output is unchanged in exact arithmetic. EAGLE drafts at the feature level with a trained head.
- Applicability: three problems. (a) The verify forward has a different shape from the oracle's one-token forward, so it adds fp16 near-tie risk on top of the batching noise already measured (up to about 0.05 in logits). (b) The worst-gap metric is set by how long a step takes, and speculation does not shorten a step. (c) EAGLE needs a trained draft head for this target, which the kit does not provide; the optional Qwen2.5-0.5B draft has its own forward cost, which is not measured yet (hypothesis: in our launch-bound regime a draft forward is a large fraction of a target forward).
- Design effect: not pursued. Open check if time allows: time a 0.5B decode forward.

**5. Prefix caching / RadixAttention (SGLang, NeurIPS 2024)**
- Claim: keep KV for earlier prompts in a radix tree and reuse it when a new request shares a prefix.
- Applicability: the problem statement allows reuse of prefixes from inputs already seen in the current replay. In the public Burst trace, requests b8, b9, b10, b11 use topics 0, 1, 2, 3 again, and topics are built by the same start, wrap and truncate rule, so each should share its first 128, 256, 512 and 128 tokens with b0, b1, b2, b3 (to be confirmed on the tokenized inputs). That is 8 of the 30 prefill chunks (27%). In Pressure, p2 to p5 share their first 128 tokens with the steady prompts (4 of 52 chunks, 8%). Exactness: reusing whole 128-token chunks is bit-exact in principle, because the oracle computes those chunks with the same tokens, shape and preceding cache. A partial last chunk is not reusable for a longer prompt, because its shape differs from the oracle's chunk.
- Design effect: candidate next optimization. It must be limited to whole 128-token chunks that the source request computed as full chunks, and tested against the oracle with non-aligned shared lengths.

**Checklist from the reading (T4, 1.5B, 8 active, exact output)**
- [x] Batch the decode forwards (Orca-style); measured 1.3x cost for 8 decoders, 2.9x to 4.2x on the public traces.
- [x] Confirmed on the tokenized public inputs (2026-12-06): Burst b8, b9, b10, b11 share exactly 128, 256, 512, 128 tokens with b0, b1, b2, b3; Pressure p2 to p5 share exactly 128 tokens with s0 to s3. Every other pair shares only 16 to 17 tokens (a common instruction header), which is below one chunk and gives nothing to reuse. Reusable chunks: 8 of 30 in Burst, 4 of 52 in Pressure.
- [ ] Reuse whole 128-token chunks only, from a source request that computed them as full chunks; test with shared lengths that are not multiples of 128.
- [ ] Do not fuse decode and prefill into one forward (needs a variable-length attention path and changes the chunk's numerics).
- [ ] Skip PagedAttention (KV cache is about 130 MiB for 8 requests, memory is not the limit) and EAGLE (needs a trained draft head).
- [ ] Optional: time a Qwen2.5-0.5B decode forward before dropping speculative decoding for good.

**Operational pitfall**
A reused prefix chunk must have been computed with the same shape as the oracle's chunk. A request's partial last chunk (for example 72 tokens of a 200-token prompt) has a different shape from the 128-token chunk the oracle uses for a longer prompt with the same first tokens, so reusing it can flip a near-tied token and an inexact request voids the trace's latency points.



## 2026-12-06: rare token flips in batched decode (near-ties)

**Source / measurement (Colab T4, fp16, transformers 5.15.1)**
- Robustness run: 12 random traces (seeds 100 to 105, one Burst-style and one Pressure-style per seed, 3828 tokens in total, short and long prompts, mixed output lengths). 10 traces exact, 2 traces had one wrong request each: `y101_p15` (prompt 2 tokens, first wrong token at index 3, oracle top-2 gap 0.0) and `x103_4` (prompt 7 tokens, first wrong token at index 3, gap 0.016).
- A 768-token request batched with each of those two short requests showed logit differences of 0.016 to 0.028 only, so heavy padding is not the cause.
- Same request copied 1, 2, 4, 8 times in one batch, compared with the single-request path: n=1 gives exactly 0.0 (so the mask and position path is exact), n=2, 4, 8 give 0.016 to 0.031, and every copy in a batch gets the same difference.
- Drift check: on an exact cache a single-row recompute matches the oracle exactly (0.0 at step 0). After a few batched steps the stored K/V values are slightly different, and a single-row recompute on that cache is off by 0.016 to 0.047, the same size as the batched logits (worst case 0.047 for both).
- Top-2 gap distribution of the oracle's tokens (gap <= 0.0 / 0.02 / 0.05): public Burst 1 / 1 / 6 of 288 tokens, public Pressure 3 / 4 / 10 of 320, random traces 9 / 23 / 38 of 3828.

**Claim**
Running 2 or more rows in one forward changes the matrix-multiply kernel shape, which changes the last bits of the fp16 result. The error is small (one or two fp16 steps of the logits, if the top logits are in the 16 to 32 range that step is about 0.0156) and does not depend on padding. It only changes the chosen token when the top two logits are within about 0.03 of each other, which is roughly 1% of tokens. We saw 2 flips in 3828 tokens (about 0.05% per token), so about 1 random trace in 7 had a flip. All public runs so far were exact. The error cannot be removed by re-running a flagged row alone, because the cache built by earlier batched steps already carries the drift.

**Design effect**
Accept the risk for now. Rejected options: per-row linear layers (exact, but reads the weights once per row again and loses the batching gain), and replaying a flagged row's generated tokens one by one from the exact prompt cache (exact, but stalls that row for many steps and would ruin the Pressure worst gap). Next: measure the failure rate on more random traces (seeds 106 to 135).

## 2026-12-08: three-variant results on the public traces and what they imply

**Source / measurement (Colab T4, 3 timed trials each, every request exact = 1.0 in all 18 runs)**

| Workload | Metric | Baseline | Optimized (batched) | Ablation (batching off) |
|---|---|---|---|---|
| Burst | p95 TTFT | 10136 ms | 3195 ms | 9761 ms |
| Burst | makespan | 14000 ms | 4550 ms | 13899 ms |
| Pressure | p95 TTFT | 14534 ms | 4505 ms | 14394 ms |
| Pressure | makespan | 16145 ms | 5721 ms | 15973 ms |
| Pressure | p95 worst gap | 474 ms | 154 ms | 476 ms |

Medians of 3. Optimized trials ranged 2898 to 3218 ms (Burst p95 TTFT) and 117 to 159 ms (Pressure worst gap). Peak allocated memory about 3331 MiB (Burst) and 3448 MiB (Pressure) for the optimized engine.

**Claim**
Batching the decode forwards is the whole gain: the ablation (same engine code with batching switched off) is within a few percent of the baseline on every metric, while the optimized variant is about 2.8x to 3.2x faster. The baseline itself varies from session to session on the same T4 (Burst p95 TTFT was 8983 ms on 12-04 and 10136 ms now), so comparisons must be made inside one session.

**Design effect**
With a score formula of the form min(1, baseline / (2 x ours)), the optimized numbers are already about 1.5x past the full-score point for both Burst p95 TTFT and the Pressure worst gap, and far inside the makespan and Pressure TTFT limits (125% of baseline). More speed gives nothing on the public traces, so the remaining risk is exactness on other traces. Prefix caching therefore moves down the list: it saves 8 of 30 prefill chunks in Burst and 4 of 52 in Pressure, but adds new exactness risk. Priorities are now the failure-rate measurement, the practice run, and the deliverables.

## 2026-12-08: T4 profile of decode, prefill and batched decode (to fill in after the GPU run)

**Source / measurement**
Command: `from scripts.profile_t4 import profile; profile(model, ids, ctx=256)` and `ctx=512`, in a Colab T4 session. Timing uses CUDA events with one synchronize per loop, so host-device syncs do not distort it. Tensor shapes: decode input [1, 1] and [n, 1] with a KV cache of length ctx, prefill input [1, 128] with an empty cache. Engine counters (batch size, chunk size, step time) come from `BatchedEngine.stats` after a replay.
Results: _(paste the printed lines here: decode b=1, prefill 128, decode b=2/4/8 with and without padding cost, weights in GiB, batch-size and chunk-size counts, median and p95 step time)_

**Claim**
_(Expected, to be checked against the numbers: a decode step is close to the cost of reading 3.1 GiB of weights from memory (about 10 ms at 320 GB/s) plus launch overhead, batched decode stays nearly flat from 1 to 8 rows, and a 128-token prefill chunk costs several times a decode step.)_

**Design effect**
_(Fill in: for example the step-time budget that decides how large a prefill chunk can be, or whether padding and cache rebuilding is a big enough share of the batched step to optimize.)_
