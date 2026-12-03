# Drafts on Two Clocks: project context

## Goal
Hackathon: build an LLM inference engine for one Colab T4. Target model is Qwen2.5-1.5B in fp16, greedy decoding, output must be EXACTLY equal to the oracle.
Scoring: exact greedy 30, Burst p95 TTFT 20, Pressure worst inter-token gap 20, report 20, live check 10.
Latency score is 20 * min(1, B/(2T)). A trace scores zero if it is inexact or its makespan (and Pressure p95 TTFT) is over 125% of baseline.

Deliverables: public GitHub repo with README.md (one command reproduces results/practice.json), submission.py exporting make_engine(context, variant) with "optimized" and "ablation", requirements.txt, hand-typed 3-5 page report.pdf, results/practice.json (baseline/optimized/ablation x burst/pressure, 3 trials each, with environment gpu/torch/transformers/target_revision).

## Rules of the benchmark
- Oracle: each request alone, 128-token prefill chunks, greedy argmax, lowest token ID wins ties. EOS is an ordinary token, so the full output_tokens are always emitted.
- At most 8 active requests, at most 8 commits per request per step. The driver hides the `steady` label from the engine.
- TTFT = first commit minus scheduled release (includes queueing). Gap = time between consecutive commits. Makespan = last commit minus earliest scheduled arrival. p95 is nearest-rank (value at ceil(0.95n)).
- Exactness comes first. fp16 is not associative, so changing batch or chunk shapes can flip near-tied logits. Always verify against the oracle before measuring speed.

## The participant kit
The organizers' kit is in kit/ (not committed, listed in .gitignore). It is the source of truth for the submission contract: the make_engine(context, variant) interface, the exact results/practice.json schema, the driver and scoring rules, and the benchmark scripts. When our notes disagree with the kit, the kit wins. In Colab the kit is unzipped to /content/drafts-on-two-clocks.

## Pinned environment
transformers 5.15.1, model revision 8faed761d45a263340a0528343f099c05c9a4323, dtype float16. In Colab, do not import torch before benchmark/setup_t4.py has run.
Qwen2.5-1.5B: 28 layers, 2 KV heads, head_dim 128 (about 28 KiB of KV per token). DynamicCache layers have .keys/.values of shape [B, kv_heads, seq, head_dim]; DynamicCache(ddp_cache_data=[(K,V),...]) builds a cache from tensors, and update() concatenates the new token.

## Repo layout
- engine/common.py: pick, run_chunk(model, ids, cache), Req
- engine/baseline.py: BaselineEngine (one forward per decoder, then one 128-token prefill chunk for the oldest prefilling request)
- engine/batched.py: BatchedEngine (to be written by Pranav)
- harness/oracle.py: oracle(model, ...) and OracleCache
- harness/replay.py: our own timed driver, metrics (p95, replay, warmup, metrics)
- submission.py: make_engine(context, variant); still a placeholder returning the baseline
- notebooks/two_clocks_dev.ipynb: the Colab dev notebook, the source of the moved code
- research-log.md: entries are written by Pranav in his own words
- results/baseline_raw.json: 3 baseline trials per workload (temporary layout, not the final practice.json)

## Baseline numbers (Colab T4, median of 3 trials, all exact)
- Burst: p95 TTFT 9596 ms, makespan 13405 ms
- Pressure: p95 TTFT 14071 ms, makespan 15978 ms, p95 worst gap 433 ms
- Cost model: about 32 ms per forward up to ~128 tokens (launch bound), compute-bound from ~256 tokens. Batching decodes costs about 1.3x one decode.

## Current task
Implement BatchedEngine.decode_batch in engine/batched.py (padded batched decode):
1. Left-pad each request's per-layer K/V to L = max cache length with F.pad(k, (0, 0, L - l, 0)), then torch.cat on dim 0.
2. Build DynamicCache(ddp_cache_data=[(K_j, V_j), ...]).
3. input_ids [n,1]; position_ids [n,1] = true lengths (not L); attention_mask [n, L+1] with 0 on pads.
4. One forward, then pick_rows(out.logits[:, -1]) with lowest ID on ties.
5. Write back each request's cache with padding stripped: keys[i:i+1, :, L - l_i:, :].
Keep an ablation switch (batch_decode=False gives baseline behaviour). Prefill stays as in the baseline.
Test order: n=1 equals baseline, two equal-length requests, mixed lengths, then the full oracle comparison on both workloads.
Watch the per-step cost of rebuilding the padded cache (about 450 small ops with 8 decoders); a persistent batched cache is the later optimization. Measure before optimizing.

## Other open items
- Fake-engine canary test through replay.
- Confirm the practice.json schema from the kit.
- Write the research-log baseline interpretation (Pranav's own words).
- README, requirements.txt, report.pdf, make the repo public, rehearse the live code walkthrough.

## Workflow
No GPU on this machine. Code is written here; the T4 runs happen in Colab: push to GitHub, then `git pull` in Colab and rerun the tests (reload modules or restart the runtime after a pull). Do not edit repo files inside Colab.

## How to work with me
I am a student who wants to write the code himself. Explain in simple language, give step-by-step guidance, and review my code instead of writing everything. Write code only when I ask. Never give me conclusions for the research log; I write those myself.
