# AGENTS.md

Instructions for coding agents (Codex etc.) working in this repo. Read `context.md` first for the full project state and results.

## Project in one line
LLM inference engine for the "Drafts on Two Clocks" hackathon: Qwen2.5-1.5B fp16 on one Colab T4, output must be bit-identical to a single-request greedy oracle, scored on latency.

## Hard rules (do not break)
1. **Exactness first.** Every emitted token must equal the oracle: each request run alone, prefill in 128-token chunks, then one token per forward, greedy argmax, lowest token ID wins exact ties. One wrong token in a trace forfeits all its latency points. Never trade exactness for speed.
2. **Do not change numerics silently.** Any change to the decode forward, prefill, KV cache handling or argmax must be verified bit-exact (module outputs, K/V cache and logits all diff == 0.0 vs the single-request path) and on random traces before it is kept.
3. **Judge interface is fixed.** `submission.py` exports `make_engine(context, variant)` for `"optimized"` and `"ablation"`. `context` has `target` (model), `device` ("cuda"), `eos_id`, `max_active` (8). Return a fresh engine with `step(arrivals, emit) -> None`. Emit Python ints, synchronously, as soon as ready. At most 8 active requests, at most 8 commits per request per step, exactly `output_tokens` tokens per request (EOS is ordinary).
4. **Fresh state per factory call.** No queue, KV or prefix cache may survive between `make_engine` calls. Prefix reuse is only allowed within one replay.
5. **No buffering output to game timing, no reading future arrivals, no identifying workloads by request ID.**
6. **Pinned versions:** transformers==5.15.1, model revision `8faed761d45a263340a0528343f099c05c9a4323`. Do not upgrade.
7. **Keep required paths:** `README.md`, `submission.py`, `requirements.txt`, `report.pdf`, `results/practice.json`.
8. **Do not write `report.pdf` or reword `research-log.md` as the author.** The report must be hand-typed by the team. You may append clearly factual measurement entries to `research-log.md` if asked.

## Where things are
- `submission.py`: judge entry point.
- `engine/common.py`: `pick` (tie-safe argmax), `run_chunk` (one forward), `Req` (per-request state).
- `engine/baseline.py`: reference baseline engine (FIFO, one request per forward).
- `engine/batched.py`: optimized engine. `BatchedEngine(model, batch_decode=True, exact_decode=True)`. `batch_decode=False` is the ablation. Has `stats` counters (batch sizes, chunk sizes, step ms).
- `engine/exact.py`: `exact_ops(n_rep, keeps)` context manager that runs Linear, Qwen2RMSNorm and SDPA row by row in oracle shapes. This is what makes batching bit-exact.
- `harness/oracle.py`: `oracle`, `OracleCache` (exactness checks).
- `harness/replay.py`: timed replay driver (`replay`, `warmup`, `metrics`, `run_untimed`).
- `scripts/run_practice.py`: produces `results/practice.json` and `results/summary.json` (baseline, optimized, ablation x burst, pressure x 3 trials).
- `scripts/profile_t4.py`: CUDA-event forward timing (decode b=1, prefill 128, batched b=2/4/8).
- `data/`: public workloads + kit's `prepare_inputs.py` (reused kit code).
- `kit/`: participant kit (gitignored, read-only reference: problem-statement.md, evaluation.md).
- `research-log.md`: measurements and decisions (team's voice).
- `notebooks/`: Colab dev notebook.

## Workflow
- Code is edited locally and pushed to GitHub; **all GPU runs happen in Colab on a T4** (no local CUDA assumed). Colab clones the repo to `/content/repo`.
- Locally you can only check syntax: `python -m py_compile engine/*.py scripts/*.py submission.py`.
- Reproduce results (Colab T4, repo root): `pip install -r requirements.txt && python scripts/run_practice.py`.
- When proposing a change, also give the Colab cell(s) to verify it: (a) bit-exactness vs single-request path, (b) robustness on random traces (seeded Burst/Pressure generators, compare every request with `OracleCache`), (c) timing via `run_practice.py` or `profile_t4.py`.
- Keep the ablation meaningful: it must disable the main mechanism, not something trivial.

## Style
- Small, readable Python. The team must explain every line in a live walkthrough, so prefer clarity over cleverness and add short comments for non-obvious numerics.
- Don't add dependencies unless necessary; if added, pin them in `requirements.txt`.
- The owner (Pranav) prefers to type code himself: when asked, give code with a short explanation and say whether it goes in VS Code (repo file) or Colab (cell).

## Engine versions
Every new engine version and every measured result goes into `ENGINES.md` (one entry per version, same-session numbers only). Update it after each T4 run.
