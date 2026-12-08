# Drafts on Two Clocks

A small LLM inference engine for Qwen2.5-1.5B (fp16) on one Colab T4.
It decodes several requests in one batched forward pass, and its output is
meant to match the reference exactly (each request alone, greedy, lowest token ID wins ties).

## Reproduce the results

On a Colab T4, from the repo root:

    pip install -r requirements.txt
    python scripts/run_practice.py

This runs baseline, optimized and ablation on the two public workloads (burst, pressure),
3 trials each, and writes:

- `results/practice.json` : raw output (token IDs, arrival times, commit times, peak memory)
- `results/summary.json`  : exact fraction, makespan, p95 TTFT, p95 worst gap per trial

The Qwen model and tokenizer are pinned to revision `8faed761d45a263340a0528343f099c05c9a4323`.
The torch version is the one that comes with the Colab T4 setup.

## What is where

- `submission.py` : judge entry point, `make_engine(context, variant)` for "optimized" and "ablation"
- `engine/baseline.py` : baseline engine (one forward per request, FIFO, 128-token prefill chunks)
- `engine/batched.py` : optimized engine (batched decode); `batch_decode=False` is the ablation
- `engine/common.py` : tie-safe argmax, one forward chunk, per-request state
- `harness/` : timed replay driver, metrics, and the exact-output oracle
- `scripts/run_practice.py` : produces `results/practice.json`
- `scripts/profile_t4.py` : forward-time profile (1-token decode, 128-token prefill, batched decode)
- `data/` : public workloads and the kit's input converter (`prepare_inputs.py`)
- `research-log.md` : measurements, decisions, and what did not work

## Design in short

- Each step: decode one token for every decoding request in one batched forward,
  then run one 128-token prefill chunk for the oldest request still in prefill.
- Requests' KV caches are padded on the left to the same length, run with an attention mask
  and explicit position IDs, then the padding is stripped when writing back.
- Batching changes the fp16 matrix-multiply kernel shape, so logits can differ from the
  single-request path by about one or two fp16 steps. A flip only happens at a near-tie.
  This is a known limit; see `research-log.md`.
