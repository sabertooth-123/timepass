# Drafts on Two Clocks

A small LLM inference engine for Qwen2.5-1.5B (fp16) on one Colab T4.
The optimized variant uses the v4 hybrid scheduler. It matched the greedy oracle on
60 seeded traces across two T4 sessions (812 requests, 18,803 tokens). See
[the engine log](ENGINES.md) for the separate public timing trials.

## Reproduce the results

On a Colab T4, from the repo root:

    pip install -r requirements.txt
    python scripts/run_practice.py

This runs baseline, optimized and ablation on the two public workloads (burst, pressure),
3 trials each, and writes:

- `results/practice.json` : raw output (token IDs, arrival times, commit times, peak memory)
- `results/summary.json`  : exact fraction, makespan, p95 TTFT, p95 worst gap per trial

The Qwen model and tokenizer are pinned to revision `8faed761d45a263340a0528343f099c05c9a4323`.
The validated T4 environment used PyTorch 2.12.0+cu126 and Transformers 5.15.1.
The checked-in practice files predate this switch to v4. Running the command above
regenerates them for the current factory.

## What is where

- `submission.py` : judge entry point, `make_engine(context, variant)` for "optimized" and "ablation"
- `engine/baseline.py` : baseline engine (one forward per request, FIFO, 128-token prefill chunks)
- `engine/batched.py` : exact batched decode and the serial ablation
- `scripts/pressure_scheduler_experiment.py` implements the hybrid scheduler used by the judge entry point
- `engine/common.py` : tie-safe argmax, one forward chunk, per-request state
- `harness/` : timed replay driver, metrics, and the exact-output oracle
- `scripts/run_practice.py` : produces `results/practice.json`
- `scripts/profile_t4.py` : forward-time profile (1-token decode, 128-token prefill, batched decode)
- `data/` : public workloads and the kit's input converter (`prepare_inputs.py`)
- `research-log.md` : measurements, decisions, and what did not work

## Design in short

Under contention, the scheduler decodes streams in order of their last emission,
oldest first. It defers the final prefill chunk of a multi-token request while
two streams are already decoding. Other prefill chunks can still advance.
When the queue is empty and at most one prefill remains, it switches to exact
batched decode and allows up to the active request limit.

Batched decode runs linear layers, RMSNorm and attention in single-request
shapes. Attention keeps native KV heads when the rows have equal cache lengths.
The ablation uses the original serial FIFO policy without adaptive scheduling.
