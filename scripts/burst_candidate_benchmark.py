"""Burst TTFT candidate benchmark on one Colab T4, all variants in the same session.

Run from the repo root (with the exact-KV-head fix in engine/exact.py):
    python -u scripts/burst_candidate_benchmark.py --output /content/burst_candidate_results.json

Sections (each saved to --output as soon as it finishes; --resume skips finished ones):
  1. preflight  : candidate vs oracle on both public traces (untimed) and prefix-reuse
                  snapshots vs fresh prefill, bit for bit.
  2. profile    : one instrumented replay per variant. Every forward is timed with
                  torch.cuda.synchronize() on both sides (profiling only, never in timed
                  trials). Each request's TTFT is split into queue wait, own prefill,
                  other requests' prefill, decode forwards, and host/idle time.
  3. timed      : baseline, patched exact, hybrid and the candidate variants, 3 trials per
                  workload in rotated order, raw token/commit data, official-style scoring.
  4. seeded     : the 60 seeded traces (812 requests, 18,803 tokens) for the primary
                  candidate; every token is compared with the oracle.
  5. verdict    : pass/fail for the stated gates.
"""
import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "data")]

HYBRID_SHA = "bd7820d71eeaa01c59f5f86cd924a72e488effb4502c9a1a185384270cb6068b"
PRIMARY = "candidate"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hybrid", type=Path, default=ROOT / "scripts/pressure_scheduler_experiment.py")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="CPU smoke test with a tiny random model (no timing value)")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    dev = "cpu" if args.smoke else "cuda"
    if args.smoke:
        for fn in ("synchronize", "reset_peak_memory_stats"):
            setattr(torch.cuda, fn, lambda *a, **k: None)
        torch.cuda.max_memory_allocated = lambda *a, **k: 0
        torch.cuda.get_device_name = lambda *a, **k: "cpu-smoke"
    elif not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise SystemExit("BLOCKED: a Tesla T4 is required; timing results stay pending.")
    if transformers.__version__ != "5.15.1":
        raise SystemExit("Use the pinned transformers==5.15.1 environment.")
    exact_src = (ROOT / "engine/exact.py").read_text()
    if "head_stride = n_rep if k.shape[1] == q.shape[1] else 1" not in exact_src:
        raise SystemExit("engine/exact.py lacks the exact KV-head fix (head_stride).")
    if sha(args.hybrid) != HYBRID_SHA:
        raise SystemExit(f"Hybrid source {args.hybrid} differs from the scored version {HYBRID_SHA}.")

    from prepare_inputs import TARGET, TARGET_REVISION, prepare
    import engine.baseline as m_base
    import engine.batched as m_batched
    import engine.slot_release as m_slot
    from engine.baseline import BaselineEngine
    from engine.batched import BatchedEngine
    from engine.common import run_chunk
    from engine.slot_release import SlotReleaseEngine
    from harness.oracle import OracleCache
    from harness.replay import metrics, replay, run_untimed, warmup

    spec = importlib.util.spec_from_file_location("hybrid_experiment", args.hybrid)
    hyb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hyb)

    out = json.loads(args.output.read_text()) if args.resume and args.output.exists() else {}
    if out and not args.resume:
        raise SystemExit(f"{args.output} exists; pass --resume or choose another path.")
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
               transformers=transformers.__version__, target=TARGET, target_revision=TARGET_REVISION,
               exact_sha256=sha(ROOT / "engine/exact.py"), slot_release_sha256=sha(ROOT / "engine/slot_release.py"),
               hybrid_sha256=sha(args.hybrid), attention="sdpa")
    if out.get("environment") and out["environment"] != env:
        raise SystemExit(f"Resume environment differs: {out['environment']} vs {env}")
    out["environment"] = env

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(args.output)

    save()
    print("ENV", json.dumps(env), flush=True)
    if args.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        class _Tok:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) % 509 for c in text]
        tok = _Tok()
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
        cfg._attn_implementation = "sdpa"
        model = Qwen2ForCausalLM(cfg).eval()
    else:
        tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION,
                                                     dtype=torch.float16).to("cuda").eval()
    out["environment"]["attention"] = model.config._attn_implementation
    work = prepare(json.loads((ROOT / "data/public-workloads.json").read_text(encoding="utf-8")), tok)
    oracle = OracleCache(model, dev)

    factories = {
        "baseline": lambda: BaselineEngine(model, device=dev),
        "patched": lambda: BatchedEngine(model, device=dev),
        "hybrid": lambda: hyb.AdaptiveExactEngine(model, decode_limit=2, oldest_first=True, hybrid=True, device=dev),
        "candidate": lambda: SlotReleaseEngine(model, k_free=2, k_busy=1, device=dev),
        "candidate-kbusy2": lambda: SlotReleaseEngine(model, k_free=2, k_busy=2, device=dev),
        "candidate-noreuse": lambda: SlotReleaseEngine(model, k_free=2, k_busy=1, prefix_reuse=False, device=dev),
    }
    out["variants"] = {
        "baseline": "reference baseline (one request per forward)",
        "patched": "BatchedEngine, exact batched decode of every decoder each step",
        "hybrid": "AdaptiveExactEngine(decode_limit=2, oldest_first=True, hybrid=True), sha " + HYBRID_SHA[:12],
        "candidate": "SlotReleaseEngine(k_free=2, k_busy=1, prefix_reuse=True)  <- primary, chosen before timing",
        "candidate-kbusy2": "diagnostic: k_busy=2",
        "candidate-noreuse": "diagnostic: prefix reuse off (scheduling only)",
    }

    # 1. Preflight exactness ------------------------------------------------------------
    if not out.get("preflight", {}).get("done"):
        pre = {}
        for name in ("candidate", "candidate-noreuse"):
            for wl in ("burst", "pressure"):
                got = run_untimed(work[wl], factories[name]())
                bad = [r["request_id"] for r in work[wl] if got[r["request_id"]] != oracle.for_request(r)]
                pre[f"{name}/{wl}"] = bad
                print("PREFLIGHT", name, wl, "mismatches", bad, flush=True)
        eng = factories["candidate"]()
        run_untimed(work["burst"], eng)
        worst = 0.0
        for key, (kv, logits) in eng.snapshots.items():
            cache, p = DynamicCache(), list(key)
            for s in range(0, len(p), 128):
                lg = run_chunk(model, p[s:s + 128], cache, dev)
            worst = max([worst, (lg - logits).abs().max().item()]
                        + [(a.keys - k).abs().max().item() for a, (k, v) in zip(cache.layers, kv)]
                        + [(a.values - v).abs().max().item() for a, (k, v) in zip(cache.layers, kv)])
        pre["burst_reused_chunks"] = eng.stats["reused_chunks"]
        pre["snapshot_max_diff_vs_fresh_prefill"] = worst
        pre["done"] = all(not v for k, v in pre.items() if "/" in k) and worst == 0.0
        out["preflight"] = pre
        save()
        print("PREFLIGHT reused chunks", pre["burst_reused_chunks"], "snapshot max diff", worst, flush=True)
        if not pre["done"]:
            out["verdict"] = {"pass": False, "reason": "preflight exactness failed"}
            save()
            raise SystemExit("Preflight exactness failed; stopping before timing.")

    # 2. Instrumented profile -------------------------------------------------------------
    hooked = [m_base, m_batched, m_slot, hyb]

    def profiled_factory(name, log):
        def make():
            eng = factories[name]()
            perf = time.perf_counter

            def owner(cache):
                for r in list(eng.active):
                    if r.cache is cache:
                        return r
                return None

            def timed_run_chunk(model_, ids, cache, device="cuda"):
                r = owner(cache)
                phase = "prefill" if r is not None and r.pf < len(r.prompt) else "decode"
                torch.cuda.synchronize(); t0 = perf()
                logits = run_chunk(model_, ids, cache, device)
                torch.cuda.synchronize()
                log["events"].append((phase, [r.id if r else None], t0, perf()))
                return logits

            for mod in hooked:
                mod.run_chunk = timed_run_chunk
            if hasattr(eng, "decode_batch"):
                inner = eng.decode_batch

                def timed_decode(decoders):
                    torch.cuda.synchronize(); t0 = perf()
                    toks = inner(decoders)
                    torch.cuda.synchronize()
                    log["events"].append(("decode", [r.id for r in decoders], t0, perf()))
                    return toks
                eng.decode_batch = timed_decode
            step = eng.step

            def timed_step(arrivals, emit):
                t0 = perf()
                before = {r.id for r in eng.active}

                def em(rid, token):
                    log["commits"].setdefault(rid, []).append(perf())
                    emit(rid, token)
                step(arrivals, em)
                for r in eng.active:
                    log["admit"].setdefault(r.id, t0) if r.id not in before else None
                for rid in log["commits"]:
                    log["admit"].setdefault(rid, t0)
            eng.step = timed_step
            return eng
        return make

    def attribute(log, res):
        t0 = min(log["commits"][rid][0] - res[rid]["commit_ms"][0] / 1000 for rid in res)
        ms = lambda t: (t - t0) * 1000
        rows = {}
        for rid, v in res.items():
            sched, first = v["scheduled_arrival_ms"], v["commit_ms"][0]
            admit = max(sched, ms(log["admit"][rid]))
            parts = dict(queue_ms=admit - sched, own_prefill_ms=0.0, other_prefill_ms=0.0, decode_ms=0.0)
            for phase, owners, a, b in log["events"]:
                ov = min(first, ms(b)) - max(admit, ms(a))
                if ov <= 0:
                    continue
                key = "decode_ms" if phase == "decode" else ("own_prefill_ms" if rid in owners else "other_prefill_ms")
                parts[key] += ov
            parts["host_or_idle_ms"] = (first - sched) - sum(parts.values())
            rows[rid] = dict(ttft_ms=first - sched, **parts)
        return rows

    def gap_attribution(log, res, reqs):
        t0 = min(log["commits"][rid][0] - res[rid]["commit_ms"][0] / 1000 for rid in res)
        ms = lambda t: (t - t0) * 1000
        rows = {}
        for r in reqs:
            if not r.get("steady"):
                continue
            c = res[r["request_id"]]["commit_ms"]
            i = max(range(len(c) - 1), key=lambda j: c[j + 1] - c[j])
            parts = dict(prefill_ms=0.0, decode_ms=0.0)
            for phase, owners, a, b in log["events"]:
                ov = min(c[i + 1], ms(b)) - max(c[i], ms(a))
                if ov > 0:
                    parts[phase + "_ms"] += ov
            rows[r["request_id"]] = dict(gap_ms=c[i + 1] - c[i], after_token=i + 1,
                                         host_or_idle_ms=c[i + 1] - c[i] - sum(parts.values()), **parts)
        return rows

    prof = out.setdefault("profile", {})
    for name in factories:
        for wl in ("burst", "pressure"):
            key = f"{name}/{wl}"
            if key in prof:
                continue
            log = {"events": [], "commits": {}, "admit": {}}
            try:
                warmup(factories[name])
                res, _ = replay(work[wl], profiled_factory(name, log), pressure=wl == "pressure")
            finally:
                for mod in hooked:
                    mod.run_chunk = run_chunk
            rows = attribute(log, res)
            worst = max(rows, key=lambda k: rows[k]["ttft_ms"])
            entry = {"note": "instrumented replay (synchronized forwards); not a timed trial",
                     "metrics": metrics(res, work[wl], pressure=wl == "pressure"),
                     "worst_ttft_request": worst, "ttft_breakdown": rows}
            if wl == "pressure":
                entry["worst_gap_breakdown"] = gap_attribution(log, res, work[wl])
            prof[key] = entry
            save()
            w = rows[worst]
            print("PROFILE", key, "worst", worst, {k: round(v) for k, v in w.items()}, flush=True)

    # 3. Timed comparison -------------------------------------------------------------------
    timed = out.setdefault("timed", {"burst": {}, "pressure": {}})
    names = list(factories)
    for wl in ("pressure", "burst"):
        rows = timed[wl]
        for k in range(args.trials):
            for name in names[k % len(names):] + names[:k % len(names)]:
                runs = rows.setdefault(name, [])
                if len(runs) > k:
                    continue
                warmup(factories[name])
                raw, peak = replay(work[wl], factories[name], pressure=wl == "pressure")
                bad = [r["request_id"] for r in work[wl] if raw[r["request_id"]]["token_ids"] != oracle.for_request(r)]
                runs.append(dict(metrics=metrics(raw, work[wl], pressure=wl == "pressure"),
                                 exact_fraction=1 - len(bad) / len(work[wl]), mismatches=bad,
                                 peak_allocated_mib=peak, raw=raw))
                save()
                print("TRIAL", wl, k, name, {a: round(b, 1) for a, b in runs[-1]["metrics"].items()},
                      "mismatches", bad, flush=True)
    scores = {wl: {n: hyb.score(timed[wl][n], timed[wl]["baseline"], wl) for n in names} for wl in timed}
    out["scores"] = scores
    out["public_total_of_70"] = {n: sum(15 * scores[wl][n]["exact_fraction"] + scores[wl][n]["latency_points"]
                                        for wl in scores) for n in names}
    save()
    print("SCORES", json.dumps({n: {wl: {"median_ms": {k: round(v, 1) for k, v in scores[wl][n]["median_ms"].items()},
                                         "points": round(scores[wl][n]["latency_points"], 2)} for wl in scores}
                                for n in names}), flush=True)
    print("PUBLIC_TOTAL", {n: round(v, 2) for n, v in out["public_total_of_70"].items()}, flush=True)

    # 4. Seeded exactness for the primary candidate -----------------------------------------
    corpus = list(hyb.seeded_traces(work))
    assert len(corpus) == 60
    assert sum(len(reqs) for _, reqs in corpus) == 812
    assert sum(r["output_tokens"] for _, reqs in corpus for r in reqs) == 18803
    val = out.setdefault("seeded", dict(variant=PRIMARY, traces=0, exact_traces=0, requests=0, exact_requests=0,
                                        tokens=0, matching_tokens=0, mismatches=[]))
    if val["traces"] < 60:
        warmup(factories[PRIMARY])
    for index, (is_p, reqs) in enumerate(corpus, 1):
        if index <= val["traces"]:
            continue
        raw, _ = replay(reqs, factories[PRIMARY], pressure=is_p)
        exact = 0
        for r in reqs:
            want, got = oracle.for_request(r), raw[r["request_id"]]["token_ids"]
            if want == got:
                exact += 1
            else:
                first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                val["mismatches"].append(dict(trace=index, request=r["request_id"], first_mismatch_token=first))
            val["tokens"] += max(len(want), len(got))
            val["matching_tokens"] += sum(a == b for a, b in zip(got, want))
        val["traces"] = index
        val["requests"] += len(reqs)
        val["exact_requests"] += exact
        val["exact_traces"] += exact == len(reqs)
        save()
        if index % 5 == 0 or exact < len(reqs):
            print("SEEDED", {k: v for k, v in val.items() if k != "mismatches"}, flush=True)

    # 5. Verdict -----------------------------------------------------------------------------
    p, b = scores["pressure"][PRIMARY], scores["burst"][PRIMARY]
    base_gap = scores["pressure"]["baseline"]["median_ms"]["p95_worst_gap"]
    base_ttft = scores["burst"]["baseline"]["median_ms"]["p95_ttft"]
    gates = {
        "seeded_zero_mismatches": val["traces"] == 60 and not val["mismatches"] and val["matching_tokens"] == 18803,
        "public_exact_all_trials": p["exact_fraction"] == 1 and b["exact_fraction"] == 1,
        "pressure_gap_below_236ms": p["median_ms"]["p95_worst_gap"] < 236,
        "pressure_gap_below_half_fresh_baseline": p["median_ms"]["p95_worst_gap"] < base_gap / 2,
        "eligible_both_families": p["eligible"] and b["eligible"],
    }
    out["verdict"] = dict(required_gates=gates, required_pass=all(gates.values()),
                          burst_full_points_target_met=b["median_ms"]["p95_ttft"] <= base_ttft / 2,
                          beats_hybrid_total=out["public_total_of_70"][PRIMARY] > out["public_total_of_70"]["hybrid"],
                          burst_ttft_ms=b["median_ms"]["p95_ttft"], burst_target_ms=base_ttft / 2,
                          pressure_gap_ms=p["median_ms"]["p95_worst_gap"], pressure_target_ms=min(236, base_gap / 2),
                          public_total_of_70=out["public_total_of_70"][PRIMARY],
                          hybrid_total_of_70=out["public_total_of_70"]["hybrid"])
    out["complete"] = True
    save()
    print("VERDICT", json.dumps(out["verdict"]), flush=True)


if __name__ == "__main__":
    main()
