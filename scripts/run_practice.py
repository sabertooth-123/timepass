"""Reproduce results/practice.json: baseline/optimized/ablation x burst/pressure x 3 trials.
Run from the repo root on a Colab T4:  python scripts/run_practice.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from prepare_inputs import prepare, TARGET, TARGET_REVISION   # kit code, copied into data/
from engine.baseline import BaselineEngine
from harness.oracle import OracleCache
from harness.replay import metrics, replay, warmup
import submission

TRIALS = 3


def main():
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    manifest = json.loads((ROOT / "data" / "public-workloads.json").read_text(encoding="utf-8"))
    data = prepare(manifest, tok)

    model = AutoModelForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()
    ctx = SimpleNamespace(target=model, device="cuda",
                          eos_id=int(model.config.eos_token_id), max_active=8)

    factories = {
        "baseline": lambda: BaselineEngine(model, max_active=8, device="cuda"),
        "optimized": lambda: submission.make_engine(ctx, "optimized"),
        "ablation": lambda: submission.make_engine(ctx, "ablation"),
    }
    oc = OracleCache(model)

    out = {"environment": {"gpu": torch.cuda.get_device_name(0),
                           "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "target_revision": TARGET_REVISION},
           "workloads": {}}
    summary = {}

    for wname in ("burst", "pressure"):
        reqs, is_p = data[wname], (wname == "pressure")
        out["workloads"][wname], summary[wname] = {}, {}
        for vname, fac in factories.items():
            trials, rows = [], []
            for k in range(TRIALS):
                warmup(fac)
                res, peak = replay(reqs, fac, pressure=is_p)
                exact = oc.exact_fraction(res, reqs)
                m = metrics(res, reqs, is_p)
                trials.append({
                    "peak_allocated_mib": peak,
                    "token_ids": {rid: v["token_ids"] for rid, v in res.items()},
                    "scheduled_arrival_ms": {rid: v["scheduled_arrival_ms"] for rid, v in res.items()},
                    "commit_ms": {rid: v["commit_ms"] for rid, v in res.items()},
                })
                rows.append({"exact": exact, **{a: round(b, 1) for a, b in m.items()},
                             "peak_mib": round(peak)})
                print(wname, vname, k, rows[-1], flush=True)
            out["workloads"][wname][vname] = {"trials": trials}
            summary[wname][vname] = rows

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "practice.json").write_text(json.dumps(out), encoding="utf-8")
    (results / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote results/practice.json and results/summary.json")


if __name__ == "__main__":
    main()