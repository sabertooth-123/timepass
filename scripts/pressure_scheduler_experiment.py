"""Profile and compare exact Pressure schedulers on the pinned Colab T4."""

import argparse
import json
import random
import statistics
from time import perf_counter_ns
from unittest.mock import patch
from collections import Counter
from pathlib import Path

from engine.batched import BatchedEngine
from engine.common import Req, pick, run_chunk


class CappedExactEngine(BatchedEngine):
    """Bound decode work per step while allowing unfinished prefill to progress."""

    def __init__(self, model, *, decode_limit, serial=False, **kwargs):
        super().__init__(model, **kwargs)
        if not 1 <= decode_limit <= self.max_active:
            raise ValueError("decode_limit must be between 1 and max_active")
        self.decode_limit = decode_limit
        self.serial = serial

    def _step(self, arrivals, emit):
        self.queue.extend(Req(request) for request in arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.popleft())

        decoders = [request for request in self.active if request.pf == len(request.prompt)]
        if self.serial:
            for request in decoders:
                self.stats["batch"][1] += 1
                token = pick(run_chunk(self.model, [request.last], request.cache, self.device))
                self._commit(request, token, emit)
        elif decoders:
            for request, token in zip(decoders, self.decode_batch(decoders), strict=True):
                self._commit(request, token, emit)

        self.active = [request for request in self.active if request.toks < request.n_out]
        slots_used = sum(request.pf == len(request.prompt) for request in self.active)

        for request in self.active:
            remaining = len(request.prompt) - request.pf
            if not remaining:
                continue
            needs_slot = remaining <= self.chunk and request.n_out > 1
            if needs_slot and slots_used >= self.decode_limit:
                # Other requests can still advance through nonfinal chunks.
                continue
            ids = request.prompt[request.pf : request.pf + self.chunk]
            self.stats["chunk"][len(ids)] += 1
            logits = run_chunk(self.model, ids, request.cache, self.device)
            request.pf += len(ids)
            if request.pf == len(request.prompt):
                self._commit(request, pick(logits), emit)
                if request.toks == request.n_out:
                    self.active.remove(request)
            break

    @staticmethod
    def _commit(request, token, emit):
        request.last = int(token)
        request.toks += 1
        emit(request.id, request.last)


def score(rows, baseline, workload):
    """Apply the official per-trace timing and exactness rules to practice."""
    primary = "p95_ttft" if workload == "burst" else "p95_worst_gap"
    median = {
        key: statistics.median(row["metrics"][key] for row in rows)
        for key in rows[0]["metrics"]
    }
    reference = {
        key: statistics.median(row["metrics"][key] for row in baseline)
        for key in median
    }
    guards = ["makespan"]
    if workload == "pressure":
        guards.append("p95_ttft")
    exact = min(row["exact_fraction"] for row in rows)
    eligible = exact == 1 and all(median[key] <= 1.25 * reference[key] for key in guards)
    return {
        "median_ms": median,
        "primary_trials_ms": [row["metrics"][primary] for row in rows],
        "half_baseline_ms": reference[primary] / 2,
        "exact_fraction": exact,
        "eligible": eligible,
        "latency_points": (
            20 * min(1, reference[primary] / (2 * max(0.001, median[primary])))
            if eligible else 0
        ),
    }


def seeded_traces(workloads):
    """Generate the 60 prior robustness traces from the public token pool."""
    pool = [token for requests in workloads.values() for r in requests for token in r["prompt_ids"]]
    lengths = [1, 2, 7, 64, 127, 128, 129, 200, 255, 256, 257, 300, 511, 513, 640, 768]
    outputs = [1, 1, 2, 3, 8, 24, 48, 64]

    def sample(rng, length):
        start = rng.randrange(len(pool))
        return [pool[(start + offset) % len(pool)] for offset in range(length)]

    def prompt(rng, length, bank):
        style = rng.random()
        if bank and style < 0.25:
            previous = rng.choice(bank)
            return (previous * (length // len(previous) + 1))[:length]
        if bank and style < 0.5:
            previous = rng.choice(bank)
            shared = rng.randint(1, min(len(previous), length))
            return previous[:shared] + sample(rng, length - shared)
        return sample(rng, length)

    for seed in range(106, 136):
        for pressure in (False, True):
            rng = random.Random(seed)
            bank = []
            requests = []
            for index in range(rng.randint(5 if pressure else 1, 24)):
                steady = pressure and index < 4
                length = rng.choice([1, 128, 129, 200] if steady else lengths)
                ids = prompt(rng, length, bank)
                bank.append(ids)
                if pressure:
                    arrival = 0 if index <= 4 else rng.choice(
                        [0, rng.randint(0, 300), rng.randint(0, 1500)]
                    )
                    count = rng.randint(12, 64) if steady else rng.choice(outputs)
                else:
                    arrival = rng.choice([0, 0, 0, rng.randint(0, 300), rng.randint(0, 1500)])
                    count = rng.choice(outputs)
                requests.append(dict(
                    request_id=f"{'pressure' if pressure else 'burst'}-{seed}-{index}",
                    arrival_ms=arrival, prompt_ids=ids, output_tokens=count, steady=steady,
                ))
            if not pressure:
                requests.sort(key=lambda r: r["arrival_ms"])
            yield pressure, requests


class AdaptiveExactEngine(CappedExactEngine):
    """Keep serial decode under contention and optionally batch light queue states."""

    def __init__(self, model, *, decode_limit, oldest_first=False, hybrid=False, **kwargs):
        super().__init__(model, decode_limit=decode_limit, serial=True, **kwargs)
        self.oldest_first = oldest_first
        self.hybrid = hybrid
        self.last_emission = {}
        self.emission_count = 0

    def _step(self, arrivals, emit):
        self.queue.extend(Req(request) for request in arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.popleft())

        decoders = [request for request in self.active if request.pf == len(request.prompt)]
        pending_prefills = len(self.active) - len(decoders)
        batch = self.hybrid and not self.queue and pending_prefills <= 1
        limit = self.max_active if batch else self.decode_limit

        if decoders and batch:
            for request, token in zip(decoders, self.decode_batch(decoders), strict=True):
                self._commit(request, token, emit)
        else:
            if self.oldest_first:
                decoders.sort(key=lambda request: self.last_emission[request.id])
            for request in decoders:
                self.stats["batch"][1] += 1
                token = pick(run_chunk(self.model, [request.last], request.cache, self.device))
                self._commit(request, token, emit)

        self.active = [request for request in self.active if request.toks < request.n_out]
        slots_used = sum(request.pf == len(request.prompt) for request in self.active)
        for request in self.active:
            remaining = len(request.prompt) - request.pf
            if remaining == 0:
                continue
            if remaining <= self.chunk and request.n_out > 1 and slots_used >= limit:
                continue
            ids = request.prompt[request.pf:request.pf + self.chunk]
            self.stats["chunk"][len(ids)] += 1
            logits = run_chunk(self.model, ids, request.cache, self.device)
            request.pf += len(ids)
            if request.pf == len(request.prompt):
                self._commit(request, pick(logits), emit)
                if request.toks == request.n_out:
                    self.active.remove(request)
            break

    def _commit(self, request, token, emit):
        super()._commit(request, token, emit)
        self.emission_count += 1
        if request.toks < request.n_out:
            self.last_emission[request.id] = self.emission_count
        else:
            self.last_emission.pop(request.id, None)


class ProfiledSerialEngine(CappedExactEngine):
    """Record host intervals for a separate warmed, instrumented replay."""

    def __init__(self, model, *, decode_limit):
        super().__init__(model, decode_limit=decode_limit, serial=True)
        self.events = []
        self.emissions = {}
        self.profile_step = 0

    def _step(self, arrivals, emit):
        self.profile_step += 1
        original_forward = run_chunk

        def record_forward(model, tokens, cache, device):
            request = next(request for request in self.active if request.cache is cache)
            phase = "decode" if request.pf == len(request.prompt) else "prefill"
            start = perf_counter_ns()
            logits = original_forward(model, tokens, cache, device)
            self.events.append((phase, request.id, self.profile_step, len(tokens), start, perf_counter_ns()))
            return logits

        def record_emit(request_id, token):
            self.emissions.setdefault(request_id, []).append(perf_counter_ns())
            emit(request_id, token)

        with patch.dict(globals(), {"run_chunk": record_forward}):
            return super()._step(arrivals, record_emit)


def gap_profile(engine, requests):
    rows = []
    for request in requests:
        request_id = request["request_id"]
        timestamps = engine.emissions[request_id]
        if not request.get("steady") or len(timestamps) < 2:
            continue
        index, (start, end) = max(
            enumerate(zip(timestamps, timestamps[1:]), 1),
            key=lambda pair: pair[1][1] - pair[1][0],
        )
        by_phase = Counter()
        events = []
        for phase, owner, step, size, left, right in engine.events:
            overlap_ms = (min(end, right) - max(start, left)) / 1_000_000
            if overlap_ms > 0:
                bucket = phase if phase == "prefill" else ("self_decode" if owner == request_id else "other_decode")
                by_phase[bucket] += overlap_ms
                events.append({"phase": phase, "request_id": owner, "step": step, "tokens": size, "overlap_ms": overlap_ms})
        gap_ms = (end - start) / 1_000_000
        rows.append({
            "request_id": request_id,
            "from_token": index,
            "gap_ms": gap_ms,
            "forward_host_ms": dict(by_phase),
            "other_host_or_idle_ms": gap_ms - sum(by_phase.values()),
            "events": events,
        })
    return sorted(rows, key=lambda row: row["gap_ms"], reverse=True)


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from data.prepare_inputs import TARGET, TARGET_REVISION, prepare
    from engine import batched
    from engine.baseline import BaselineEngine
    from harness.oracle import OracleCache
    from harness.replay import metrics, replay, warmup

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise SystemExit("A verified NVIDIA Tesla T4 is required.")
    if (torch.__version__, transformers.__version__) != ("2.12.0+cu126", "5.15.1"):
        raise SystemExit("Use the pinned PyTorch and Transformers environment.")

    repo = Path(batched.__file__).resolve().parents[1]
    if "head_stride = n_rep if k.shape[1] == q.shape[1] else 1" not in (repo / "engine/exact.py").read_text():
        raise SystemExit("Use the isolated checkout with the exact KV-head fix.")
    if args.output.exists():
        raise SystemExit(f"Results already exist at {args.output}.")

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16,
    ).to("cuda").eval()
    workloads = prepare(json.loads((repo / "data/public-workloads.json").read_text()), tokenizer)
    oracle = OracleCache(model)
    factories = {
        "baseline": lambda: BaselineEngine(model),
        "patched": lambda: BatchedEngine(model),
        "cap4-serial": lambda: CappedExactEngine(model, decode_limit=4, serial=True),
        "cap3-serial": lambda: CappedExactEngine(model, decode_limit=3, serial=True),
        "cap2-serial": lambda: CappedExactEngine(model, decode_limit=2, serial=True),
    }
    output = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
        "profile": {},
        "screen": {},
        "confirmation": {},
        "scores": {},
    }

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(output, indent=2))
        temp.replace(args.output)

    def timed_trial(workload, variant):
        reqs = workloads[workload]
        factory = factories[variant]
        warmup(factory)
        raw, peak = replay(reqs, factory, pressure=workload == "pressure")
        mismatches = [r["request_id"] for r in reqs if raw[r["request_id"]]["token_ids"] != oracle.for_request(r)]
        row = {
            "metrics": metrics(raw, reqs, pressure=workload == "pressure"),
            "exact_fraction": 1 - len(mismatches) / len(reqs),
            "mismatches": mismatches,
            "peak_allocated_mib": peak,
            "raw": raw,
        }
        print("TRIAL", workload, variant, row["metrics"], "mismatches", mismatches, flush=True)
        return row

    save()
    requests = workloads["pressure"]
    warmup(factories["cap4-serial"])
    profiled = []

    def build_profiled():
        engine = ProfiledSerialEngine(model, decode_limit=4)
        profiled.append(engine)
        return engine

    trace, _ = replay(requests, build_profiled, pressure=True)
    output["profile"] = {
        "clock": "Host monotonic clock. Forward intervals exclude token selection and may undercount asynchronous GPU work.",
        "gaps": gap_profile(profiled[0], requests),
        "metrics": metrics(trace, requests, pressure=True),
    }
    save()
    print("PROFILE", json.dumps(output["profile"]), flush=True)

    for name in factories:
        output["screen"][name] = timed_trial("pressure", name)
        save()
    base = output["screen"]["baseline"]

    def screen_rank(name):
        row = output["screen"][name]
        result = score([row], [base], "pressure")
        return not result["eligible"], result["median_ms"]["p95_worst_gap"]

    sweep = ["cap2-serial", "cap3-serial", "cap4-serial"]
    serial_choice = min(sweep, key=screen_rank)
    decode_limit = int(serial_choice[3])
    factories["oldest-first"] = lambda: AdaptiveExactEngine(
        model, decode_limit=decode_limit, oldest_first=True,
    )
    factories["hybrid"] = lambda: AdaptiveExactEngine(
        model, decode_limit=decode_limit, oldest_first=True, hybrid=True,
    )
    for name in ("oldest-first", "hybrid"):
        output["screen"][name] = timed_trial("pressure", name)
        save()

    best_pressure = min([*sweep, "oldest-first", "hybrid"], key=screen_rank)
    confirmed = list(dict.fromkeys(("baseline", "patched", "cap4-serial", serial_choice, best_pressure, "hybrid")))
    output["screen_selected_cap"] = decode_limit
    output["confirmed_variants"] = confirmed
    for workload in ("pressure", "burst"):
        rows = {name: [] for name in confirmed}
        output["confirmation"][workload] = rows
        for offset in range(3):
            for name in confirmed[offset:] + confirmed[:offset]:
                rows[name].append(timed_trial(workload, name))
                save()
        output["scores"][workload] = {
            name: score(runs, rows["baseline"], workload) for name, runs in rows.items()
        }
        save()

    scores = output["scores"]
    output["practice_total"] = {
        name: sum(15 * group[name]["exact_fraction"] + group[name]["latency_points"] for group in scores.values())
        for name in confirmed
    }
    eligible = [name for name in confirmed if name not in ("baseline", "patched")
                and all(group[name]["eligible"] for group in scores.values())]
    if not eligible:
        output["complete"] = True
        save()
        return
    winner = min(eligible, key=lambda name: scores["pressure"][name]["median_ms"]["p95_worst_gap"])
    output["winner"] = winner
    validation = dict(traces=0, exact_traces=0, requests=0, exact_requests=0, tokens=0, matching_tokens=0, mismatches=[])
    output["seeded_validation"] = validation
    save()
    print("PUBLIC_SUMMARY", json.dumps({key: output[key] for key in ("scores", "practice_total", "winner")}), flush=True)
    corpus = list(seeded_traces(workloads))
    assert len(corpus) == 60
    assert sum(len(reqs) for _, reqs in corpus) == 812
    assert sum(r["output_tokens"] for _, reqs in corpus for r in reqs) == 18803
    warmup(factories[winner])
    for index, (pressure, reqs) in enumerate(corpus, 1):
        raw, _ = replay(reqs, factories[winner], pressure=pressure)
        exact_requests = 0
        for req in reqs:
            expected = oracle.for_request(req)
            actual = raw[req["request_id"]]["token_ids"]
            if expected == actual:
                exact_requests += 1
            else:
                first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
                validation["mismatches"].append({"trace": index, "request": req["request_id"], "first_mismatch_token": first})
            validation["tokens"] += max(len(actual), len(expected))
            validation["matching_tokens"] += sum(a == b for a, b in zip(actual, expected))
        validation["traces"] = index
        validation["requests"] += len(reqs)
        validation["exact_requests"] += exact_requests
        validation["exact_traces"] += exact_requests == len(reqs)
        save()
        print("SEEDED", {key: value for key, value in validation.items() if key != "mismatches"}, flush=True)
    output["complete"] = True
    save()


if __name__ == "__main__":
    main()
