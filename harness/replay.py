"""Timed replay driver + metrics (our own copy of the benchmark's rules)."""
import math
import time

import torch


def p95(vals):
    s = sorted(vals)
    return s[math.ceil(0.95 * len(s)) - 1]          # nearest-rank


def strip(r):
    """Hide everything except what an engine is allowed to see (no 'steady' label)."""
    return {k: r[k] for k in ("request_id", "arrival_ms", "prompt_ids", "output_tokens")}


def run_untimed(requests, engine):
    got = {r["request_id"]: [] for r in requests}
    emit = lambda rid, t: got[rid].append(t)
    pending = [strip(r) for r in requests]
    while pending or engine.busy():
        engine.step(pending, emit)
        pending = []
    return got


def replay(requests, factory, pressure=False, timeout_s=90):
    eng = factory()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    now = lambda: (time.perf_counter() - t0) * 1000

    commits = {r["request_id"]: [] for r in requests}
    sched, waiting = {}, []
    steady = {r["request_id"] for r in requests if r.get("steady")}
    state = {"trigger": None}

    for i, r in enumerate(requests):
        if pressure and r["request_id"] not in steady:
            continue
        sched[r["request_id"]] = r["arrival_ms"]
        waiting.append((r["arrival_ms"], i, r))

    def emit(rid, tok):
        commits[rid].append((now(), tok))
        if pressure and state["trigger"] is None and rid in steady and len(commits[rid]) == 4:
            state["trigger"] = commits[rid][-1][0]
            for j, rr in enumerate(requests):
                if rr["request_id"] not in steady:
                    s = state["trigger"] + rr["arrival_ms"]
                    sched[rr["request_id"]] = s
                    waiting.append((s, j, rr))

    total = sum(r["output_tokens"] for r in requests)
    while sum(len(v) for v in commits.values()) < total:
        t = now()
        if t > timeout_s * 1000:
            raise TimeoutError("replay exceeded the time limit")
        due = sorted((w for w in waiting if w[0] <= t), key=lambda w: (w[0], w[1]))
        for w in due:
            waiting.remove(w)
        arrivals = [strip(w[2]) for w in due]
        if not arrivals and not eng.busy():
            time.sleep(0.0005)
            continue
        eng.step(arrivals, emit)

    peak = torch.cuda.max_memory_allocated() / 2**20
    res = {rid: dict(token_ids=[c[1] for c in cs],
                     scheduled_arrival_ms=sched[rid],
                     commit_ms=[c[0] for c in cs])
           for rid, cs in commits.items()}
    return res, peak


def warmup(factory):
    reqs = [dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
            dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
    replay(reqs, factory)


def metrics(res, requests, pressure=False):
    ttft = [v["commit_ms"][0] - v["scheduled_arrival_ms"] for v in res.values()]
    last = max(v["commit_ms"][-1] for v in res.values())
    first = min(v["scheduled_arrival_ms"] for v in res.values())
    m = dict(p95_ttft=p95(ttft), makespan=last - first)
    if pressure:
        gaps = []
        for r in requests:
            if r.get("steady"):
                c = res[r["request_id"]]["commit_ms"]
                gaps.append(max(b - a for a, b in zip(c, c[1:])))
        m["p95_worst_gap"] = p95(gaps)
    return m
