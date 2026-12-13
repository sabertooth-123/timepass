"""Step-level simulator of the engines on the public traces, with a T4 cost model.
Costs (ms) are parameters; the goal is to attribute Burst TTFT, not to predict exact numbers."""
import json, glob, math
from pathlib import Path
W = json.load(open(Path(__file__).resolve().parents[1] / 'data' / 'public-workloads.json'))

def p95(v):
    s = sorted(v); return s[math.ceil(0.95*len(s))-1]

class R:
    def __init__(s, d):
        s.id, s.arr, s.L, s.n = d['request_id'], d['arrival_ms'], d['prompt_tokens'], d['output_tokens']
        s.topic, s.steady = d['topic'], d.get('steady', False)
        s.pf = 0; s.toks = 0; s.commits = []; s.admit = None
        s.blame = dict(queue=0.0, own_prefill=0.0, other_prefill=0.0, decode=0.0, idle=0.0)

def run(trace, policy, cost, pressure=False):
    reqs = [R(d) for d in W[trace]]
    steady = [r for r in reqs if r.steady]
    t = 0.0; queue=[]; active=[]; pending=list(reqs) if not pressure else [r for r in reqs if r.steady]
    later = [] if not pressure else [r for r in reqs if not r.steady]
    sched = {r.id: r.arr for r in pending}
    trig = None; st = policy['state']()
    cache = {}   # prefix reuse: (topic, end) -> True when computed as full chunk sequence
    while any(r.toks < r.n for r in reqs):
        due = [r for r in pending if sched[r.id] <= t]
        for r in due: pending.remove(r); queue.append(r)
        if not queue and not active:
            t = min(sched[r.id] for r in pending); continue
        while queue and len(active) < 8:
            r = queue.pop(0); r.admit = t; active.append(r)
        plan = policy['plan'](st, active, queue, cache)   # list of ops: ('dec', [reqs], mode) / ('chunk', r, n_tokens_or_reuse)
        t0 = t
        for op in plan:
            if op[0] == 'dec':
                rs, mode = op[1], op[2]
                dt = cost['serial']*len(rs) if mode == 'serial' else cost['batch'](len(rs))
                others = [r for r in active if r.toks == 0 and r.pf < r.L or (r.toks == 0)]
                for r in active:
                    if r.toks == 0: r.blame['decode'] += dt
                t += dt
                for r in rs:
                    r.toks += 1; r.commits.append(t)
            else:
                r, reuse = op[1], op[2]
                dt = cost['reuse'] if reuse else cost['chunk']
                for q in active:
                    if q.toks == 0: q.blame['own_prefill' if q is r else 'other_prefill'] += dt
                t += dt
                n = min(128, r.L - r.pf); r.pf += n
                cache[(r.topic, r.pf)] = True
                if r.pf == r.L and policy.get('emit_first', lambda s, r: True)(st, r):
                    r.toks += 1; r.commits.append(t)
        t += cost['host']
        if pressure and trig is None and any(len(r.commits) >= 4 for r in steady):
            trig = min(r.commits[3] for r in steady if len(r.commits) >= 4)
            for r in later:
                sched[r.id] = trig + r.arr; pending.append(r)
        active = [r for r in active if r.toks < r.n]
        if t > 120000: raise RuntimeError('stuck')
    for r in reqs:
        if r.admit is not None: r.blame['queue'] = r.admit - sched[r.id]
    ttft = {r.id: r.commits[0] - sched[r.id] for r in reqs}
    out = dict(p95_ttft=p95(list(ttft.values())), makespan=max(r.commits[-1] for r in reqs) - min(sched[r.id] for r in reqs))
    if pressure:
        out['gap'] = p95([max(b-a for a, b in zip(r.commits, r.commits[1:])) for r in steady])
    worst = max(reqs, key=lambda r: ttft[r.id])
    return out, worst, ttft


NOSTATE = lambda: None

def oldest_prefill(active, skip=()):
    return next((r for r in active if r.pf < r.L and r not in skip), None)

def finishing(r): return r.toks + 1 >= r.n

# baseline: serial decode all decoders, one chunk oldest prefill
def plan_baseline(st, active, queue, cache):
    dec = [r for r in active if r.pf == r.L]
    ops = [('dec', dec, 'serial')] if dec else []
    p = oldest_prefill(active)
    if p: ops.append(('chunk', p, False))
    return ops

def make_patched(reuse=False):
    def plan(st, active, queue, cache):
        dec = [r for r in active if r.pf == r.L]
        ops = [('dec', dec, 'batch')] if dec else []
        p = oldest_prefill(active)
        if p: ops.append(('chunk', p, reuse and (p.topic, min(p.L, p.pf+128)) in cache))
        return ops
    return plan

# hybrid = AdaptiveExactEngine(decode_limit=2, oldest_first=True, hybrid=True)
def make_hybrid(limit=2, reuse=False):
    def plan(st, active, queue, cache):
        dec = [r for r in active if r.pf == r.L]
        pending = len(active) - len(dec)
        batch = (not queue) and pending <= 1
        lim = 8 if batch else limit
        ops = [('dec', dec, 'batch' if batch else 'serial')] if dec else []
        survivors = [r for r in active if not (r in dec and finishing(r))]
        slots = sum(r.pf == r.L for r in survivors)
        for r in survivors:
            rem = r.L - r.pf
            if rem == 0: continue
            if rem <= 128 and r.n > 1 and slots >= lim: continue
            ops.append(('chunk', r, reuse and (r.topic, min(r.L, r.pf+128)) in cache)); break
        return ops
    return plan

class State:
    def __init__(s): s.R = []; s.P = []; s.prot = set(); s.seen = set(); s.idle_prev = True


def make_candidate(kf=2, kb=1, reuse=True):
    """Model of engine/slot_release.py: protected requests held, others parked, prefix reuse."""
    def plan(st, active, queue, cache):
        new = [r for r in active if r.id not in st.seen]
        if st.idle_prev: st.prot |= {r.id for r in new}
        st.seen |= {r.id for r in active}
        st.R = [r for r in st.R if r in active]; st.P = [r for r in st.P if r in active]
        k = kf if not queue else kb
        st.P.sort(key=lambda r: r.n - r.toks)
        while len(st.R) < k and st.P: st.R.append(st.P.pop(0))
        ops = [('dec', list(st.R), 'batch')] if st.R else []
        surv = len([r for r in st.R if not finishing(r)])
        for r in [q for q in active if q.pf < q.L]:
            final = r.L - r.pf <= 128 and r.n > 1
            if final and r.id in st.prot and surv >= kf: continue
            ops.append(('chunk', r, reuse and (r.topic, min(r.L, r.pf + 128)) in cache))
            if final: (st.R if surv < k or r.id in st.prot else st.P).append(r)
            break
        st.idle_prev = not queue and all(q.toks >= q.n - 1 for q in active)
        return ops
    return plan


# Cost model (ms), calibrated so baseline / patched / hybrid / plain land within ~10% of the
# saved T4 medians (Burst 9.1 / 7.6 / 10.7 / 3.0 s; Pressure gap 425 / 337 / 140 / 145 ms).
COST = dict(serial=42, chunk=50, host=3, reuse=1.0, batch=lambda n: 42 if n == 1 else 42 + 30 * (n - 1))

if __name__ == "__main__":
    variants = [("baseline", NOSTATE, plan_baseline), ("patched", NOSTATE, make_patched()),
                ("hybrid", NOSTATE, make_hybrid()), ("candidate-noreuse", State, make_candidate(reuse=False)),
                ("candidate", State, make_candidate())]
    for per_row in (30, 25, 20):
        cost = dict(COST, batch=lambda n, p=per_row: 42 if n == 1 else 42 + p * (n - 1))
        print(f"--- exact batched decode: +{per_row} ms per extra row ---")
        for name, st, pl in variants:
            b, w, tt = run("burst", dict(state=st, plan=pl), cost)
            p, _, _ = run("pressure", dict(state=st, plan=pl), cost, pressure=True)
            x = w.blame
            print(f"{name:18s} Burst p95 TTFT {b['p95_ttft']:6.0f} ms (worst {w.id}: queue {x['queue']:5.0f}, "
                  f"decode {x['decode']:5.0f}, prefill {x['own_prefill'] + x['other_prefill']:4.0f}) | "
                  f"Pressure gap {p['gap']:4.0f} ms")
