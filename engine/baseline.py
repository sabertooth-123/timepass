"""Baseline engine: FIFO admit (<= max_active); each step runs one forward per decoding
request, then one prefill chunk for the oldest prefilling request."""
from collections import deque

from .common import Req, pick, run_chunk


class BaselineEngine:
    def __init__(self, model, max_active=8, chunk=128, device="cuda"):
        self.model, self.device = model, device
        self.max_active, self.chunk = max_active, chunk
        self.queue, self.active = deque(), []

    def busy(self):
        return bool(self.queue or self.active)

    def step(self, arrivals, emit):
        for r in arrivals:
            self.queue.append(Req(r))
        while len(self.active) < self.max_active and self.queue:
            self.active.append(self.queue.popleft())

        decoders = [r for r in self.active if r.pf >= len(r.prompt)]
        pf_req = next((r for r in self.active if r.pf < len(r.prompt)), None)

        for r in decoders:
            r.last = pick(run_chunk(self.model, [r.last], r.cache, self.device))
            r.toks += 1
            emit(r.id, r.last)

        if pf_req is not None:
            ids = pf_req.prompt[pf_req.pf: pf_req.pf + self.chunk]
            logits = run_chunk(self.model, ids, pf_req.cache, self.device)
            pf_req.pf += len(ids)
            if pf_req.pf >= len(pf_req.prompt):
                pf_req.last = pick(logits)
                pf_req.toks += 1
                emit(pf_req.id, pf_req.last)

        self.active = [r for r in self.active if r.toks < r.n_out]
