"""Burst TTFT candidate: slot-release scheduling + exact chunk-level prefix reuse.

Why: on Burst the worst first token belongs to a request that waits in the queue for one
of the 8 slots. A slot only frees when an admitted request finishes all its tokens.
The patched engine decodes every admitted request every step, so all of them finish
late at about the same time. This engine finishes a few requests first instead.

Scheduling (numerics unchanged, decode uses the same exact path as BatchedEngine):
  * running: requests decoded every step, in one exact batched forward (or the
    single-request path when only one is running). A running request is never paused,
    so it never gets a gap from this scheduler.
  * parked: requests that already emitted their first token but wait for a running slot.
  * width k = k_free when nobody is queued, k_busy when requests wait for a slot.
    Free running slots are filled from parked requests with the fewest tokens left.
  * requests admitted into an idle engine (nothing active or queued before this step) are
    protected: they are never parked. If running already has k_free requests, their final
    prefill chunk is held (as in the hybrid), so their first token waits instead of their
    second one. Steady streams in Pressure arrive this way, so they never get a parking gap.
  * prefill: one 128-token chunk per step for the oldest admitted request still in
    prefill that is not held. Its first token is emitted at once; the request then joins
    running if there is room (or it is protected), otherwise it is parked.

Prefix reuse (exact by construction):
  Every prefill chunk computed here is a single-request forward with the oracle's
  shape, so the KV cache after chunk [s, e) depends only on prompt[:e]. We store a
  copy of that cache and the chunk's last-position logits under the key prompt[:e].
  A later request whose next chunk ends at the same position with the same tokens
  (same start, because chunks start at multiples of 128) takes the stored copy instead
  of running the forward. Snapshots live inside one engine object, so nothing survives
  between replays (the judge makes a fresh engine for each replay).
"""
from transformers import DynamicCache

from .batched import BatchedEngine
from .common import Req, pick, run_chunk


class SlotReleaseEngine(BatchedEngine):
    def __init__(self, model, k_free=2, k_busy=1, prefix_reuse=True, **kw):
        super().__init__(model, **kw)
        if not 1 <= k_busy <= self.max_active or not 1 <= k_free <= self.max_active:
            raise ValueError("k_free and k_busy must be between 1 and max_active")
        self.k_free, self.k_busy, self.prefix_reuse = k_free, k_busy, prefix_reuse
        self.running, self.parked = [], []
        self.protected = set()                    # ids of requests admitted into an idle engine
        self.snapshots = {}                       # tuple(prompt[:end]) -> (kv copies, logits)
        self.stats["reused_chunks"] = 0

    def _commit(self, r, token, emit):
        r.last = int(token)
        r.toks += 1
        emit(r.id, r.last)

    def _step(self, arrivals, emit):
        idle = not self.active and not self.queue
        for d in arrivals:
            self.queue.append(Req(d))
        while self.queue and len(self.active) < self.max_active:
            r = self.queue.popleft()
            self.active.append(r)
            if idle:
                self.protected.add(r.id)

        k = self.k_busy if self.queue else self.k_free
        self.parked.sort(key=lambda r: r.n_out - r.toks)    # stable: FIFO on ties
        while len(self.running) < k and self.parked:
            self.running.append(self.parked.pop(0))

        # 1. Decode every running request (never pause a running stream).
        if len(self.running) == 1:
            r = self.running[0]
            self.stats["batch"][1] += 1
            self._commit(r, pick(run_chunk(self.model, [r.last], r.cache, self.device)), emit)
        elif self.running:
            for r, t in zip(self.running, self.decode_batch(self.running), strict=True):
                self._commit(r, t, emit)
        self.active = [r for r in self.active if r.toks < r.n_out]
        self.running = [r for r in self.running if r.toks < r.n_out]

        # 2. One prefill chunk for the oldest admitted request still in prefill,
        #    skipping protected requests whose final chunk must wait for a running slot.
        for r in self.active:
            if r.pf == len(r.prompt):
                continue
            final = len(r.prompt) - r.pf <= self.chunk and r.n_out > 1
            if final and r.id in self.protected and len(self.running) >= self.k_free:
                continue
            self._prefill_chunk(r, emit, k)
            break

    def _prefill_chunk(self, r, emit, k):
        start = r.pf
        end = min(start + self.chunk, len(r.prompt))
        key = tuple(r.prompt[:end]) if self.prefix_reuse else None
        hit = self.snapshots.get(key) if key is not None else None
        self.stats["chunk"][end - start] += 1
        if hit is not None:
            kv, logits = hit
            # Fresh copies so this request's later appends never touch the snapshot.
            r.cache = DynamicCache(ddp_cache_data=[(kk.clone(), vv.clone()) for kk, vv in kv])
            self.stats["reused_chunks"] += 1
        else:
            logits = run_chunk(self.model, r.prompt[start:end], r.cache, self.device)
            if key is not None:
                kv = [(layer.keys.clone(), layer.values.clone()) for layer in r.cache.layers]
                self.snapshots[key] = (kv, logits.clone())
        r.pf = end
        if r.pf == len(r.prompt):
            self._commit(r, pick(logits), emit)
            if r.toks < r.n_out:
                room = len(self.running) < k or r.id in self.protected
                (self.running if room else self.parked).append(r)
            else:
                self.active.remove(r)
