"""Batched decode engine: padded batched decode + baseline-style prefill.
Ablation switch batch_decode=False gives baseline (one-forward-per-decoder) behaviour."""
import time
from collections import Counter
from contextlib import nullcontext
from .exact import exact_ops

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .baseline import BaselineEngine
from .common import Req, pick, run_chunk
# this is used to find each row's max, mark their position equal to 1
def pick_rows(logits):
    m = logits.max(dim=-1, keepdim=True).values
    idx = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(logits == m, idx, logits.shape[-1]).min(dim=-1).values.tolist()

# TODO: pad_and_cat(reqs) -> per-layer (K_j, V_j) batch tensors, L

def pad_and_cat(reqs):  # it oads every request key and value on the left and stacks them into one tensor
    lens = [r.cache.layers[0].keys.shape[-2] for r in reqs]
    L = max(lens)
    kv_pairs = []
    for j in range(len(reqs[0].cache.layers)):
        ks = [F.pad(r.cache.layers[j].keys, (0, 0, L - l, 0)) for r, l in zip(reqs, lens)]
        vs = [F.pad(r.cache.layers[j].values, (0, 0, L - l, 0)) for r, l in zip(reqs, lens)]
        kv_pairs.append((torch.cat(ks, dim=0), torch.cat(vs, dim=0)))
    return kv_pairs, L, lens

# TODO: build_cache(kv_pairs) -> DynamicCache(ddp_cache_data=kv_pairs)

def build_cache(kv_pairs):
    return DynamicCache(ddp_cache_data=kv_pairs)

# TODO: build_inputs(reqs, L) -> input_ids [n,1], position_ids [n,1], attention_mask [n,L+1]

def build_inputs(reqs, lens, L, device):
    ids = torch.tensor([[r.last] for r in reqs], device=device)
    pos = torch.tensor([[l] for l in lens], device=device)
    mask = torch.zeros(len(reqs), L + 1, dtype=torch.long, device=device)
    for i, l in enumerate(lens):
        mask[i, L - l:] = 1
    return ids, pos, mask


# TODO: write_back(reqs, cache, L) -> strip padding, store each request's own cache

def write_back(reqs, cache, lens, L):
    for j, layer in enumerate(cache.layers):
        for i, (r, l) in enumerate(zip(reqs, lens)):
            r.cache.layers[j].keys = layer.keys[i, :, L - l:, :].unsqueeze(0)
            r.cache.layers[j].values = layer.values[i, :, L - l:, :].unsqueeze(0)

# TODO: BatchedEngine (prefill stays as in BaselineEngine; decode_batch wires the above together)

class BatchedEngine(BaselineEngine):
    def __init__(self, model, batch_decode=True, exact_decode=True, **kw):
        super().__init__(model, **kw)
        self.batch_decode = batch_decode
        self.exact_decode = exact_decode
        self.n_rep = model.config.num_attention_heads // model.config.num_key_value_heads
        self.stats = {"batch": Counter(), "chunk": Counter(), "step_ms": []}

    @torch.no_grad()
    def decode_batch(self, decoders):
        self.stats["batch"][len(decoders)] += 1
        kv_pairs, L, lens = pad_and_cat(decoders)
        cache = build_cache(kv_pairs)
        ids, pos, mask = build_inputs(decoders, lens, L, device=self.device)
        ctx = exact_ops(self.n_rep, [l + 1 for l in lens]) if self.exact_decode else nullcontext()
        with ctx:
            out = self.model(input_ids=ids, position_ids=pos, attention_mask=mask,
                             past_key_values=cache, use_cache=True)
        toks = pick_rows(out.logits[:, -1, :])
        assert len(toks) == len(decoders)
        write_back(decoders, out.past_key_values, lens, L)
        return toks

    def step(self, arrivals, emit):
        t0 = time.perf_counter()
        self._step(arrivals, emit)
        self.stats["step_ms"].append((time.perf_counter() - t0) * 1e3)

    def _step(self, arrivals, emit):
        for r in arrivals:
            self.queue.append(Req(r))
        while len(self.active) < self.max_active and self.queue:
            self.active.append(self.queue.popleft())

        decoders = [r for r in self.active if r.pf >= len(r.prompt)]
        pf_req = next((r for r in self.active if r.pf < len(r.prompt)), None)

        if decoders and self.batch_decode:
            toks = self.decode_batch(decoders)
            for r, t in zip(decoders, toks):
                r.last = int(t)
                r.toks += 1
                emit(r.id, r.last)
        else:
            for r in decoders:
                self.stats["batch"][1] += 1
                r.last = pick(run_chunk(self.model, [r.last], r.cache, device=self.device))
                r.toks += 1
                emit(r.id, r.last)

        if pf_req is not None:
            ids = pf_req.prompt[pf_req.pf: pf_req.pf + self.chunk]
            self.stats["chunk"][len(ids)] += 1
            logits = run_chunk(self.model, ids, pf_req.cache, self.device)
            pf_req.pf += len(ids)
            if pf_req.pf >= len(pf_req.prompt):
                pf_req.last = pick(logits)
                pf_req.toks += 1
                emit(pf_req.id, pf_req.last)

        self.active = [r for r in self.active if r.toks < r.n_out]
