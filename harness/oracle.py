"""Reference oracle: each request alone, 128-token prefill chunks, greedy, lowest ID on ties."""
from transformers import DynamicCache

from engine.common import pick, run_chunk

CHUNK = 128


def oracle(model, prompt_ids, n_out, device="cuda", chunk=CHUNK):
    cache = DynamicCache()
    for s in range(0, len(prompt_ids), chunk):
        logits = run_chunk(model, prompt_ids[s:s + chunk], cache, device)
    toks = [pick(logits)]
    while len(toks) < n_out:
        toks.append(pick(run_chunk(model, [toks[-1]], cache, device)))
    return toks


class OracleCache:
    """Computes each request's oracle output once and remembers it."""

    def __init__(self, model, device="cuda"):
        self.model, self.device, self.store = model, device, {}

    def for_request(self, r):
        rid = r["request_id"]
        if rid not in self.store:
            self.store[rid] = oracle(self.model, r["prompt_ids"], r["output_tokens"], self.device)
        return self.store[rid]

    def exact_fraction(self, res, requests):
        ok = sum(res[r["request_id"]]["token_ids"] == self.for_request(r) for r in requests)
        return ok / len(requests)
