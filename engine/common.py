"""Shared helpers: tie-safe argmax, one forward chunk, and the per-request state."""
import torch
from transformers import DynamicCache


def pick(logits_row):
    """Greedy argmax; on exact ties the lowest token ID wins (matches the oracle)."""
    m = logits_row.max()
    return int((logits_row == m).nonzero()[0])


@torch.no_grad()
def run_chunk(model, ids_list, cache, device="cuda"):
    """Run ids_list through the model with this request's cache; return last-position logits."""
    x = torch.tensor([ids_list], device=device)
    out = model(input_ids=x, past_key_values=cache, use_cache=True)
    return out.logits[0, -1]


class Req:
    def __init__(self, r):
        self.id = r["request_id"]
        self.prompt = r["prompt_ids"]
        self.n_out = r["output_tokens"]
        self.pf = 0                  # prompt tokens already prefilled
        self.cache = DynamicCache()
        self.toks = 0                # tokens emitted so far
        self.last = None             # last emitted token
