"""Entry point: make_engine(context, variant). Placeholder until optimized/ablation exist.
TODO: check the kit's context fields (target, device, max_active) against the real contract."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.baseline import BaselineEngine


from engine.batched import BatchedEngine

def make_engine(context, variant):
    kw = dict(max_active=context.max_active, device=context.device)
    if variant == "optimized":
        return BatchedEngine(context.target, **kw)
    if variant == "ablation":
        return BatchedEngine(context.target, batch_decode=False, **kw)
    raise ValueError(variant)