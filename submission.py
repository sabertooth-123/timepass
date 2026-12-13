"""Judge entry point for the validated hybrid scheduler and serial ablation."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.batched import BatchedEngine
from scripts.pressure_scheduler_experiment import AdaptiveExactEngine


def make_engine(context, variant):
    kw = dict(max_active=context.max_active, device=context.device)
    if variant == "optimized":
        return AdaptiveExactEngine(
            context.target,
            decode_limit=2,
            oldest_first=True,
            hybrid=True,
            **kw,
        )
    if variant == "ablation":
        return BatchedEngine(context.target, batch_decode=False, **kw)
    raise ValueError(variant)
