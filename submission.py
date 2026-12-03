"""Entry point: make_engine(context, variant). Placeholder until optimized/ablation exist.
TODO: check the kit's context fields (target, device, max_active) against the real contract."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.baseline import BaselineEngine


def make_engine(context, variant):
    # variants "optimized" and "ablation" will be added with BatchedEngine
    return BaselineEngine(context.target, device=context.device, max_active=context.max_active)
