"""Bit-exact batched decode.

Three ops give slightly different fp16 results when several rows are processed together:
the linear layers (gemv vs gemm kernels), RMSNorm (reduction order) and attention (the batched
path has a mask and expanded K/V heads, the single-request path has no mask and uses GQA).
Inside exact_ops() they run one row at a time, in the shapes the single-request path uses.
Rows with batch size 1 take the original code path unchanged."""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen2.modeling_qwen2 as mq

_orig_linear = nn.Linear.forward
_orig_rms = mq.Qwen2RMSNorm.forward
_orig_sdpa = F.scaled_dot_product_attention


def _linear(self, x):
    if x.shape[0] == 1:
        return _orig_linear(self, x)
    return torch.cat([F.linear(x[i:i + 1], self.weight, self.bias)
                      for i in range(x.shape[0])], dim=0)


def _rms(self, x):
    if x.shape[0] == 1:
        return _orig_rms(self, x)
    return torch.cat([_orig_rms(self, x[i:i + 1]) for i in range(x.shape[0])], dim=0)


def _make_sdpa(n_rep, keeps):
    def sdpa(q, k, v, attn_mask=None, **kw):
        if q.shape[0] == 1:
            return _orig_sdpa(q, k, v, attn_mask=attn_mask, **kw)
        # Transformers expands KV to all query heads only on the masked path;
        # with no mask (equal-length rows) it keeps the native KV heads.
        head_stride = n_rep if k.shape[1] == q.shape[1] else 1
        outs = []
        for i in range(q.shape[0]):
            keep = keeps[i]                                   # real key length of row i
            ki = k[i:i + 1, ::head_stride, -keep:, :].contiguous()  # undo repeat_kv, drop padding
            vi = v[i:i + 1, ::head_stride, -keep:, :].contiguous()
            outs.append(_orig_sdpa(q[i:i + 1], ki, vi, attn_mask=None, dropout_p=0.0,
                                   scale=kw.get("scale"), is_causal=False, enable_gqa=True))
        return torch.cat(outs, dim=0)
    return sdpa


@contextmanager
def exact_ops(n_rep, keeps):
    """keeps[i] = cache length of row i + 1 (the new token)."""
    nn.Linear.forward = _linear
    mq.Qwen2RMSNorm.forward = _rms
    F.scaled_dot_product_attention = _make_sdpa(n_rep, keeps)
    try:
        yield
    finally:
        nn.Linear.forward = _orig_linear
        mq.Qwen2RMSNorm.forward = _orig_rms
        F.scaled_dot_product_attention = _orig_sdpa