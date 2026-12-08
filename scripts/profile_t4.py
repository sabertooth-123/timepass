"""T4 forward-time profile: 1-token decode vs 128-token prefill vs batched decode."""
import copy
import torch
from transformers import DynamicCache
from engine.common import Req, run_chunk
from engine.batched import pad_and_cat, build_cache, build_inputs


def timeit(fn, iters=20, warm=5):
    """CUDA-event timing; one synchronize for the whole loop so timing isn't distorted."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
          for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in ev)
    return {"median_ms": round(ts[len(ts) // 2], 2), "min_ms": round(ts[0], 2), "max_ms": round(ts[-1], 2)}


@torch.no_grad()
def profile(model, prompt_ids, ctx=256):
    ids = prompt_ids[:ctx]
    assert len(ids) == ctx, "prompt too short, tile it first"
    base = DynamicCache()
    for s in range(0, ctx, 128):
        run_chunk(model, ids[s:s + 128], base)
    tok = ids[-1]
    print(f"--- context {ctx} ---")

    c = copy.deepcopy(base)
    print("decode b=1       ", timeit(lambda: run_chunk(model, [tok], c)))

    chunk = ids[:128]
    print("prefill 128 @ctx0", timeit(lambda: run_chunk(model, chunk, DynamicCache())))

    for b in (2, 4, 8):
        rs = []
        for i in range(b):
            r = Req({"request_id": f"p{i}", "prompt_ids": ids, "output_tokens": 8})
            r.cache = copy.deepcopy(base)
            r.last = tok
            rs.append(r)

        def pad_only():
            pad_and_cat(rs)

        def full():
            kv, L, lens = pad_and_cat(rs)
            i_, p_, m_ = build_inputs(rs, lens, L, "cuda")
            model(input_ids=i_, position_ids=p_, attention_mask=m_,
                  past_key_values=build_cache(kv), use_cache=True)

        print(f"decode b={b} pad+cat only   ", timeit(pad_only))
        print(f"decode b={b} pad+cat+forward", timeit(full))


def weights_gib(model):
    return round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30, 2)