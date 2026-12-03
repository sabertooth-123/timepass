import torch
from transformers import DynamicCache
from engine.batched import pad_and_cat, build_inputs

class Fake: pass
reqs = []
for l, last in ((3, 11), (6, 22), (2, 33)):
    r = Fake()
    r.last = last
    r.cache = DynamicCache(ddp_cache_data=[
        (torch.randn(1, 2, l, 4), torch.randn(1, 2, l, 4)) for _ in range(3)])
    reqs.append(r)

kv, L, lens = pad_and_cat(reqs)
print(L, lens, kv[0][0].shape)           # expect 6 [3, 6, 2] torch.Size([3, 2, 6, 4])
print(kv[0][0][0, 0, :3].abs().sum())    # request A's pad rows: expect 0
ids, pos, mask = build_inputs(reqs, lens, L, "cpu")
print(ids.tolist(), pos.tolist())        # [[11],[22],[33]] [[3],[6],[2]]
print(mask)                              # rows: 0001111 / 1111111 / 0000111