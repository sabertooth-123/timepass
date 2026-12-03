import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from engine.baseline import BaselineEngine
from engine.batched import BatchedEngine
from harness.oracle import oracle
from harness.replay import run_untimed

torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=1024)
model = Qwen2ForCausalLM(cfg).eval()

def make(rid, plen, nout):
    g = torch.Generator().manual_seed(plen)
    ids = torch.randint(0, 200, (plen,), generator=g).tolist()
    return dict(request_id=rid, arrival_ms=0, prompt_ids=ids, output_tokens=nout)

reqs = [make("a", 5, 12), make("b", 40, 12), make("c", 3, 12), make("d", 200, 6)]
refs = {r["request_id"]: oracle(model, r["prompt_ids"], r["output_tokens"], device="cpu")
        for r in reqs}

engines = {
    "baseline": lambda: BaselineEngine(model, device="cpu"),
    "batched":  lambda: BatchedEngine(model, device="cpu"),
    "ablation": lambda: BatchedEngine(model, batch_decode=False, device="cpu"),
}
for name, factory in engines.items():
    got = run_untimed(reqs, factory())
    for r in reqs:
        rid = r["request_id"]
        ok = got[rid] == refs[rid]
        print(name, rid, "OK" if ok else f"MISMATCH\n got {got[rid]}\n ref {refs[rid]}")