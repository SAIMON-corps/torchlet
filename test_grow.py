"""Tests for progressive growing, resume, evaluation, sampling and the lazy KV cache.  python test_grow.py"""
import os, random, tempfile, sys
import torchlet as ml
from torchlet import grow

ok_all = True
def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print("%-62s %s %s" % (name, "PASS" if cond else "FAIL", extra))

V, C, H, L, T = 40, 32, 4, 2, 24
def make(router="sigmoid", noise=0.0):
    ml.manual_seed(7)
    return ml.Llama(V, C=C, H=H, layers=L, max_T=T, moe=dict(n_experts=3, top_k=2, router=router, noise=noise, aux_weight=0.01))

rng = random.Random(1)
data = [rng.randrange(V) for _ in range(4000)]
for i in range(0, len(data) - 3, 3):  # some structure to learn
    data[i + 1] = (data[i] + 1) % V
val = data[-800:]
train = data[:-800]
ids = [rng.randrange(V) for _ in range(2 * 12)]

def logits(m):
    m.train(False)
    with ml.no_grad():
        return m(ids, 2, 12).tolist()

def maxdiff(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))

tmp = tempfile.mkdtemp()
P = lambda n: os.path.join(tmp, n)

# ---- growing keeps the outputs
m = make()
ml.fit(m, train, 30, 4, 16, lr=3e-3, log_every=0)
ref = logits(m)
n0 = grow.param_counts(m)
grow.add_experts(m, 1)
check("add_experts: outputs unchanged", maxdiff(ref, logits(m)) < 1e-6, "(diff %.1e)" % maxdiff(ref, logits(m)))
n1 = grow.param_counts(m)
check("add_experts: total grows, active only by the router columns", n1["total"] > n0["total"] and n1["active"] == n0["active"] + L * C,
      "(%d -> %d total, %d -> %d active)" % (n0["total"], n1["total"], n0["active"], n1["active"]))
grow.add_shared_expert(m, 16)
check("add_shared_expert: outputs unchanged", maxdiff(ref, logits(m)) < 1e-6)
grow.add_blocks(m, 1)
check("add_blocks: outputs unchanged", maxdiff(ref, logits(m)) < 1e-6 and len(m.blocks) == L + 1)
grow.add_blocks(m, 1, at=1)
check("add_blocks at an index: outputs unchanged", maxdiff(ref, logits(m)) < 1e-6 and len(m.blocks) == L + 2)
check("growth log recorded", [h[0] for h in grow.history(m)] == ["add_experts", "add_shared_expert", "add_blocks", "add_blocks"])

m2 = make()
ml.fit(m2, train, 10, 4, 16, lr=3e-3, log_every=0)
ref2 = logits(m2)
grow.widen_experts(m2, 8)
check("widen_experts: outputs unchanged", maxdiff(ref2, logits(m2)) < 1e-5, "(diff %.1e)" % maxdiff(ref2, logits(m2)))
d = ml.Llama(V, C=C, H=H, layers=2, max_T=T)
ml.fit(d, train, 5, 4, 16, log_every=0)
rd = logits(d)
grow.widen_experts(d, 8); grow.add_blocks(d, 1)
check("dense model: widen + add_blocks unchanged", maxdiff(rd, logits(d)) < 1e-5)

# ---- the new expert is hidden, then admitted, and receives tokens
m = make()
ml.fit(m, train, 20, 4, 16, lr=3e-3, log_every=0)
grow.add_experts(m, 1, ramp_steps=40, hold=10.0)
ml.moe_usage(m, reset=True)
m.train(False)
with ml.no_grad():
    m(ids, 2, 12)
check("new expert is hidden from the router at the start", all(v["share"][3] == 0 for v in ml.moe_usage(m).values()))
st = grow.freeze_base(m)
check("freeze_base: only new parts + router train", 0 < st["trainable"] < st["frozen"], str(st))
before = m.state_dict()
ml.moe_usage(m, reset=True)
ml.fit(m, train, 120, 4, 16, lr=2e-3, log_every=0)
u = ml.moe_usage(m)
shares = [v["share"][3] for v in u.values()]
check("new expert gets tokens once admitted", all(s > 0.02 for s in shares), "(shares %s)" % ["%.2f" % s for s in shares])
after = m.state_dict()
same = all(before[k] == after[k] for k in before if "experts.4" not in k and "experts.3" not in k and "router" not in k
           and "route_" not in k)
check("frozen base weights are untouched", same)
check("new expert weights changed", any(before[k] != after[k] for k in before if "experts.3" in k))

# ---- frozen INT8 base + new parts
m = make()
ml.fit(m, train, 40, 4, 16, lr=3e-3, log_every=0)
fp = ml.evaluate(m, val, 4, 16)
rep = ml.quant.quantize_checked(m, "int8", lambda mm: ml.evaluate(mm, val, 4, 16), max_rel=0.02, backup=P("fp32.tl"))
check("int8: loss within 2% of fp32", rep["ok"], "(%.4f -> %.4f, %.2f%%)" % (rep["before"], rep["after"], rep["rel"] * 100))
q_before = ml.evaluate(m, val, 4, 16)
grow.add_experts(m, 1, ramp_steps=30, hold=10.0)
grow.add_shared_expert(m, 16)
check("quantized + grown: loss unchanged", abs(ml.evaluate(m, val, 4, 16) - q_before) < 1e-5)
grow.freeze_base(m)
pc = grow.param_counts(m)
check("param_counts counts quantized weights", pc["total"] > pc["trainable"] > 0, str(pc))
base = {k: v for k, v in m.state_dict().items() if v[0] == "q"}
m.train(True)
ml.fit(m, train, 150, 4, 16, lr=3e-3, log_every=0, optimizer="adamw8bit")
check("int8 base stays bit-identical", all(m.state_dict()[k] == v for k, v in base.items()))
after_q = ml.evaluate(m, val, 4, 16)
check("training the new parts lowers held-out loss", after_q < q_before, "(%.4f -> %.4f)" % (q_before, after_q))

# ---- LoRA on the frozen int8 model, merged back into int8
l0 = logits(m)
ml.apply_lora(m, r=4, targets=("attn",))
grow.freeze_base(m)
check("lora on quantized base starts unchanged", maxdiff(l0, logits(m)) < 1e-5)
m.train(True)
ml.fit(m, train, 40, 4, 16, lr=3e-3, log_every=0)
l1 = logits(m)
ml.merge_lora(m)
check("merge_lora into int8 keeps outputs (requantized)", maxdiff(l1, logits(m)) < 0.2, "(diff %.3f)" % maxdiff(l1, logits(m)))

# ---- rebuild from checkpoint (growth log replayed) and rollback
m = make()
ml.fit(m, train, 15, 4, 16, log_every=0, ckpt=P("a.ckpt"))
a_loss = ml.evaluate(m, val, 4, 16)
grow.add_experts(m, 1); grow.add_shared_expert(m, 8); grow.add_blocks(m, 1)
ml.quantize(m, "int8")
ml.fit(m, train, 8, 4, 16, log_every=0, ckpt=P("b.ckpt"), lr=1e-3)
refb = logits(m)
m_b = grow.build(make, P("b.ckpt"))
check("grow.build replays growth + quantize and loads", maxdiff(refb, logits(m_b)) < 1e-6 and len(m_b.blocks) == L + 1)
m_a = grow.build(make, P("a.ckpt"))
check("rollback: build from the earlier checkpoint", abs(ml.evaluate(m_a, val, 4, 16) - a_loss) < 1e-6 and len(m_a.blocks) == L)

# ---- bit-exact resume (batch order, router noise, optimizer state)
def run(stop_at=None, resume=False, path=None):
    mm = make(noise=0.2) if not resume else grow.build(lambda: make(noise=0.2), path)
    inf = {}
    ml.fit(mm, train, 12, 4, 16, lr=3e-3, log_every=0, optimizer="adamw8bit", ckpt=path, resume=resume,
           on_step=(lambda s, l, mo, o: s + 1 == stop_at) if stop_at else None, info=inf, seed=5)
    return mm, inf
full, _ = run()
part, inf = run(stop_at=5, path=P("r.ckpt"))
check("max/on_step stop leaves a checkpoint", inf["stopped"] and inf["step"] == 5 and os.path.exists(P("r.ckpt")))
resumed, inf2 = run(resume=True, path=P("r.ckpt"))
check("resume is bit-exact (8-bit AdamW + router noise)", full.state_dict() == resumed.state_dict() and inf2["step"] == 12)

# ---- evaluate / validation inside fit / best checkpoint
m = make()
inf = {}
ml.fit(m, train, 20, 4, 16, log_every=0, val_data=val, val_every=10, best_path=P("best.tl"), info=inf)
check("validation runs inside fit", [s for s, _ in inf["val"]] == [10, 20] and os.path.exists(P("best.tl")))
check("evaluate is deterministic", ml.evaluate(m, val, 4, 16) == ml.evaluate(m, val, 4, 16))
check("peak memory reported", ml.peak_memory_mb() > 1)

# ---- C++ sampler
ml.manual_seed(0)
lg = ml.tensor([[0.0, 5.0, 1.0, 4.9], [3.0, 3.0, 0.0, 0.0]])
check("sample greedy (first max wins)", ml.sample_rows(lg, 0, 0, 0, [0.5, 0.5]) == [1, 0])
picks = [ml.sample_rows(lg, 1.0, 2, 0, [u / 100.0 + 0.001, 0.5])[0] for u in range(100)]
check("sample top_k=2 only picks the two best", set(picks) <= {1, 3} and len(set(picks)) == 2)
check("sample top_p keeps the nucleus", set(ml.sample_rows(lg, 1.0, 0, 0.5, [u / 100.0 + 0.001, 0.5])[0] for u in range(100)) == {1})
gm = ml.models.Llama(V, C=C, H=H, layers=1, max_T=T)
check("sample is reproducible via the seed", gm.generate([1, 2], 8, temperature=1.0, seed=3) == gm.generate([1, 2], 8, temperature=1.0, seed=3)
      and gm.generate([1, 2], 8, temperature=1.0, seed=3) != gm.generate([1, 2], 8, temperature=1.0, seed=4))

# ---- lazy KV cache
kv = ml.KVCache(2, 1024, 32)
check("kv cache starts empty", kv.nbytes() == 0)
k = ml.randn(2 * 4, 32); v = ml.randn(2 * 4, 32)
kv.append(k, v, 4)
small = kv.nbytes()
check("kv cache grows with use, not with max_len", 0 < small < 2 * 2 * 1024 * 32 * 4 / 4, "(%d bytes of %d)" % (small, 2 * 2 * 1024 * 32 * 4))
for _ in range(40):
    kv.append(ml.randn(2 * 8, 32), ml.randn(2 * 8, 32), 8)
check("kv cache keeps growing correctly", len(kv) == 324 and kv.nbytes() > small)

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
