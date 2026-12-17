"""Tests for Mixture of Experts."""
import ctypes as C, os, random, tempfile
import torchlet as ml

ok_all = True
def check(name, ok, info=""):
    global ok_all
    print("%-62s %s %s" % (name, "PASS" if ok else "FAIL", info)); ok_all &= bool(ok)

def flat(t):
    return t.reshape(t.numel()).tolist()

def load(t, values):
    ml._core._lib.mt_copy_in(t._h, (C.c_float * len(values))(*values))

def diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))

def gradcheck(name, moe, x, params, eps=1e-2, tol=2e-2):
    """Central differences with the routing held fixed (routing itself is not differentiable)."""
    ml.manual_seed(5)
    w = ml.rand(*x.shape, lo=0.3, hi=1.0)
    fixed = moe._route(moe.router(x), False)
    route = moe._route
    moe._route = lambda logits, train: fixed
    def value():
        y = moe(x)
        loss = (y * w).sum()
        aux = moe._aux
        return loss if aux is None else loss + aux
    for p in [x] + params:
        p.zero_grad()
    value().backward()
    worst = 0.0
    for p in [x] + params:
        g, base = flat(p.grad), flat(p)
        for i in random.sample(range(len(base)), min(12, len(base))):
            vals = []
            for d in (eps, -eps):
                v = list(base); v[i] += d; load(p, v)
                vals.append(value().item())
            load(p, base)
            num = (vals[0] - vals[1]) / (2 * eps)
            worst = max(worst, abs(num - g[i]) / max(1.0, abs(num)))
    moe._route = route
    check("grad " + name, worst < tol, "(err %.5f)" % worst)

random.seed(0); ml.manual_seed(0)
for router in ("softmax", "sigmoid"):
    for mlp, bias in (("swiglu", False), ("gelu", True)):
        for fused in (True, False):
            ml.manual_seed(1)
            m = ml.MoE(6, hidden=8, n_experts=3, top_k=2, mlp=mlp, bias=bias, router=router, fused=fused,
                       aux_weight=0.5, z_weight=0.1, balance_rate=0.0, n_shared=1)
            x = ml.rand(5, 6, lo=-1, hi=1, requires_grad=True)
            gradcheck("%s %s %s" % (router, mlp, "fused" if fused else "modules"), m, x, m.parameters())

# ---- fused path == module path, including capacity drops ----
for mlp, bias in (("swiglu", False), ("gelu", True)):
    ml.manual_seed(2)
    a = ml.MoE(16, n_experts=4, top_k=2, mlp=mlp, bias=bias, capacity_factor=0.7)
    b = ml.MoE(16, n_experts=4, top_k=2, mlp=mlp, bias=bias, capacity_factor=0.7, fused=False)
    b.load_state_dict(a.state_dict())
    xa, xb = ml.randn(20, 16, requires_grad=True), None
    xb = ml.tensor(xa.tolist(), True)
    ya, yb = a(xa), b(xb)
    (ya.sum() + a._aux).backward(); (yb.sum() + b._aux).backward()
    gd = max(diff(flat(p.grad), flat(q.grad)) for p, q in zip(a.parameters(), b.parameters()))
    check("%s: fused == modules (output, grads)" % mlp,
          diff(flat(ya), flat(yb)) < 1e-4 and gd < 1e-4 and diff(flat(xa.grad), flat(xb.grad)) < 1e-4,
          "(grad diff %.1e)" % gd)
    check("%s: capacity cap drops tokens" % mlp, a.dropped > 0 and a.dropped == b.dropped, "(%d dropped)" % a.dropped)

ml.manual_seed(2)
a = ml.MoE(8, n_experts=2, top_k=1)
n_before, keys = len(a.parameters()), sorted(a.state_dict())
a(ml.randn(4, 8))
check("stored balance loss is not a weight", len(a.parameters()) == n_before and sorted(a.state_dict()) == keys)

# ---- routing behaviour ----
m = ml.MoE(8, n_experts=4, top_k=1)
x = ml.randn(10, 8)
with ml.no_grad():
    y = m(x)
    ids = m.router(x).argmax(1)
    want = [flat(m.experts[e](x[i:i + 1])) for i, e in enumerate(ids)]
check("top-1: each token equals its chosen expert", diff(flat(y), [v for r in want for v in r]) < 1e-5)
check("no balance loss under no_grad", ml.aux_loss(m) is None)
m.train(False); m(x)
check("no balance loss in eval mode", ml.aux_loss(m) is None)
m.train(True); m.reset_usage(); m(x, [True] * 6 + [False] * 4)
check("padding left out of usage statistics", sum(m.usage) == 6)
check("3D input (B, T, C)", m(ml.randn(2, 3, 8)).shape == (2, 3, 8))
bad = 0
for kw in (dict(top_k=5, n_experts=4), dict(router="x"), dict(capacity_factor=0)):
    try:
        ml.MoE(8, **kw)
    except ValueError:
        bad += 1
check("bad options raise", bad == 3)

# ---- balance loss spreads the load; sigmoid bias does too ----
def skewed(router, **kw):
    """A router that sends most of 256 different tokens to expert 0."""
    ml.manual_seed(3)
    m = ml.MoE(8, n_experts=4, top_k=1, router=router, z_weight=0.0, **kw)
    W = ml.randn(8, 4).tolist()
    xs = ml.rand(256, 8, lo=-1, hi=1)
    load(m.router.W, [2.0 * W[i][j] for i in range(8) for j in range(4)])
    xs = xs + 0.6  # shared direction, so expert 0 can be favoured for most tokens
    load(m.router.W, [2.0 * W[i][j] + (1.0 if j == 0 else 0.0) for i in range(8) for j in range(4)])
    return m, xs

def busiest(m, xs):
    was = m.training
    m.train(False); m.reset_usage(); m(xs); m.train(was)
    return max(m.usage) / xs.shape[0]

m, xs = skewed("softmax", aux_weight=1.0)
before = busiest(m, xs)
opt = ml.Adam([m.router.W], lr=0.02)
for _ in range(200):
    opt.zero_grad(); m(xs); ml.aux_loss(m).backward(); opt.step()
after = busiest(m, xs)
check("aux loss balances the experts", before > 0.4 and after < 0.35, "(busiest %.2f -> %.2f)" % (before, after))
s, xs = skewed("sigmoid", aux_weight=0.0, balance_rate=0.002)
before = busiest(s, xs)
for _ in range(1000):
    s(xs)
after = busiest(s, xs)
check("sigmoid router bias balances the experts", before > 0.4 and after < 0.35 and "route_bias" in s.state_dict(),
      "(busiest %.2f -> %.2f)" % (before, after))

# ---- in a language model ----
text = [1, 2, 3, 4, 5, 6, 7, 8] * 12
def make(**kw):
    opts = dict(n_experts=4, top_k=2); opts.update(kw)
    return ml.Llama(9, C=32, H=4, layers=2, max_T=16, moe=opts)
ml.manual_seed(4)
m = make()
ls = ml.fit(m, text, steps=80, B=4, T=8, lr=0.01, log_every=0)
check("Llama-MoE trains", ls[-1] < ls[0] * 0.3, "%.3f -> %.3f" % (ls[0], ls[-1]))
out = m.generate([1, 2, 3], 10, temperature=0)
check("KV cache == recompute", out == m.generate([1, 2, 3], 10, temperature=0, use_cache=False), str(out))
check("batched generation", m.generate_batch([[1, 2, 3], [5]], 6, temperature=0)[1] == m.generate([5], 6, temperature=0))
u = ml.moe_usage(m)
check("moe_usage reports every layer", sorted(u) == ["blocks.0.moe", "blocks.1.moe"] and abs(sum(u["blocks.0.moe"]["share"]) - 1) < 1e-6)
ml.manual_seed(4)
g = ml.GPT(9, C=32, H=4, layers=1, max_T=16, moe=dict(n_experts=3, top_k=1, router="sigmoid", n_shared=1, noise=0.1, capacity_factor=1.5))
seqs = [[1, 2, 3, 4, 5, 6, 7, 8], [3, 4, 5], [6, 7, 8, 1, 2]]
ls = ml.fit(g, seqs, steps=80, B=3, T=8, lr=0.01, log_every=0, accum_steps=2)
check("GPT-MoE: shared + sigmoid + noise + capacity + padding", ls[-1] < ls[0] * 0.3, "%.3f -> %.3f" % (ls[0], ls[-1]))

tmp = tempfile.mkdtemp()
ml.save(m, os.path.join(tmp, "moe.tl")); m2 = make(); ml.load(m2, os.path.join(tmp, "moe.tl"))
check("save / load", m2.generate([1, 2, 3], 10, temperature=0) == out)

def loss(model, ids, B, T):
    with ml.no_grad():
        return ml.cross_entropy(model(ids[0], B, T), ids[1]).item()
random.seed(1); ex = ml.train.get_batch(text, 4, 8, random)
base = loss(m, ex, 4, 8)
for fmt in ("int8", "int4"):
    q = make(); q.load_state_dict(m.state_dict()); ml.quantize(q, fmt)
    check("quantize %s (router stays fp32)" % fmt, loss(q, ex, 4, 8) < base + 0.2 and type(q.blocks[0].moe.router) is ml.Linear,
          "%.4f vs %.4f, size %d%%" % (loss(q, ex, 4, 8), base, 100 * q.memory_bytes() / m.memory_bytes()))

ml.apply_lora(m2, r=4)
check("LoRA on MoE starts unchanged", abs(loss(m2, ex, 4, 8) - base) < 1e-5)
rev = [8, 7, 6, 5, 4, 3, 2, 1] * 12
nx = ml.train.get_batch(rev, 4, 8, random)
before = loss(m2, nx, 4, 8)
ml.fit(m2, rev, steps=120, B=4, T=8, lr=0.02, optimizer="adamw8bit", log_every=0)
check("LoRA + 8-bit AdamW on MoE learns", loss(m2, nx, 4, 8) < before * 0.3, "%.3f -> %.3f" % (before, loss(m2, nx, 4, 8)))
ml.merge_lora(m2)
check("merge LoRA on MoE", loss(m2, nx, 4, 8) < before * 0.3)

# ---- upcycling and merging ----
ml.manual_seed(6)
dense = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
ml.fit(dense, text, steps=60, B=4, T=8, lr=0.01, log_every=0)
d_loss = loss(dense, ex, 4, 8)
sd = dense.state_dict()
ml.upcycle_moe(dense, n_experts=4, top_k=2)
check("upcycle: same outputs as the dense model", abs(loss(dense, ex, 4, 8) - d_loss) < 1e-5)
check("upcycled state loads into a fresh MoE model", not make().load_state_dict(dense.state_dict())[0])
ml.freeze_experts(dense)
names = [n for n, _ in dense.named_parameters()]
check("freeze_experts keeps the router trainable", any("router" in n for n in names) and not any("experts" in n for n in names))
frozen = dense.state_dict()["blocks.0.moe.experts.0.up.W"]
ml.fit(dense, text, steps=10, B=2, T=8, lr=0.01, log_every=0)
check("frozen experts do not change", dense.state_dict()["blocks.0.moe.experts.0.up.W"] == frozen)
srcs = []
for seed in (7, 8):
    ml.manual_seed(seed); srcs.append(ml.Llama(9, C=32, H=4, layers=2, max_T=16))
main = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
ml.upcycle_moe(main, sources=srcs, top_k=1)
check("merge experts from separate models", main.blocks[1].moe.n_experts == 2 and
      main.state_dict()["blocks.1.moe.experts.1.up.W"] == srcs[1].state_dict()["blocks.1.up.W"])

# ---- threads do not change results ----
ml.manual_seed(9)
big = ml.MoE(64, n_experts=8, top_k=2)
x = ml.randn(256, 64, requires_grad=True)
res = []
for th in (1, 4):
    ml.set_num_threads(th); big.zero_grad(); x.zero_grad()
    y = big(x); (y.sum() + ml.aux_loss(big)).backward()
    res.append(flat(y)[:100] + flat(x.grad)[:100] + flat(big.experts[0].up.W.grad)[:100])
check("1 and 4 threads give the same numbers", diff(*res) < 1e-5)

print("ALL PASS" if ok_all else "SOME FAILED")
raise SystemExit(0 if ok_all else 1)
