"""Python-side tests for the torchlet package."""
import math, random, os, tempfile
import torchlet as ml

ok_all = True
def check(name, ok):
    global ok_all
    print("%-62s %s" % (name, "PASS" if ok else "FAIL")); ok_all &= bool(ok)

# ---- runtime config ----
c0 = ml.info()
ml.config(threads=3, cache_mb=4)
check("config(): threads/cache change at runtime", ml.get_num_threads() == 3 and ml.info()["threads"] == 3)
ml.set_num_threads(1); ml.set_gemm_kernel(1); ml.set_gemm_kernel(0)
check("set_gemm_kernel / set_num_threads", ml.get_gemm_kernel() == 0 and ml.get_num_threads() == 1)
ml.config(threads=2, cache_mb=16)

# ---- tensors / ops ----
a = ml.tensor([[1., 2.], [3., 4.]], True)
check("ones/full", ml.ones(2, 3).tolist() == [[1.0] * 3] * 2 and ml.full(2, value=2.5).tolist() == [2.5, 2.5])
x = ml.tensor([[1., 2., 3., 4.]]); g = ml.tensor([[1., 1., 1., 1.]])
r = ml.rms_norm(x, g).tolist()[0]; rms = math.sqrt((1 + 4 + 9 + 16) / 4 + 1e-6)
check("rms_norm value", all(abs(r[i] - (i + 1) / rms) < 1e-5 for i in range(4)))
W = ml.tensor([[1., 0., 2.], [0., 1., 1.]])  # (2,3)
check("linear_t == x @ W.T", ml.linear_t(ml.tensor([[1., 2., 3.]]), W).tolist() == [[7.0, 5.0]])
check("swiglu value", abs(ml.swiglu(ml.tensor([2.0]), ml.tensor([3.0])).item() - 2 / (1 + math.exp(-2)) * 3) < 1e-5)

# ---- cross entropy with ignore_index ----
lg = ml.tensor([[1., 2., 3.], [0., 0., 0.], [3., 2., 1.]], True)
l_all = ml.cross_entropy(lg, [2, 1, 0]).item()
l_ign = ml.cross_entropy(lg, [2, -100, 0]).item()
ref = lambda row, t: math.log(sum(math.exp(v) for v in row)) - row[t]
check("cross_entropy ignore_index", abs(l_all - (ref([1, 2, 3], 2) + ref([0, 0, 0], 1) + ref([3, 2, 1], 0)) / 3) < 1e-5
      and abs(l_ign - (ref([1, 2, 3], 2) + ref([3, 2, 1], 0)) / 2) < 1e-5)
try:
    ml.embedding(ml.randn(5, 3), [7]); bad = False
except RuntimeError:
    bad = True
check("embedding out-of-range id raises (no crash)", bad)

# ---- optimizers all learn a tiny regression ----
def fit_linear(make_opt, steps=200):
    random.seed(0); ml.manual_seed(0)
    X = ml.tensor([[random.uniform(-1, 1) for _ in range(3)] for _ in range(32)])
    wt = ml.tensor([[1.0], [-2.0], [0.5]])
    Y = X @ wt
    lin = ml.Linear(3, 1)
    opt = make_opt(lin.parameters())
    first = None
    for _ in range(steps):
        opt.zero_grad()
        d = lin(X) - Y
        loss = (d * d).mean(); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    return first, loss.item()
for name, mk in [("SGD+momentum", lambda p: ml.optim.SGD(p, lr=0.1, momentum=0.9)),
                 ("SGD nesterov", lambda p: ml.optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True)),
                 ("Adam", lambda p: ml.optim.Adam(p, lr=0.05)), ("AdamW", lambda p: ml.optim.AdamW(p, lr=0.05)),
                 ("Lion", lambda p: ml.optim.Lion(p, lr=0.01)), ("RMSprop", lambda p: ml.optim.RMSprop(p, lr=0.01)),
                 ("Adagrad", lambda p: ml.optim.Adagrad(p, lr=0.3))]:
    f, l = fit_linear(mk)
    check("optimizer %-13s loss %.3f -> %.5f" % (name, f, l), l < f * 0.02)
opt = ml.optim.AdamW(ml.Linear(2, 2).parameters(), lr=1e-3)
opt.lr = 5e-4; opt.set("beta2", 0.95)
try:
    opt.set("bogus", 1); bad = False
except KeyError:
    bad = True
check("opt.lr / set / get at runtime, bad key raises", opt.lr == 5e-4 and abs(opt.get("beta2") - 0.95) < 1e-12 and bad)

# ---- schedulers ----
def sched_vals(cls, n=60, **kw):
    o = ml.optim.SGD(ml.Linear(1, 1).parameters(), lr=1.0)
    s = cls(o, **kw); out = [o.lr]
    for _ in range(n): out.append(s.step())
    return out
v = sched_vals(ml.sched.Cosine, total=50, min_lr=0.1, warmup=10)
check("Cosine == train.cosine_lr (warmup, floor)", all(abs(v[i] - ml.cosine_lr(i, 50, 10, 1.0, 0.1)) < 1e-9 for i in range(50)))
check("Step / MultiStep / Exponential", abs(sched_vals(ml.sched.Step, step_size=10, gamma=0.5)[25] - 0.25) < 1e-9
      and abs(sched_vals(ml.sched.MultiStep, milestones=[5, 20], gamma=0.1)[30] - 0.01) < 1e-9
      and abs(sched_vals(ml.sched.Exponential, gamma=0.9)[10] - 0.9 ** 10) < 1e-9)
v = sched_vals(ml.sched.Linear, total=40, min_lr=0.2); check("Linear decay", abs(v[0] - 1) < 1e-9 and abs(v[20] - 0.6) < 1e-9 and abs(v[40] - 0.2) < 1e-9)
v = sched_vals(ml.sched.Polynomial, total=40, power=2.0, min_lr=0.0); check("Polynomial", abs(v[20] - 0.25) < 1e-9 and abs(v[40]) < 1e-9)
v = sched_vals(ml.sched.CosineRestarts, n=45, T0=10, T_mult=2, min_lr=0.0)
check("CosineRestarts (restart at 10, 30)", abs(v[10] - 1) < 1e-9 and abs(v[30] - 1) < 1e-9 and v[9] < 0.05 and v[29] < 0.02)
v = sched_vals(ml.sched.OneCycle, n=100, max_lr=1.0, total=100, pct_start=0.3)
check("OneCycle (peak at 30%, ends tiny)", abs(v[30] - 1.0) < 1e-6 and v[0] < 0.05 and v[100] < 1e-3 and max(v) <= 1.0 + 1e-9)
v = sched_vals(ml.sched.Lambda, fn=lambda t: 1 / (1 + t)); check("Lambda", abs(v[3] - 0.25) < 1e-9)
o = ml.optim.SGD(ml.Linear(1, 1).parameters(), lr=1.0); rp = ml.sched.ReduceOnPlateau(o, factor=0.5, patience=2)
for m in [1.0, 1.0, 1.0, 1.0, 1.0]: rp.step(m)
check("ReduceOnPlateau", abs(o.lr - 0.5) < 1e-9)

# ---- models: shapes, tying, KV cache == full recompute, padding ----
random.seed(1); ml.manual_seed(1)
V = 17
cfgs = {"GPT (classic)": lambda: ml.GPT(V, C=32, H=4, layers=2, max_T=24),
        "Llama (rms+swiglu+rope+tied)": lambda: ml.Llama(V, C=32, H=4, layers=2, max_T=24),
        "GPT rope untied swiglu": lambda: ml.GPT(V, C=32, H=2, layers=1, max_T=24, norm="rms", mlp="swiglu", pos="rope", tie_weights=False)}
for name, mk in cfgs.items():
    m = mk()
    prompt = [3, 1, 4, 1, 5]
    a = m.generate(prompt, 12, temperature=0, use_cache=True)
    b = m.generate(prompt, 12, temperature=0, use_cache=False)
    check("%s: KV-cache greedy == recompute" % name, a == b and len(a) == 17)
    long = m.generate(prompt, 40, temperature=0)  # exceeds max_T: sliding-window restart must not crash
    check("%s: generate past max_T" % name, len(long) == 45)
    # padding: loss over a padded batch == token-weighted mean of per-sequence losses
    seqs = [[1, 2, 3, 4, 5, 6, 7], [2, 3, 4], [5, 6, 7, 8, 9]]
    xs, ys, lens, B, T = ml.pad_batch(seqs)
    lp = ml.cross_entropy(m(xs, B, T, lens), ys).item()
    tot, cnt = 0.0, 0
    for s in seqs:
        n = len(s) - 1
        tot += ml.cross_entropy(m(s[:-1], 1, n), s[1:]).item() * n; cnt += n
    check("%s: padded batch loss == per-sequence (%.5f vs %.5f)" % (name, lp, tot / cnt), abs(lp - tot / cnt) < 1e-4)
m = ml.Llama(V, C=32, H=4, layers=2, max_T=24)
g = ml.GPT(V, C=32, H=4, layers=2, max_T=24, norm="rms", mlp="swiglu", pos="rope", bias=False, tie_weights=False)
check("weight tying: fewer parameters, one shared tensor", g.num_params() - m.num_params() == V * 32 and m.tok.W in m.parameters())

# ---- training: tiny model overfits; mixed-length training; all optimizers via fit ----
text = [1, 2, 3, 4, 5, 6, 7, 8] * 12
ml.manual_seed(3)
m = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
ls = ml.fit(m, text, steps=60, B=4, T=8, lr=0.01, warmup=5, log_every=0)
check("fit(Llama, AdamW+cosine): loss %.3f -> %.3f" % (ls[0], ls[-1]), ls[-1] < ls[0] * 0.5)
out = m.generate([1, 2, 3], 8, temperature=0)
check("Llama learned the cycle: %s" % out, out == [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3])
ml.manual_seed(4)
m2 = ml.GPT(9, C=32, H=4, layers=1, max_T=16)
seqs = [[1, 2, 3, 4, 5, 6, 7, 8], [3, 4, 5, 6, 7, 8, 1], [6, 7, 8, 1, 2, 3, 4, 5, 6], [8, 1, 2, 3]]
ls = ml.fit(m2, seqs, steps=80, B=4, T=8, lr=0.01, optimizer="adam", log_every=0)
check("fit(mixed-length sequences, padding): loss %.3f -> %.3f" % (ls[0], ls[-1]), ls[-1] < ls[0] * 0.5)

# ---- save / load ----
path = os.path.join(tempfile.mkdtemp(), "m.pkl")
ml.save(m, path); m3 = ml.Llama(9, C=32, H=4, layers=2, max_T=16); ml.load(m3, path)
check("save/load roundtrip", m3.generate([1, 2, 3], 8, temperature=0) == out)
check("clip_grad_norm returns the norm", ml.clip_grad_norm(m.parameters(), 1e9) >= 0.0)
print("ALL PASS" if ok_all else "SOME FAILED")
raise SystemExit(0 if ok_all else 1)
