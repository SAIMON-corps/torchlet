"""Tests for the v0.7 features."""
import math, os, random, tempfile
import torchlet as ml

ok_all = True
def check(name, ok, info=""):
    global ok_all
    print("%-62s %s %s" % (name, "PASS" if ok else "FAIL", info)); ok_all &= bool(ok)

def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False

def flat(t):
    return t.reshape(t.numel()).tolist()

def gradcheck(name, fn, inputs, eps=1e-2, tol=2e-2):
    """fn(*inputs) -> tensor. Compares autograd with central differences on a weighted sum."""
    ml.manual_seed(99)
    out = fn(*inputs)
    w = ml.rand(*out.shape, lo=0.3, hi=1.0)
    for x in inputs:
        x.zero_grad()
    (out * w).sum().backward()
    worst = 0.0
    for x in inputs:
        g = flat(x.grad)
        base = flat(x)
        for i in range(len(base)):
            vals = []
            for d in (eps, -eps):
                v = list(base); v[i] += d
                poke(x, v)
                with ml.no_grad():
                    vals.append(sum(a * b for a, b in zip(flat(fn(*inputs)), flat(w))))
            poke(x, base)
            num = (vals[0] - vals[1]) / (2 * eps)
            worst = max(worst, abs(num - g[i]) / max(1.0, abs(num)))
    check("grad " + name, worst < tol, "(err %.5f)" % worst)

def poke(t, values):
    t.load_values(values)

def _load_values(self, values):
    import ctypes as C
    ml._core._lib.mt_copy_in(self._h, (C.c_float * len(values))(*values))
ml.Tensor.load_values = _load_values

def rg(*shape, lo=-1.0, hi=1.0):
    return ml.rand(*shape, lo=lo, hi=hi, requires_grad=True)

ml.manual_seed(0)
x = ml.tensor([[0., 1., 2., 3.], [4., 5., 6., 7.], [8., 9., 10., 11.]])

# ---- cat / stack / split / slicing ----
check("cat dim0 / dim1", ml.cat([x[:1], x[2:]], 0).tolist() == [[0, 1, 2, 3], [8, 9, 10, 11]]
      and ml.cat([x[:, :1], x[:, 3:]], 1).tolist() == [[0, 3], [4, 7], [8, 11]])
check("stack", ml.stack([x[0], x[1]]).tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]] and ml.stack([x[0], x[1]], 1).shape == (4, 2))
check("slicing: int, negative, step, ellipsis, None, list",
      x[1].tolist() == [4, 5, 6, 7] and x[-1, -1].item() == 11 and x[:, ::2].tolist() == [[0, 2], [4, 6], [8, 10]]
      and x[..., 1].tolist() == [1, 5, 9] and x[None].shape == (1, 3, 4) and x[[2, 0]].tolist()[0] == [8, 9, 10, 11]
      and x[::-1, 0].tolist() == [8, 4, 0])
check("slicing errors", raises(lambda: x[5], IndexError) and raises(lambda: x[0, 0, 0], IndexError))
check("split / chunk", [t.shape for t in x.split(3, 1)] == [(3, 3), (3, 1)] and [t.shape for t in ml.split(x, [1, 2])] == [(1, 4), (2, 4)]
      and len(x.chunk(2, 1)) == 2 and len(list(x)) == 3)
check("cat shape mismatch raises", raises(lambda: ml.cat([x, ml.zeros(2, 2)], 0), RuntimeError))
gradcheck("cat", lambda a, b: ml.cat([a, b], 1), [rg(2, 3), rg(2, 2)])
gradcheck("stack + split", lambda a, b: ml.stack([a, b], 1).split(1, 2)[2], [rg(2, 3), rg(2, 3)])
gradcheck("slicing with repeats", lambda a: a[[0, 0, 1], 1:], [rg(3, 4)])

# ---- topk / argmax / no_grad ----
y = ml.tensor([[3., 1., 4., 1.], [5., 9., 2., 6.]])
v, i = y.topk(2)
check("topk largest", v.tolist() == [[4, 3], [9, 6]] and i == [[2, 0], [1, 3]])
v, i = ml.topk(y, 1, dim=0, largest=False)
check("topk smallest along dim 0", v.tolist() == [[3, 1, 2, 1]] and i == [[0, 0, 1, 0]])
check("argmax", ml.argmax(y) == 5 and y.argmax(1) == [2, 1] and y.argmax(0) == [1, 1, 0, 1])
gradcheck("topk values", lambda a: a.topk(2)[0], [ml.tensor([[.9, .1, .5, -.3], [-.8, .7, .2, .4]], True)])
a = rg(2, 2)
with ml.no_grad():
    with ml.no_grad():
        b = a * a
    c = a @ a
d = a * a
check("no_grad (nested), then grad on again", not b.requires_grad and not c.requires_grad and d.requires_grad and ml.is_grad_enabled())
check("no_grad as decorator", not ml.no_grad()(lambda: a * a)().requires_grad)

# ---- Conv2d, pooling, BatchNorm ----
img = ml.tensor([[[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]]])
w1 = ml.ones(1, 1, 2, 2)
check("conv2d value", ml.conv2d(img, w1, ml.zeros(1)).tolist() == [[[[12, 16], [24, 28]]]])
check("max/avg pool values", ml.max_pool2d(img, 2, 1).tolist() == [[[[5, 6], [8, 9]]]]
      and ml.avg_pool2d(img, 2, 1).tolist() == [[[[3, 4], [6, 7]]]])
gradcheck("conv2d (stride 2, pad 1)", lambda x, w, b: ml.conv2d(x, w, b, 2, 1), [rg(2, 2, 5, 4), rg(3, 2, 3, 3), rg(3)])
gradcheck("avg_pool2d", lambda x: ml.avg_pool2d(x, 2, 2, 1), [rg(2, 2, 4, 4)])
distinct = list(range(32)); random.seed(5); random.shuffle(distinct)
mp = ml.tensor(distinct, True).reshape(1, 2, 4, 4).detach().requires_grad_(True)
gradcheck("max_pool2d", lambda x: ml.max_pool2d(x, 2), [mp])
for training in (True, False):
    gradcheck("batchnorm training=%s" % training,
              lambda x, g, b: ml.batch_norm(x, g, b, ml.zeros(3), ml.ones(3), training), [rg(4, 3, 2), rg(3), rg(3)])
bn = ml.BatchNorm2d(3)
z = ml.randn(8, 3, 4, 4) * 2.0 + 5.0
out = bn(z)
check("batchnorm output normalized, running stats move",
      abs(out.mean().item()) < 1e-4 and abs((out * out).mean().item() - 1) < 1e-3 and bn.running_mean.mean().item() > 0.3)
check("buffers in state_dict but not parameters", "running_mean" in bn.state_dict() and len(bn.parameters()) == 2)

# CNN learns: which half of the image is bright
random.seed(0); ml.manual_seed(0)
def batch(n):
    xs, ys = [], []
    for _ in range(n):
        lab = random.randrange(2)
        xs.append([[[random.random() * .3 + (0.8 if (c >= 4) == lab else 0) for c in range(8)] for _ in range(8)]])
        ys.append(lab)
    return ml.tensor(xs), ys
cnn = ml.Sequential(ml.Conv2d(1, 4, 3, padding=1), ml.BatchNorm2d(4), ml.nn.ReLU(), ml.MaxPool2d(2), ml.Flatten(), ml.Linear(64, 2))
opt = ml.AdamW(cnn.parameters(), lr=0.01)
for _ in range(60):
    opt.zero_grad(); xs, ys = batch(16)
    ml.cross_entropy(cnn(xs), ys).backward(); opt.step()
cnn.eval(); xs, ys = batch(64)
with ml.no_grad():
    acc = sum(p == t for p, t in zip(cnn(xs).argmax(1), ys)) / 64
check("small CNN learns", acc > 0.95, "(acc %.2f)" % acc)

# ---- state_dict ----
m = ml.Llama(20, C=32, H=4, layers=2, max_T=24)
sd = m.state_dict()
check("state_dict names", "tok.W" in sd and "blocks.1.attn.q.W" in sd and "lnf.g" in sd and len(sd) == len(m.parameters()))
m2 = ml.Llama(20, C=32, H=4, layers=2, max_T=24)
m2.load_state_dict(sd)
check("load_state_dict", m2.state_dict() == sd)
check("strict mismatch raises", raises(lambda: ml.Llama(20, C=32, H=4, layers=1, max_T=24).load_state_dict(sd), KeyError))
check("shape mismatch raises", raises(lambda: ml.Llama(21, C=32, H=4, layers=2, max_T=24).load_state_dict(sd), ValueError))
tmp = tempfile.mkdtemp()
import pickle
class Evil:
    def __reduce__(self):
        return (os.system, ("echo hacked",))
open(os.path.join(tmp, "evil.tl"), "wb").write(pickle.dumps(Evil()))
check("loading a file that runs code is refused", raises(lambda: ml.load(m, os.path.join(tmp, "evil.tl")), pickle.UnpicklingError))
with open(os.path.join(tmp, "old.pkl"), "wb") as f:
    pickle.dump(m.state(), f)
ml.load(m2, os.path.join(tmp, "old.pkl"))
check("old v0.6 save files still load", m2.state_dict() == sd)

# ---- Dataset / DataLoader ----
ds = ml.TokenDataset(list(range(50)), T=8)
dl = ml.DataLoader(ds, batch_size=4, shuffle=True, collate_fn=ml.data.lm_collate)
bs = list(dl)
check("TokenDataset + DataLoader", len(ds) == 6 and len(dl) == 2 and bs[0][2:] == (4, 8) and bs[1][2:] == (2, 8)
      and all(b == a + 1 for a, b in zip(bs[0][0], bs[0][1])))
check("drop_last / default collate", list(ml.DataLoader(ml.ListDataset([1, 2, 3], [4, 5, 6]), 2, drop_last=True)) == [([1, 2], [4, 5])])

# ---- grouped-query attention ----
ml.manual_seed(2)
B, T, H, G, C = 2, 5, 4, 2, 16
q, k, v = rg(B * T, C), rg(B * T, G * 4), rg(B * T, G * 4)
def expand(t):  # repeat each kv head H/G times
    heads = t.split(4, 1)
    return ml.cat([heads[h // (H // G)] for h in range(H)], 1)
with ml.no_grad():
    r1 = flat(ml.flash_attention(q, k, v, B, H, T, T))
    r2 = flat(ml.flash_attention(q, expand(k), expand(v), B, H, T, T))
check("GQA == attention with repeated heads", max(abs(a - b) for a, b in zip(r1, r2)) < 1e-5)
gradcheck("grouped-query attention", lambda q, k, v: ml.flash_attention(q, k, v, 2, 4, 3, 3), [rg(6, 8), rg(6, 4), rg(6, 4)])
gq = ml.Llama(20, C=32, H=4, layers=2, max_T=24, n_kv_heads=2)
check("GQA model has fewer parameters", gq.num_params() < ml.Llama(20, C=32, H=4, layers=2, max_T=24).num_params())

# ---- batched generation ----
prompts = [[1, 2, 3, 4, 5, 6], [7], [8, 9, 10]]
for name, model in (("Llama", m), ("Llama GQA", gq), ("GPT learned pos", ml.GPT(20, C=32, H=4, layers=2, max_T=24))):
    single = [model.generate(p, 10, temperature=0, use_cache=False) for p in prompts]
    one = [model.generate(p, 10, temperature=0) for p in prompts]
    many = model.generate_batch(prompts, 10, temperature=0)
    check("%s: batched == one-by-one == no-cache" % name, many == single == one)
    long = model.generate_batch(prompts, 30, temperature=0)
    check("%s: batched past max_T" % name, [len(s) for s in long] == [36, 31, 33])

# ---- gradient accumulation ----
ml.manual_seed(4)
a1 = ml.Llama(20, C=32, H=4, layers=1, max_T=16); a2 = ml.Llama(20, C=32, H=4, layers=1, max_T=16)
a2.load_state_dict(a1.state_dict())
xs = [random.randrange(20) for _ in range(32)]; ys = [random.randrange(20) for _ in range(32)]
ml.cross_entropy(a1(xs, 4, 8), ys).backward()
for i in range(0, 32, 8):
    (ml.cross_entropy(a2(xs[i:i + 8], 1, 8), ys[i:i + 8]) * 0.25).backward()
diff = max(abs(u - w) for p, r in zip(a1.parameters(), a2.parameters()) for u, w in zip(flat(p.grad), flat(r.grad)))
check("4 accumulated micro-batches == one big batch", diff < 1e-5, "(max diff %.1e)" % diff)
text = [1, 2, 3, 4, 5, 6, 7, 8] * 12
ml.manual_seed(3)
ls = ml.fit(ml.Llama(9, C=32, H=4, layers=1, max_T=16), text, steps=60, B=2, T=8, lr=0.01, log_every=0, accum_steps=4)
check("fit(accum_steps=4) learns", ls[-1] < ls[0] * 0.5, "%.3f -> %.3f" % (ls[0], ls[-1]))

# ---- 8-bit optimizers ----
def train(cls, steps=150, **kw):
    ml.manual_seed(7); random.seed(7)
    model = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
    opt = cls(model.parameters(), lr=3e-3, **kw)
    for _ in range(steps):
        opt.zero_grad(); x_, y_ = ml.train.get_batch(text, 4, 8, random)
        loss = ml.cross_entropy(model(x_, 4, 8), y_); loss.backward(); opt.step()
    return loss.item(), opt
for full, small in ((ml.Adam, ml.Adam8bit), (ml.AdamW, ml.AdamW8bit)):
    l32, o32 = train(full); l8, o8 = train(small)
    s32, s8 = len(o32.state_dict()["data"]), len(o8.state_dict()["data"])
    check("%s learns like %s" % (small.__name__, full.__name__), l8 < 0.1, "(loss %.4f vs %.4f, state %d vs %d bytes)" % (l8, l32, s8, s32))
    check("%s state is under 30%% of fp32" % small.__name__, s8 < 0.3 * s32)

# ---- optimizer state save/load: resuming is exact ----
def make():
    ml.manual_seed(11)
    model = ml.Llama(9, C=32, H=4, layers=1, max_T=16)
    return model
def run(model, opt, sch, start, stop):
    for step in range(start, stop):
        rnd = random.Random(step)
        x_, y_ = ml.train.get_batch(text, 4, 8, rnd)
        opt.zero_grad(); ml.cross_entropy(model(x_, 4, 8), y_).backward(); opt.step(); sch.step()
for cls in (ml.SGD, ml.Adam, ml.AdamW, ml.Adam8bit, ml.AdamW8bit, ml.Lion, ml.RMSprop, ml.Adagrad):
    kw = {"momentum": 0.9} if cls is ml.SGD else {}
    m_a = make(); o_a = cls(m_a.parameters(), lr=1e-3, **kw); s_a = ml.sched.Cosine(o_a, total=20, warmup=4)
    run(m_a, o_a, s_a, 0, 12)
    m_b = make(); o_b = cls(m_b.parameters(), lr=1e-3, **kw); s_b = ml.sched.Cosine(o_b, total=20, warmup=4)
    run(m_b, o_b, s_b, 0, 6)
    path = os.path.join(tmp, "ck.tl")
    ml.save_checkpoint(path, m_b, o_b, s_b, step=6)
    m_c = make(); o_c = cls(m_c.parameters(), lr=0.5, **kw); s_c = ml.sched.Cosine(o_c, total=20, warmup=4)
    at = ml.load_checkpoint(path, m_c, o_c, s_c)["step"]
    run(m_c, o_c, s_c, at, 12)
    check("resume with %s is bit-exact" % cls.__name__, m_c.state_dict() == m_a.state_dict())
check("wrong optimizer type is refused", raises(lambda: ml.Lion(make().parameters()).load_state_dict(o_a.state_dict()), ValueError))

# ---- LoRA ----
ml.manual_seed(5); random.seed(5)
base = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
ml.fit(base, text, steps=60, B=4, T=8, lr=0.01, log_every=0)
x_, y_ = ml.train.get_batch(text, 4, 8, random)
def loss_of(model, xx, yy):
    with ml.no_grad():
        return ml.cross_entropy(model(xx, 4, 8), yy).item()
before = loss_of(base, x_, y_)
full_params = base.num_params()
ml.apply_lora(base, r=4)
check("apply_lora keeps output unchanged, trains only adapters",
      abs(loss_of(base, x_, y_) - before) < 1e-6 and base.num_params() < full_params // 2,
      "(%d of %d trainable)" % (base.num_params(), full_params))
frozen = {k: v for k, v in base.state_dict().items() if "lora_" not in k}
new_text = [8, 7, 6, 5, 4, 3, 2, 1] * 12
nx, ny = ml.train.get_batch(new_text, 4, 8, random)
l0 = loss_of(base, nx, ny)
ml.fit(base, new_text, steps=120, B=4, T=8, lr=0.02, optimizer="adamw8bit", log_every=0)
l1 = loss_of(base, nx, ny)
check("LoRA + AdamW8bit learns a new task", l1 < l0 * 0.2, "%.3f -> %.3f" % (l0, l1))
check("frozen weights untouched", all(base.state_dict()[k] == v for k, v in frozen.items()))
ml.save_lora(base, os.path.join(tmp, "lora.tl"))
ml.merge_lora(base)
check("merge_lora gives the same result and unfreezes", abs(loss_of(base, nx, ny) - l1) < 1e-4 and base.num_params() == full_params)
ml.manual_seed(5)
other = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
other.load_state_dict({k.replace(".base.", "."): v for k, v in frozen.items()})
ml.apply_lora(other, r=4); ml.load_lora(other, os.path.join(tmp, "lora.tl"))
check("save_lora / load_lora", abs(loss_of(other, nx, ny) - l1) < 1e-5)

# ---- quantization ----
ml.manual_seed(6); random.seed(6)
data = [random.randrange(32) for _ in range(40)] * 5
ref = ml.Llama(32, C=64, H=4, layers=2, max_T=32)
ml.fit(ref, data, steps=150, B=4, T=16, lr=5e-3, log_every=0)
ref_sd = ref.state_dict()
ex, ey = ml.train.get_batch(data, 4, 16, random)
def evaluate(model):
    with ml.no_grad():
        out = model(ex, 4, 16)
        return ml.cross_entropy(out, ey).item()
ref_loss, ref_bytes = evaluate(ref), ref.memory_bytes()
print("  fp32  loss %.4f  size %6d bytes" % (ref_loss, ref_bytes))
limits = {"fp16": (0.001, 1e-3), "fp8": (0.05, 0.05), "int8": (0.02, 0.01), "fp6": (0.3, 0.12), "int4": (0.3, 0.1)}
for fmt, (max_loss_gap, max_werr) in limits.items():
    qm = ml.Llama(32, C=64, H=4, layers=2, max_T=32); qm.load_state_dict(ref_sd)
    W = ref.blocks[0].down.W
    cols = [list(c) for c in zip(*W.tolist())]
    ml.quantize(qm, fmt)
    dec = qm.blocks[0].down.Wq.dense().tolist()
    werr = math.sqrt(sum((a - b) ** 2 for r, s in zip(cols, dec) for a, b in zip(r, s)) / sum(a * a for r in cols for a in r))
    l = evaluate(qm)
    check("%-5s loss and weight error within limits" % fmt, l - ref_loss < max_loss_gap and werr < max_werr,
          "loss %.4f  weight err %.4f%%  size %d (%.0f%%)" % (l, werr * 100, qm.memory_bytes(), 100 * qm.memory_bytes() / ref_bytes))
    path = os.path.join(tmp, "q.tl"); ml.save(qm, path)
    qm2 = ml.Llama(32, C=64, H=4, layers=2, max_T=32); ml.quantize(qm2, fmt); ml.load(qm2, path)
    check("%-5s save/load + KV cache == recompute" % fmt, evaluate(qm2) == l and
          qm2.generate(data[:5], 8, temperature=0) == qm2.generate(data[:5], 8, temperature=0, use_cache=False))

# decode matches the format exactly on representable values
for fmt, vals in (("fp16", [0.0, 1.0, -2.5, 0.0999755859375, 65504.0, 6.103515625e-05, 5.9604644775390625e-08]),
                  ("fp8", [0.0, 480.0, -224.0, 1.0, -1.125]), ("fp6", [0.0, 14.0, -7.0, 1.0, -1.25]),
                  ("int8", [127.0, -127.0, 5.0, 0.0])):
    qw = ml.quant.QuantWeight(ml.tensor([vals]), fmt)
    check("%s exact values survive" % fmt, qw.dense().tolist()[0] == vals) if fmt in ("fp16",) else \
        check("%s exact values survive" % fmt, max(abs(a - b) for a, b in zip(qw.dense().tolist()[0], vals)) < 1e-4)
# gradient flows through a quantized layer (LoRA on a quantized base)
lin = ml.Linear(40, 37); qlin = ml.quant.QLinear(lin, "int8")
gradcheck("through quantized linear", lambda x: qlin(x), [rg(3, 40)])
ml.manual_seed(5); random.seed(5)
qm = ml.Llama(9, C=32, H=4, layers=2, max_T=16)
ml.fit(qm, text, steps=60, B=4, T=8, lr=0.01, log_every=0)
ml.quantize(qm, "int4")
ml.apply_lora(qm, r=4)
l0 = loss_of(qm, nx, ny)
ml.fit(qm, new_text, steps=120, B=4, T=8, lr=0.02, log_every=0)
l1 = loss_of(qm, nx, ny)
check("QLoRA-style: LoRA on an int4 base learns a new task", l1 < l0 * 0.2, "%.3f -> %.3f" % (l0, l1))

# ---- threads do not change results ----
ml.manual_seed(8)
big = ml.Llama(64, C=128, H=4, layers=2, max_T=64)
bx = [random.randrange(64) for _ in range(256)]
res = []
for th in (1, 4):
    ml.set_num_threads(th); big.zero_grad()
    loss = ml.cross_entropy(big(bx, 4, 64), bx); loss.backward()
    res.append([loss.item()] + flat(big.tok.W.grad)[:200])
check("1 and 4 threads give the same numbers", max(abs(a - b) for a, b in zip(*res)) < 1e-4)

print("ALL PASS" if ok_all else "SOME FAILED")
raise SystemExit(0 if ok_all else 1)
