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
F = ml.nn.functional
def near(a, b, tol=1e-5):
    a = flat(a) if hasattr(a, "tolist") else a
    b = flat(b) if hasattr(b, "tolist") else b
    return len(a) == len(b) and all(abs(p - q) <= tol * max(1.0, abs(q)) for p, q in zip(a, b))
def T(v, rg=False): return ml.tensor(v, requires_grad=rg)

# ---- losses: values ----
p = T([[0.2, 0.9], [0.6, 0.4]]); y = T([[0., 1.], [1., 0.]])
check("mse / l1 / huber / smooth_l1 values",
      abs(F.mse_loss(p, y).item() - sum((a - b) ** 2 for a, b in zip(flat(p), flat(y))) / 4) < 1e-6
      and abs(F.l1_loss(p, y).item() - (0.2 + 0.1 + 0.4 + 0.4) / 4) < 1e-6
      and abs(F.huber_loss(T([0., 3.]), T([0., 0.]), delta=1.0).item() - (0 + 2.5) / 2) < 1e-6
      and abs(F.smooth_l1_loss(T([0., 3.]), T([0., 0.]), beta=1.0).item() - (0 + 2.5) / 2) < 1e-6
      and F.mse_loss(p, y, reduction="sum").item() > F.mse_loss(p, y).item() and F.l1_loss(p, y, reduction="none").shape == (2, 2))
check("bce / bce_with_logits agree", abs(F.binary_cross_entropy(p, y).item() - F.binary_cross_entropy_with_logits(p.log() - (1 - p).log(), y).item()) < 1e-5
      and abs(F.binary_cross_entropy(p, y).item() - -sum(math.log(a if b else 1 - a) for a, b in zip(flat(p), flat(y))) / 4) < 1e-5)
check("bce_with_logits stable for huge logits", abs(F.binary_cross_entropy_with_logits(T([100., -100.]), T([1., 0.])).item()) < 1e-6
      and abs(F.binary_cross_entropy_with_logits(T([100.]), T([0.])).item() - 100) < 1e-3)
check("bce_with_logits pos_weight", abs(F.binary_cross_entropy_with_logits(T([0.]), T([1.]), pos_weight=T([3.])).item() - 3 * math.log(2)) < 1e-5)
lg = T([[1., 2., 3.], [1., 0., -1.], [0., 0., 0.]])
tg = [2, 0, 1]
ce = [math.log(sum(math.exp(v) for v in row)) - row[t] for row, t in zip(lg.tolist(), tg)]
check("cross_entropy plain / ignore_index / sum / none", abs(ml.cross_entropy(lg, tg).item() - sum(ce) / 3) < 1e-5
      and abs(F.cross_entropy(lg, [2, -100, 1]).item() - (ce[0] + ce[2]) / 2) < 1e-5
      and abs(F.cross_entropy(lg, tg, reduction="sum").item() - sum(ce)) < 1e-5 and near(F.cross_entropy(lg, tg, reduction="none"), ce))
ls = 0.1
logp = [[v - math.log(sum(math.exp(w) for w in row)) for v in row] for row in lg.tolist()]
smooth = sum(-sum(r) / 3 for r in logp) / 3
check("cross_entropy label_smoothing", abs(F.cross_entropy(lg, tg, label_smoothing=ls).item() - ((1 - ls) * sum(ce) / 3 + ls * smooth)) < 1e-5)
check("cross_entropy class weights", abs(F.cross_entropy(lg, tg, weight=[1., 2., 3.]).item() - (3 * ce[0] + 1 * ce[1] + 2 * ce[2]) / (3 + 1 + 2)) < 1e-5)
soft = T([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
check("cross_entropy soft targets", abs(F.cross_entropy(lg, soft).item() - sum(ce) / 3) < 1e-5)
lg3 = ml.rand(2, 4, 3, lo=-1, hi=1)  # (N, C, d): classes on dim 1
t3 = [0, 1, 2, 3, 0, 1]
check("cross_entropy (N, C, d) layout", abs(F.cross_entropy(lg3, t3).item() - F.cross_entropy(lg3.movedim(1, -1).reshape(6, 4), t3).item()) < 1e-6)
check("nll_loss == cross_entropy on log_softmax", abs(F.nll_loss(lg.log_softmax(1), tg).item() - sum(ce) / 3) < 1e-5
      and raises(lambda: F.nll_loss(lg.log_softmax(1), [0, 1, 5]), ValueError))
pr = T([[0.1, 0.9], [0.5, 0.5]]); lq = T([[0.3, 0.7], [0.6, 0.4]]).log()
kl = sum(a * (math.log(a) - math.log(b)) for a, b in zip(flat(pr), flat(lq.exp())))
check("kl_div", abs(F.kl_div(lq, pr, reduction="sum").item() - kl) < 1e-5 and abs(F.kl_div(lq, pr, reduction="batchmean").item() - kl / 2) < 1e-5
      and abs(F.kl_div(lq, pr.log(), reduction="sum", log_target=True).item() - kl) < 1e-5 and F.kl_div(lq, T([[0., 1.], [1., 0.]]), reduction="sum").item() == F.kl_div(lq, T([[0., 1.], [1., 0.]]), reduction="sum").item())
check("one_hot / normalize / cosine_similarity / pad / glu",
      F.one_hot([2, 0], 3).tolist() == [[0, 0, 1], [1, 0, 0]] and near(F.normalize(T([[3., 4.]]), dim=1), T([[0.6, 0.8]]))
      and abs(F.cosine_similarity(T([[1., 0.]]), T([[1., 1.]])).item() - math.sqrt(0.5)) < 1e-6
      and F.pad(T([[1., 2.]]), (1, 2), value=9.0).tolist() == [[9, 1, 2, 9, 9]] and F.pad(T([[1., 2.]]), (0, 0, 1, 0)).tolist() == [[0, 0], [1, 2]]
      and F.pad(T([[1., 2., 3.]]), (-1, 0)).tolist() == [[2, 3]] and near(F.glu(T([[1., 2., 0., 0.]])), T([[0.5, 1.0]])))
check("linear (torch layout) / softmax / activations", near(F.linear(T([[1., 2.]]), T([[1., 0.], [0., 1.], [1., 1.]]), T([0., 0., 1.])), T([[1, 2, 4]]))
      and abs(F.softmax(T([[1., 2.]]), -1).sum().item() - 1) < 1e-6 and F.relu(T([-1., 2.])).tolist() == [0, 2] and F.sigmoid(T([0.])).item() == 0.5
      and abs(F.softsign(T([1.])).item() - 0.5) < 1e-6 and abs(F.selu(T([1.])).item() - 1.0507009873554805) < 1e-6)

# ---- losses: gradients ----
gradcheck("mse", lambda a, b: F.mse_loss(a, b), [rg(2, 3), rg(2, 3)])
gradcheck("huber", lambda a, b: F.huber_loss(a, b, delta=0.3), [rg(2, 3), rg(2, 3)])
gradcheck("smooth_l1", lambda a, b: F.smooth_l1_loss(a, b, beta=0.4), [rg(2, 3), rg(2, 3)])
gradcheck("bce", lambda a: F.binary_cross_entropy(a, y), [rg(2, 2, lo=0.2, hi=0.8)])
gradcheck("bce_with_logits", lambda a: F.binary_cross_entropy_with_logits(a, y, pos_weight=T([2.])), [rg(2, 2)])
gradcheck("cross_entropy label smoothing", lambda a: F.cross_entropy(a, tg, label_smoothing=0.2, weight=[1., 2., 3.]), [rg(3, 3)])
gradcheck("cross_entropy soft", lambda a: F.cross_entropy(a, soft, label_smoothing=0.1), [rg(3, 3)])
gradcheck("nll_loss", lambda a: F.nll_loss(a.log_softmax(1), [2, -100, 1]), [rg(3, 3)])
gradcheck("kl_div", lambda a: F.kl_div(a.log_softmax(1), pr), [rg(2, 2)])
gradcheck("cosine_similarity", lambda a, b: F.cosine_similarity(a, b), [rg(2, 3), rg(2, 3)])
gradcheck("pad / normalize", lambda a: F.normalize(F.pad(a, (1, 1))), [rg(2, 3)])
for name, cls, args in (("MSELoss", ml.nn.MSELoss, (rg(2, 2), y)), ("L1Loss", ml.nn.L1Loss, (rg(2, 2), y)),
                        ("HuberLoss", ml.nn.HuberLoss, (rg(2, 2), y)), ("BCEWithLogitsLoss", ml.nn.BCEWithLogitsLoss, (rg(2, 2), y))):
    check("module " + name, abs(cls()(*args).item() - getattr(F, {"MSELoss": "mse_loss", "L1Loss": "l1_loss", "HuberLoss": "huber_loss", "BCEWithLogitsLoss": "binary_cross_entropy_with_logits"}[name])(*args).item()) < 1e-7)
check("module CrossEntropyLoss / NLLLoss / KLDivLoss / BCELoss", abs(ml.nn.CrossEntropyLoss(label_smoothing=0.1)(lg, tg).item() - F.cross_entropy(lg, tg, label_smoothing=0.1).item()) < 1e-7
      and abs(ml.nn.NLLLoss()(lg.log_softmax(1), tg).item() - sum(ce) / 3) < 1e-5 and ml.nn.KLDivLoss(reduction="batchmean")(lq, pr).item() > 0
      and ml.nn.BCELoss()(p, y).item() > 0 and raises(lambda: ml.nn.MSELoss(bogus=1), TypeError))

# ---- activation modules / layers ----
v = T([[-2., -0.5, 0., 1., 7.]])
check("activation modules", near(ml.nn.Sigmoid()(v), v.sigmoid()) and near(ml.nn.LeakyReLU(0.2)(v), v.leaky_relu(0.2)) and near(ml.nn.ELU()(v), v.elu())
      and ml.nn.ReLU6()(v).tolist() == [[0, 0, 0, 1, 6]] and near(ml.nn.Softmax(-1)(v), v.softmax(-1)) and near(ml.nn.LogSoftmax(-1)(v), v.log_softmax(-1))
      and ml.nn.Hardtanh()(v).tolist() == [[-1, -0.5, 0, 1, 1]] and near(ml.nn.Mish()(v), v.mish()) and near(ml.nn.Softplus()(v), v.softplus())
      and ml.nn.Identity()(v) is v and near(ml.nn.PReLU(0.25)(v), T([[-0.5, -0.125, 0, 1, 7]])) and ml.nn.PReLU().num_params() == 1)
gn_in = ml.randn(4, 6, 5, 5)
gn = ml.nn.GroupNorm(3, 6)
out = gn(gn_in).reshape(4, 3, -1)
check("GroupNorm: zero mean / unit variance per group", all(abs(m) < 1e-4 for m in flat(out.mean(2))) and all(abs(s - 1) < 1e-2 for s in flat(out.var(2, unbiased=False)))
      and gn.num_params() == 12 and ml.nn.GroupNorm(2, 4, affine=False).num_params() == 0 and raises(lambda: ml.nn.GroupNorm(4, 6), ValueError))
inn = ml.nn.InstanceNorm2d(3)(ml.randn(2, 3, 4, 4) * 5 + 2).reshape(6, -1)
check("InstanceNorm", all(abs(m) < 1e-4 for m in flat(inn.mean(1))) and all(abs(s - 1) < 1e-2 for s in flat(inn.var(1, unbiased=False))))
gradcheck("GroupNorm", lambda a: ml.nn.GroupNorm(2, 4)(a), [rg(2, 4, 3)])
im = ml.arange(16).reshape(1, 1, 4, 4)
check("adaptive pooling / Upsample / interpolate", ml.nn.AdaptiveAvgPool2d(1)(im).tolist() == [[[[7.5]]]] and ml.nn.AdaptiveAvgPool2d((2, 2))(im).tolist() == [[[[2.5, 4.5], [10.5, 12.5]]]]
      and ml.nn.AdaptiveMaxPool2d(2)(im).tolist() == [[[[5, 7], [13, 15]]]] and ml.nn.AdaptiveAvgPool2d(3)(im).shape == (1, 1, 3, 3)
      and ml.nn.Upsample(scale_factor=2)(im).shape == (1, 1, 8, 8) and ml.nn.Upsample(scale_factor=2)(im).tolist()[0][0][1][:4] == [0, 0, 1, 1]
      and F.interpolate(ml.arange(3).reshape(1, 1, 3), size=6).tolist() == [[[0, 0, 1, 1, 2, 2]]])
gradcheck("adaptive avg pool + upsample", lambda a: ml.nn.Upsample(scale_factor=2)(ml.nn.AdaptiveAvgPool2d(2)(a)), [rg(1, 2, 4, 4)])

# ---- containers, hooks, module helpers ----
ml.manual_seed(3)
net = ml.nn.Sequential(ml.nn.Linear(3, 4), ml.nn.ReLU(), ml.nn.Linear(4, 2))
ml_ = ml.nn.ModuleList([ml.nn.Linear(2, 2), ml.nn.Linear(2, 2)])
class Wrap(ml.nn.Module):
    def __init__(self):
        self.blocks = ml.nn.ModuleList([ml.nn.Linear(2, 3), ml.nn.Linear(3, 2)])
        self.head = ml.nn.ModuleDict({"a": ml.nn.Linear(2, 1)})
    def forward(self, x):
        for b in self.blocks: x = b(x)
        return self.head["a"](x)
wr = Wrap()
check("ModuleList / ModuleDict hold parameters", len(ml_) == 2 and ml_[1] is ml_.layers[1] and len(list(ml_)) == 2 and ml_.num_params() == 12
      and len(wr.parameters()) == 6 and wr(ml.ones(4, 2)).shape == (4, 1) and set(n for n, _ in wr.named_parameters()) >= {"blocks.layers.0.W", "head.items_.a.W"})
seen = []
h1 = net.register_forward_hook(lambda m, i, o: seen.append(("post", o.shape)))
h2 = net.register_forward_pre_hook(lambda m, i: (i[0] * 0.0,))
out0 = net(ml.ones(5, 3))
check("forward hooks (pre changes input, post sees output)", seen == [("post", (5, 2))] and near(out0, net(ml.zeros(5, 3))))
h2.remove(); h1.remove(); seen.clear(); net(ml.ones(5, 3))
check("hook handle remove", seen == [])
h3 = net.register_forward_hook(lambda m, i, o: o * 0.0)
check("post hook can replace the output", net(ml.ones(2, 3)).abs().sum().item() == 0)
h3.remove()
names = []
net.apply(lambda m: names.append(type(m).__name__))
check("children / modules / apply / named_children", len(net.children()) == 3 and len(net.modules()) == 4 and names[-1] == "Sequential" and len(list(net.named_children())) == 3)
net.requires_grad_(False)
frozen = len(net.parameters()) == 0
net.requires_grad_(True)
check("requires_grad_ freezes and unfreezes", frozen and len(net.parameters()) == 4)
class Buf(ml.nn.Module):
    def __init__(self):
        self.lin = ml.nn.Linear(2, 2)
        self.register_buffer("stat", ml.zeros(2))
b_ = Buf()
check("register_buffer is state but not a parameter", len(b_.parameters()) == 2 and "stat" in b_.state_dict() and "stat" not in dict(b_.named_parameters()))
check("Parameter / float / to / cpu", ml.nn.Parameter(ml.zeros(2)).requires_grad and net.float() is net and net.to("cpu") is net)

# ---- init ----
I = ml.nn.init
w = ml.zeros(200, 100)
I.xavier_uniform_(w); a_ = math.sqrt(6 / 300)
check("xavier_uniform_", max(flat(w)) <= a_ + 1e-6 and min(flat(w)) >= -a_ - 1e-6 and abs(w.std().item() - a_ / math.sqrt(3)) < 0.01)
I.xavier_normal_(w)
check("xavier_normal_", abs(w.std().item() - math.sqrt(2 / 300)) < 0.005 and abs(w.mean().item()) < 0.005)
I.kaiming_normal_(w, nonlinearity="relu")  # torch layout (out=200, in=100): fan_in = 100
check("kaiming_normal_ fan_in", abs(w.std().item() - math.sqrt(2 / 100)) < 0.01)
I.kaiming_normal_(w, mode="fan_out", nonlinearity="relu")
check("kaiming_normal_ fan_out", abs(w.std().item() - math.sqrt(2 / 200)) < 0.01)
I.kaiming_normal_(w, nonlinearity="relu", linear=True)  # torchlet layout (in=200, out=100)
check("kaiming linear=True reads (in, out)", abs(w.std().item() - math.sqrt(2 / 200)) < 0.01)
I.kaiming_uniform_(w, a=math.sqrt(5))
check("kaiming_uniform_", abs(w.std().item() - math.sqrt(1 / 3) / math.sqrt(100)) < 0.005)
c4 = ml.zeros(8, 4, 3, 3); I.kaiming_normal_(c4, nonlinearity="relu")
check("conv fans include the kernel", abs(c4.std().item() - math.sqrt(2 / 36)) < 0.03)
I.constant_(w, 0.5); s1 = w.std().item() < 1e-6 and abs(w.mean().item() - 0.5) < 1e-6
I.zeros_(w); I.ones_(w)
check("constant_ / zeros_ / ones_", s1 and w.mean().item() == 1.0)
e = ml.zeros(3, 3); I.eye_(e)
check("eye_", e.tolist() == ml.eye(3).tolist())
I.normal_(w, 2.0, 0.5); I.uniform_(w, -1, 1)
check("normal_ / uniform_", min(flat(w)) >= -1 and max(flat(w)) <= 1)
t_ = ml.zeros(500); I.trunc_normal_(t_, 0, 1, -1, 1)
check("trunc_normal_ stays in range", min(t_.tolist()) >= -1 and max(t_.tolist()) <= 1)
o_ = ml.zeros(5, 8); I.orthogonal_(o_)
oo = (o_ @ o_.T).tolist()
check("orthogonal_ rows are orthonormal", all(abs(oo[i][j] - (1 if i == j else 0)) < 1e-4 for i in range(5) for j in range(5)))
check("init: gain values / errors", abs(I.calculate_gain("relu") - math.sqrt(2)) < 1e-9 and I.calculate_gain("tanh") == 5 / 3 and raises(lambda: I.xavier_uniform_(ml.zeros(3)), ValueError))

# ---- recurrent layers ----
for cls in (ml.nn.RNN, ml.nn.GRU, ml.nn.LSTM):
    m = cls(3, 4, num_layers=2)
    seq = ml.rand(5, 2, 3, lo=-1, hi=1)
    out, st = m(seq)
    hn = st[0] if cls is ml.nn.LSTM else st
    mb = cls(3, 4, batch_first=True)
    ob, _ = mb(ml.rand(2, 5, 3))
    check("%s shapes (seq-first, batch-first, 2 layers)" % cls.__name__, out.shape == (5, 2, 4) and hn.shape == (2, 2, 4) and ob.shape == (2, 5, 4))
    small = cls(2, 3)
    gradcheck(cls.__name__ + " input", lambda a: small(a)[0], [rg(3, 2, 2)])
    one = cls(3, 4)
    full_out, _ = one(seq)
    part_out, part_state = one(seq[:3])
    cont, _ = one(seq[3:], part_state)
    check("%s: running in two parts with the state == one run" % cls.__name__, near(cont, full_out[3:], 1e-4))
check("recurrent layers: parameters", len(ml.nn.LSTM(3, 4, 2).parameters()) == 8 and ml.nn.GRU(3, 4).num_params() == 3 * 4 * 3 + 3 * 4 * 4 + 2 * 12
      and raises(lambda: ml.nn.LSTM(3, 4, bidirectional=True), NotImplementedError))
# a GRU / LSTM learns "output the first input of the sequence"
def learn_first(cls):
    ml.manual_seed(5)
    m = cls(1, 8); head = ml.nn.Linear(8, 1)
    opt = ml.optim.Adam(m.parameters() + head.parameters(), lr=0.02)
    last = 9.0
    for step in range(150):
        xs = ml.rand(4, 16, 1, lo=-1, hi=1)
        out, _ = m(xs)
        loss = ml.nn.functional.mse_loss(head(out[-1]), xs[0])
        opt.zero_grad(); loss.backward(); opt.step()
        last = loss.item()
    return last
l_gru, l_lstm = learn_first(ml.nn.GRU), learn_first(ml.nn.LSTM)
check("GRU / LSTM learn to remember the first input", l_gru < 0.05 and l_lstm < 0.05, "gru %.4f lstm %.4f" % (l_gru, l_lstm))

# ---- attention / transformer ----
ml.manual_seed(7)
mha = ml.nn.MultiheadAttention(8, 2, batch_first=True)
xa = ml.rand(2, 5, 8, lo=-1, hi=1)
o1, w1 = mha(xa, need_weights=True, is_causal=True)
xb = xa.clone(); xb_l = xb.tolist(); xb_l[0][4] = [0.7] * 8
o2, _ = mha(ml.tensor(xb_l), is_causal=True)
check("MultiheadAttention shapes / weights sum to 1", o1.shape == (2, 5, 8) and w1.shape == (2, 5, 5) and near(w1.sum(-1), ml.ones(2, 5), 1e-4))
check("causal mask: earlier outputs ignore later tokens", near(o1[0][:4], o2[0][:4], 1e-5) and not near(o1[0][4], o2[0][4], 1e-3))
kp = ml.tensor([[0., 0., 0., 1., 1.], [0., 0., 0., 0., 0.]])
o3, w3 = mha(xa, key_padding_mask=kp, need_weights=True)
check("key_padding_mask blocks padded keys", w3[0][:, 3:].abs().sum().item() < 1e-6 and near(w3.sum(-1), ml.ones(2, 5), 1e-4))
am = ml.triu(ml.ones(5, 5), 1)
o4, _ = mha(xa, attn_mask=am)
check("bool-style attn_mask == is_causal", near(o4, o1, 1e-5))
mc = ml.nn.MultiheadAttention(8, 2, batch_first=True)
oc, wc = mc(ml.rand(2, 3, 8), ml.rand(2, 6, 8), need_weights=True)
check("cross attention (different lengths)", oc.shape == (2, 3, 8) and wc.shape == (2, 3, 6))
tf = ml.nn.MultiheadAttention(8, 2)  # (T, B, E)
check("seq-first layout", tf(ml.rand(5, 2, 8))[0].shape == (5, 2, 8))
mha_small = ml.nn.MultiheadAttention(4, 2, batch_first=True)
gradcheck("MultiheadAttention", lambda a: mha_small(a, is_causal=True)[0], [rg(1, 3, 4)] )
q_, k_, v_ = ml.rand(2, 2, 3, 4), ml.rand(2, 2, 5, 4), ml.rand(2, 2, 5, 4)
sd = F.scaled_dot_product_attention(q_, k_, v_)
ref = ((q_.reshape(4, 3, 4) @ k_.reshape(4, 5, 4).permute(0, 2, 1)) * 0.5).softmax(-1) @ v_.reshape(4, 5, 4)
check("scaled_dot_product_attention (4-D, causal, mask)", near(sd.reshape(4, 3, 4), ref, 1e-5) and sd.shape == (2, 2, 3, 4)
      and F.scaled_dot_product_attention(q_, q_, q_, is_causal=True).shape == (2, 2, 3, 4)
      and near(F.scaled_dot_product_attention(q_, k_, v_, attn_mask=ml.ones(3, 5)), sd, 1e-5))
enc = ml.nn.TransformerEncoder(ml.nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True), 2)
check("TransformerEncoder: shape and parameters", enc(ml.rand(2, 5, 8)).shape == (2, 5, 8) and len(enc.layers) == 2 and enc.layers[0].attn is not enc.layers[1].attn)
for nf in (False, True):
    ml.manual_seed(2)
    e2 = ml.nn.TransformerEncoder(ml.nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, norm_first=nf, batch_first=True, activation="gelu"), 1)
    head = ml.nn.Linear(8, 1)
    opt = ml.optim.AdamW(e2.parameters() + head.parameters(), lr=0.01)
    xs = ml.rand(8, 4, 8, lo=-1, hi=1)
    target = xs.sum(2).mean(1).reshape(8, 1)
    first = last = None
    for step in range(80):
        loss = F.mse_loss(head(e2(xs).mean(1)), target)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else loss.item(); last = loss.item()
    check("TransformerEncoder trains (norm_first=%s)" % nf, last < first * 0.3, "%.3f -> %.3f" % (first, last))
# padding mask in a transformer layer
tl = ml.nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True)
base = ml.rand(1, 4, 8); alt = base.tolist(); alt[0][3] = [5.0] * 8
pm = ml.tensor([[0., 0., 0., 1.]])
check("src_key_padding_mask hides padded tokens", near(tl(base, src_key_padding_mask=pm)[0][:3], tl(ml.tensor(alt), src_key_padding_mask=pm)[0][:3], 1e-4))

# ---- optimizer parameter groups ----
ml.manual_seed(1)
body, head = ml.nn.Linear(2, 2), ml.nn.Linear(2, 1)
opt = ml.optim.AdamW([{"params": body.parameters(), "lr": 0.01}, {"params": head.parameters(), "lr": 0.1, "weight_decay": 0.0}], lr=0.001)
check("param groups: per-group lr / weight_decay", opt.groups[0].lr == 0.01 and opt.groups[1].lr == 0.1 and opt.groups[1].get("weight_decay") == 0.0
      and opt.groups[0].get("weight_decay") == 0.01 and len(opt.params) == 4)
before = (flat(body.W)[:], flat(head.W)[:])
loss = ((head(body(ml.ones(3, 2)))) ** 2).mean()
opt.zero_grad(); loss.backward(); opt.step()
db = max(abs(a - b) for a, b in zip(flat(body.W), before[0])); dh = max(abs(a - b) for a, b in zip(flat(head.W), before[1]))
check("param groups: the group with the bigger lr moves more", dh > db * 5, "%.4f vs %.4f" % (dh, db))
sc = ml.sched.Cosine(opt, total=100, warmup=0)
for _ in range(50): sc.step()
check("scheduler keeps the group ratios", abs(opt.groups[1].lr / opt.groups[0].lr - 10) < 1e-3 and abs(opt.lr - 0.005) < 1e-4)
sd_ = opt.state_dict(); opt2 = ml.optim.AdamW([{"params": body.parameters(), "lr": 0.01}, {"params": head.parameters(), "lr": 0.1}], lr=0.001)
opt2.load_state_dict(sd_)
check("param groups: optimizer state save / load", opt2.get("beta1") == 0.9 and raises(lambda: ml.optim.SGD(body.parameters(), lr=0.1).load_state_dict(sd_), (ValueError, KeyError)))
sgd = ml.optim.SGD([{"params": body.parameters()}, {"params": head.parameters(), "lr": 0.5}], lr=0.1, momentum=0.9)
check("param groups with SGD", sgd.groups[1].lr == 0.5 and sgd.groups[0].lr == 0.1 and sgd.groups[0].get("momentum") == 0.9)

print("ALL PASS" if ok_all else "SOME FAILED")
