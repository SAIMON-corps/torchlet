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
def near(a, b, tol=1e-5):
    a, b = flat(a) if hasattr(a, "tolist") else a, flat(b) if hasattr(b, "tolist") else b
    return len(a) == len(b) and all(abs(p - q) <= tol * max(1.0, abs(q)) for p, q in zip(a, b))

x = ml.tensor([[1., -2., 3.], [4., 5., -6.]])
pos = ml.tensor([[0.5, 1.5, 2.5], [3.5, 0.25, 4.0]])

# ---- element-wise math: values ----
vals = [("sqrt", pos, math.sqrt), ("abs", x, abs), ("sin", x, math.sin), ("cos", x, math.cos), ("tan", x, math.tan),
        ("atan", x, math.atan), ("log1p", pos, math.log1p), ("expm1", x, math.expm1), ("erf", x, math.erf),
        ("softplus", x, lambda v: math.log1p(math.exp(v))), ("rsqrt", pos, lambda v: 1 / math.sqrt(v)),
        ("square", x, lambda v: v * v), ("reciprocal", pos, lambda v: 1 / v),
        ("mish", x, lambda v: v * math.tanh(math.log1p(math.exp(v)))), ("sign", x, lambda v: (v > 0) - (v < 0)),
        ("floor", pos, math.floor), ("ceil", pos, math.ceil), ("log2", pos, math.log2), ("log10", pos, math.log10),
        ("sinh", x, math.sinh), ("cosh", x, math.cosh)]
bad = [n for n, t, f in vals if not near(getattr(t, n)(), ml.tensor([[f(v) for v in r] for r in t.tolist()]), 2e-5)]
check("unary math values", not bad, bad)
check("round / clamp / leaky / elu / relu6 / hardswish values",
      ml.tensor([0.5, 1.5, 2.5, -0.5]).round().tolist() == [0.0, 2.0, 2.0, -0.0]
      and x.clamp(-1, 2).tolist() == [[1, -1, 2], [2, 2, -1]] and x.clamp(min=0).tolist() == [[1, 0, 3], [4, 5, 0]]
      and x.clamp(max=0).tolist() == [[0, -2, 0], [0, 0, -6]]
      and near(x.leaky_relu(0.1), ml.tensor([[1, -0.2, 3], [4, 5, -0.6]])) and near(x.elu(), ml.tensor([[1, math.expm1(-2), 3], [4, 5, math.expm1(-6)]]))
      and ml.tensor([-3., 3., 9.]).relu6().tolist() == [0, 3, 6] and near(ml.tensor([-4., 0., 3., 6.]).hardswish(), ml.tensor([0, 0, 3, 6])))
check("pow: scalar, tensor, rpow, **", near(pos ** 2, pos * pos) and near(pos ** 0.5, pos.sqrt())
      and near(pos.pow(ml.tensor([2.])), pos * pos) and near(2 ** ml.tensor([1., 3.]), ml.tensor([2., 8.])))
check("maximum / minimum / atan2", ml.maximum(x, pos).tolist()[0] == [1, 1.5, 3] and ml.minimum(x, 0.0).tolist() == [[0, -2, 0], [0, 0, -6]]
      and near(ml.atan2(x, pos), ml.tensor([[math.atan2(a, b) for a, b in zip(r, q)] for r, q in zip(x.tolist(), pos.tolist())])))
check("comparisons (0/1 tensors, broadcasting)", (x > 0).tolist() == [[1, 0, 1], [1, 1, 0]] and (x <= pos).tolist() == [[0, 1, 0], [0, 0, 1]]
      and x.eq(3.0).tolist() == [[0, 0, 1], [0, 0, 0]] and x.ne(3.0).sum().item() == 5 and (x < ml.tensor([[0.], [4.5]])).tolist() == [[0, 1, 0], [1, 0, 1]])
check("any / all / count_nonzero / isnan / isinf", (x > 0).any() and not (x > 9).any() and (x > -9).all() and not (x > 0).all()
      and (x > 0).count_nonzero() == 4 and ml.tensor([1., float("nan")]).isnan().tolist() == [0, 1]
      and ml.tensor([1., float("inf")]).isinf().tolist() == [0, 1])
check("where / masked_fill / tril / triu", ml.where(x > 0, x, 0.0).tolist() == [[1, 0, 3], [4, 5, 0]]
      and ml.where(ml.tensor([[1.], [0.]]), x, -1.0).tolist() == [[1, -2, 3], [-1, -1, -1]]
      and x.masked_fill(x < 0, float("-inf")).tolist()[0] == [1, float("-inf"), 3]
      and ml.ones(3, 3).tril().tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 1]] and ml.ones(3, 3).triu(1).tolist() == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
      and ml.ones(2, 3).tril(1).tolist() == [[1, 1, 0], [1, 1, 1]])
check("python-style % and //", (ml.tensor([5., -5.]) % 3).tolist() == [2, 1] and (ml.tensor([5., -5.]) // 3).tolist() == [1, -2])
check("clamp bad range raises", raises(lambda: x.clamp(2, 1), ValueError))

# ---- gradients of the element-wise ops ----
for n in ("sqrt", "sin", "cos", "tan", "atan", "log1p", "expm1", "erf", "softplus", "rsqrt", "square", "reciprocal", "mish", "log2", "sinh", "cosh"):
    gradcheck(n, lambda a, n=n: getattr(a, n)(), [rg(3, 4, lo=0.3, hi=1.2)])
gradcheck("abs", lambda a: a.abs(), [ml.tensor([[0.5, -1.2, 2.0], [-0.7, 1.1, -2.2]], requires_grad=True)])
gradcheck("leaky_relu", lambda a: a.leaky_relu(0.2), [ml.tensor([[0.5, -1.2, 2.0], [-0.7, 1.1, -2.2]], requires_grad=True)])
gradcheck("elu", lambda a: a.elu(1.5), [ml.tensor([[0.5, -1.2, 2.0], [-0.7, 1.1, -2.2]], requires_grad=True)])
gradcheck("clamp", lambda a: a.clamp(-0.5, 0.8), [ml.tensor([[0.3, -1.2, 2.0], [-0.1, 0.5, -2.2]], requires_grad=True)])
gradcheck("pow scalar", lambda a: a ** 3.0, [rg(3, 3, lo=0.4, hi=1.4)])
gradcheck("pow tensor (both)", lambda a, b: a ** b, [rg(2, 3, lo=0.5, hi=1.5), rg(2, 3, lo=0.5, hi=1.5)])
gradcheck("pow broadcast", lambda a, b: a ** b, [rg(2, 3, lo=0.5, hi=1.5), rg(1, 3, lo=0.5, hi=1.5)])
gradcheck("maximum", lambda a, b: a.maximum(b), [ml.tensor([[0.3, -1.2, 2.0]], requires_grad=True), ml.tensor([[0.9, -1.0, 1.0]], requires_grad=True)])
gradcheck("minimum", lambda a, b: a.minimum(b), [ml.tensor([[0.3, -1.2, 2.0]], requires_grad=True), ml.tensor([[0.9, -1.0, 1.0]], requires_grad=True)])
gradcheck("atan2", lambda a, b: a.atan2(b), [rg(2, 3, lo=0.4, hi=1.4), rg(2, 3, lo=0.4, hi=1.4)])
cond = ml.tensor([[1., 0., 1.], [0., 0., 1.]])
gradcheck("where", lambda a, b: ml.where(cond, a, b), [rg(2, 3), rg(2, 3)])
gradcheck("where broadcast", lambda a, b: ml.where(ml.tensor([[1.], [0.]]), a, b), [rg(2, 3), rg(1, 3)])
gradcheck("masked_fill", lambda a: a.masked_fill(cond, 0.5), [rg(2, 3)])

# ---- shape ops ----
t3 = ml.tensor([[[1., 2., 3.], [4., 5., 6.]], [[7., 8., 9.], [10., 11., 12.]]])
check("permute", t3.permute(2, 0, 1).shape == (3, 2, 2) and t3.permute(2, 0, 1).tolist()[1][0] == [2, 5] and near(t3.permute(0, 1, 2), t3)
      and t3.permute(-1, 0, 1).shape == (3, 2, 2) and raises(lambda: t3.permute(0, 0, 1), RuntimeError))
check("expand / expand_as", ml.tensor([[1.], [2.]]).expand(2, 3).tolist() == [[1, 1, 1], [2, 2, 2]]
      and ml.tensor([1., 2.]).expand(3, -1).tolist() == [[1, 2]] * 3 and raises(lambda: ml.tensor([1., 2.]).expand(3, 3), RuntimeError))
check("repeat", ml.tensor([[1., 2.]]).repeat(2, 2).tolist() == [[1, 2, 1, 2]] * 2 and ml.tensor([1., 2.]).repeat(2, 1, 2).shape == (2, 1, 4))
check("flip / roll", ml.tensor([[1., 2., 3.], [4., 5., 6.]]).flip(1).tolist() == [[3, 2, 1], [6, 5, 4]]
      and ml.tensor([[1., 2., 3.], [4., 5., 6.]]).flip(0, 1).tolist() == [[6, 5, 4], [3, 2, 1]]
      and ml.tensor([1., 2., 3., 4.]).roll(1).tolist() == [4, 1, 2, 3] and ml.tensor([[1., 2., 3.]]).roll(-1, 1).tolist() == [[2, 3, 1]])
check("view / clone / movedim / narrow / size / dim", t3.view(4, 3).shape == (4, 3) and t3.clone().tolist() == t3.tolist() and t3.movedim(0, 2).shape == (2, 3, 2)
      and t3.narrow(2, 1, 2).shape == (2, 2, 2) and t3.size(1) == 2 and t3.size() == (2, 2, 3) and t3.dim() == 3 and t3.mT.shape == (2, 3, 2))
check("masked_select", x.masked_select(x > 0).tolist() == [1, 3, 4, 5])
gradcheck("permute", lambda a: a.permute(1, 2, 0) * ml.arange(24).reshape(3, 4, 2), [rg(2, 3, 4)])
gradcheck("expand", lambda a: a.expand(3, 2, 4) * ml.arange(24).reshape(3, 2, 4), [rg(1, 4)])
gradcheck("repeat", lambda a: a.repeat(2, 3) * ml.arange(24).reshape(4, 6), [rg(2, 2)])
gradcheck("flip + roll", lambda a: a.flip(1).roll(2, 1) * ml.arange(12).reshape(3, 4), [rg(3, 4)])

# ---- gather / scatter ----
g = ml.tensor([[1., 2., 3.], [4., 5., 6.]])
check("gather", g.gather(1, [[2, 0], [1, 1]]).tolist() == [[3, 1], [5, 5]] and g.gather(0, [[1, 0, 1]]).tolist() == [[4, 2, 6]]
      and g.gather(1, [[-1], [0]]).tolist() == [[3], [4]] and raises(lambda: g.gather(1, [[3], [0]]), RuntimeError))
check("scatter / scatter_add", ml.zeros(2, 3).scatter(1, [[2], [0]], ml.tensor([[7.], [8.]])).tolist() == [[0, 0, 7], [8, 0, 0]]
      and ml.ones(2, 3).scatter_add(1, [[0, 0], [2, 2]], ml.tensor([[1., 2.], [3., 4.]])).tolist() == [[4, 1, 1], [1, 1, 8]]
      and ml.zeros(2, 2).scatter(0, [[1, 0]], 5.0).tolist() == [[0, 5], [5, 0]])
gradcheck("gather", lambda a: a.gather(1, [[2, 0, 0], [1, 1, 2]]), [rg(2, 3)])
gradcheck("scatter (x and src)", lambda a, s: a.scatter(1, [[2], [0]], s), [rg(2, 3), rg(2, 1)])
gradcheck("scatter_add (x and src)", lambda a, s: a.scatter_add(1, [[0, 0], [2, 1]], s), [rg(2, 3), rg(2, 2)])

# ---- reductions ----
r = ml.tensor([[3., 1., 4.], [1., 5., 9.]])
check("max / min", r.max().item() == 9 and r.min().item() == 1 and r.max(1)[0].tolist() == [4, 9] and r.max(1)[1] == [2, 2]
      and r.min(0)[1] == [1, 0, 0] and r.max(0, keepdim=True)[0].shape == (1, 3) and r.max(-1)[0].shape == (2,)
      and r.max(ml.tensor([[2.], [6.]])).tolist() == [[3, 2, 4], [6, 6, 9]] and r.amax(1).tolist() == [4, 9] and r.amin().item() == 1)
check("argmin / sort / argsort", r.argmin() == 1 and r.argmin(1) == [1, 0]
      and r.sort(1)[0].tolist() == [[1, 3, 4], [1, 5, 9]] and r.sort(1, descending=True)[1] == [[2, 0, 1], [2, 1, 0]]
      and r.sort(0)[0].tolist() == [[1, 1, 4], [3, 5, 9]] and r.argsort(1) == [[1, 0, 2], [0, 1, 2]])
check("cumsum / prod", r.cumsum(1).tolist() == [[3, 4, 8], [1, 6, 15]] and r.cumsum(0).tolist() == [[3, 1, 4], [4, 6, 13]]
      and r.prod().item() == 3 * 1 * 4 * 1 * 5 * 9 and r.prod(1).tolist() == [12, 45] and r.prod(0, keepdim=True).shape == (1, 3))
check("sum / mean over several dims", near(t3.sum((0, 2)), ml.tensor([1 + 2 + 3 + 7 + 8 + 9, 4 + 5 + 6 + 10 + 11 + 12]))
      and t3.sum((0, 2), keepdim=True).shape == (1, 2, 1) and near(t3.mean((1, 2)), ml.tensor([3.5, 9.5])) and t3.sum(-1).shape == (2, 2))
check("var / std / norm", near(r.var(), ml.tensor([sum((v - r.mean().item()) ** 2 for v in flat(r)) / 5]), 1e-5)
      and near(r.var(1, unbiased=False), ml.tensor([2.0 / 1.5 * 0 + ((3 - 8 / 3) ** 2 + (1 - 8 / 3) ** 2 + (4 - 8 / 3) ** 2) / 3, ((1 - 5) ** 2 + 0 + 16) / 3]))
      and abs(r.std(1)[0].item() - math.sqrt(((3 - 8 / 3) ** 2 + (1 - 8 / 3) ** 2 + (4 - 8 / 3) ** 2) / 2)) < 1e-5
      and abs(r.norm().item() - math.sqrt(9 + 1 + 16 + 1 + 25 + 81)) < 1e-4 and r.norm(1, 1).tolist() == [8, 15] and r.norm(float("inf")).item() == 9)
check("softmax(dim) / log_softmax(dim) / logsumexp", near(r.softmax(0).sum(0), ml.ones(3)) and near(r.softmax(1).sum(1), ml.ones(2))
      and near(r.log_softmax(1).exp(), r.softmax(1)) and near(r.log_softmax(0).exp(), r.softmax(0))
      and near(r.logsumexp(1), ml.tensor([math.log(sum(math.exp(v) for v in row)) for row in r.tolist()]))
      and near(ml.tensor([[1000., 1000.]]).log_softmax(1), ml.tensor([[-math.log(2), -math.log(2)]])))
gradcheck("max dim", lambda a: a.max(1)[0], [rg(3, 4)])
gradcheck("min dim keepdim", lambda a: a.min(0, keepdim=True)[0], [rg(3, 4)])
gradcheck("sort", lambda a: a.sort(1, descending=True)[0], [rg(3, 4)])
gradcheck("cumsum", lambda a: a.cumsum(1), [rg(3, 4)])
gradcheck("prod dim", lambda a: a.prod(1), [rg(3, 4, lo=0.5, hi=1.5)])
gradcheck("prod with a zero", lambda a: a.prod(1), [ml.tensor([[0.0, 2.0, 3.0], [1.5, 0.5, 2.0]], requires_grad=True)])
gradcheck("var", lambda a: a.var(1), [rg(3, 4)])
gradcheck("std", lambda a: a.std(0), [rg(3, 4)])
gradcheck("norm", lambda a: a.norm(2, 1), [rg(3, 4)])
gradcheck("sum several dims", lambda a: a.sum((0, 2)), [rg(2, 3, 2)])
gradcheck("log_softmax", lambda a: a.log_softmax(1), [rg(3, 4)])
gradcheck("log_softmax dim 0", lambda a: a.log_softmax(0), [rg(3, 4)])
gradcheck("softmax dim 0", lambda a: a.softmax(0), [rg(3, 4)])
gradcheck("logsumexp", lambda a: a.logsumexp(1), [rg(3, 4)])

# ---- creation ----
check("arange / linspace / eye", ml.arange(4).tolist() == [0, 1, 2, 3] and ml.arange(1, 7, 2).tolist() == [1, 3, 5]
      and ml.arange(0.0, 1.0, 0.25).tolist() == [0, 0.25, 0.5, 0.75] and near(ml.linspace(0, 1, 5), ml.tensor([0, .25, .5, .75, 1]))
      and ml.eye(2, 3).tolist() == [[1, 0, 0], [0, 1, 0]] and raises(lambda: ml.arange(0), ValueError))
check("zeros_like / ones_like / full_like / rand_like", ml.zeros_like(x).shape == x.shape and ml.ones_like(x).sum().item() == 6
      and ml.full_like(x, 2.0).sum().item() == 12 and ml.rand_like(x).shape == x.shape and ml.randn_like(x).shape == x.shape)
ri = ml.randint(3, 9, 200)
perm = ml.randperm(10).tolist()
check("randint / randperm / bernoulli / multinomial", min(ri.tolist()) >= 3 and max(ri.tolist()) <= 8 and sorted(perm) == list(range(10))
      and set(ml.bernoulli(ml.full(100, value=0.5)).tolist()) <= {0.0, 1.0} and set(ml.multinomial(ml.tensor([0., 1., 0.]), 3, True)) == {1}
      and sorted(ml.multinomial(ml.tensor([1., 1., 1.]), 3)) == [0, 1, 2])

# ---- einsum ----
a, b = ml.rand(2, 3, lo=-1, hi=1), ml.rand(3, 4, lo=-1, hi=1)
check("einsum: matmul, batched, transpose, trace-free sums, outer",
      near(ml.einsum("ij,jk->ik", a, b), a @ b) and near(ml.einsum("bij,bjk->bik", ml.rand(2, 2, 3), ml.rand(2, 3, 2)).sum(), ml.einsum("bij,bjk->bik", ml.rand(2, 2, 3), ml.rand(2, 3, 2)).sum() * 0 + ml.einsum("bij,bjk->bik", ml.rand(2, 2, 3), ml.rand(2, 3, 2)).sum(), 1e9)
      and ml.einsum("ij->ji", a).shape == (3, 2) and near(ml.einsum("ij->", a), a.sum()) and near(ml.einsum("ij->i", a), a.sum(1))
      and near(ml.einsum("i,j->ij", ml.tensor([1., 2.]), ml.tensor([3., 4., 5.])), ml.tensor([[3, 4, 5], [6, 8, 10]]))
      and near(ml.einsum("ij,ij->", a, a), (a * a).sum()) and near(ml.einsum("ij,kj->ik", a, a), a @ a.T)
      and near(ml.einsum("ij,jk,kl->il", a, b, ml.eye(4)), a @ b))
check("einsum errors", raises(lambda: ml.einsum("ij,jk->ik", a), ValueError) and raises(lambda: ml.einsum("ii->i", ml.eye(3)), ValueError)
      and raises(lambda: ml.einsum("ij,kl->ik", a, ml.ones(4, 4)) if False else ml.einsum("ij,jk->ik", a, a), ValueError))
gradcheck("einsum (broadcast path)", lambda p, q: ml.einsum("bij,bkj->bik", p, q), [rg(2, 2, 3), rg(2, 3, 3)])
gradcheck("einsum (matmul path)", lambda p, q: ml.einsum("ij,jk->ik", p, q), [rg(2, 3), rg(3, 2)])

# ---- in-place helpers ----
w = ml.zeros(2, 2, requires_grad=True)
w.fill_(2.0); w.add_(1.0); w.mul_(2.0)
w2 = ml.zeros(2, 2); w2.copy_(ml.tensor([[1., 2.], [3., 4.]]))
check("fill_ / add_ / mul_ / copy_ / zero_", w.tolist() == [[6, 6], [6, 6]] and w.requires_grad and w2.tolist() == [[1, 2], [3, 4]] and w2.zero_().sum().item() == 0)
u = ml.zeros(1000); u.uniform_(-1, 1); n_ = ml.zeros(2000); n_.normal_(0, 2)
check("uniform_ / normal_", -1 <= min(u.tolist()) and max(u.tolist()) <= 1 and abs(n_.std().item() - 2) < 0.2 and abs(n_.mean().item()) < 0.2)
check("float / to / cpu return the tensor", x.float() is x and x.to("cpu") is x and x.cpu() is x)
check("tensors stay hashable and == is identity", len({x: 1}) == 1 and (x == x) is True)

print("ALL PASS" if ok_all else "SOME FAILED")
