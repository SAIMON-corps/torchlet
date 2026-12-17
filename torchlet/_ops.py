"""More tensor operations: math, comparisons, where, permute / expand / repeat, gather / scatter, max / min /
sort, cumsum / prod / var / std / norm, log_softmax, creation helpers, einsum and in-place helpers.
Everything here works with autograd unless noted. Tensors are always fp32; comparisons return 0.0 / 1.0 tensors
(use them with where / masked_fill, or multiply them in)."""
import ctypes as C
import math
from . import _core as K
from ._core import Tensor, _lib, _sig, _err, _ints, _nest, _w, _vp, _i, _f, _pi, tensor, zeros, ones, full, randn, rand, cat, stack

_sig("mt_unary", _vp, _vp, _i, _f, _f)
_sig("mt_binary", _vp, _vp, _vp, _i)
_sig("mt_where", _vp, _vp, _vp, _vp)
_sig("mt_permute", _vp, _vp, _pi, _i)
_sig("mt_expand", _vp, _vp, _pi, _i)
_sig("mt_tri_mask", _vp, _i, _i, _i, _i)
_sig("mt_gather", _vp, _vp, _i, _vp)
_sig("mt_scatter", _vp, _vp, _i, _vp, _vp, _i)
_sig("mt_extreme", _vp, _vp, _i, _i, _pi)
_sig("mt_argsort", _i, _vp, _i, _i, _pi)
_sig("mt_cumsum", _vp, _vp, _i)
_sig("mt_prod_dim", _vp, _vp, _i)
_sig("mt_log_softmax", _vp, _vp)

_INF = float("inf")
_U = dict(sqrt=0, abs=1, sin=2, cos=3, sign=4, floor=5, ceil=6, round=7, log1p=8, expm1=9, erf=10, softplus=11,
          leaky=12, elu=13, clamp=14, pow=15, rsqrt=16, square=17, recip=18, mish=19, tan=20, atan=21, isnan=22, isinf=23)
_B = dict(maximum=0, minimum=1, pow=2, lt=3, le=4, gt=5, ge=6, eq=7, ne=8, atan2=9)


def _un(x, op, p1=0.0, p2=0.0):
    return Tensor(_lib.mt_unary(x._h, _U[op], p1, p2))


def _bi(a, b, op):
    a, b = _w(a), _w(b)
    return Tensor(_lib.mt_binary(a._h, b._h, _B[op]))


def _norm_dim(dim, nd):
    if dim < -nd or dim >= nd:
        raise IndexError("dim %d out of range for a %d-d tensor" % (dim, nd))
    return dim + nd if dim < 0 else dim


# ------------------------------------------------------------------ element-wise math
def _make_unary(op):
    def f(self):
        return _un(self, op)
    f.__name__ = op
    return f


for _n in ("sqrt", "abs", "sin", "cos", "tan", "atan", "sign", "floor", "ceil", "round", "log1p", "expm1", "erf",
           "softplus", "rsqrt", "square", "mish"):
    setattr(Tensor, _n, _make_unary(_n))
Tensor.reciprocal = lambda self: _un(self, "recip")
Tensor.__abs__ = lambda self: _un(self, "abs")
Tensor.leaky_relu = lambda self, negative_slope=0.01: _un(self, "leaky", float(negative_slope))
Tensor.elu = lambda self, alpha=1.0: _un(self, "elu", float(alpha))
Tensor.log2 = lambda self: self.log() * (1.0 / math.log(2.0))
Tensor.log10 = lambda self: self.log() * (1.0 / math.log(10.0))
Tensor.relu6 = lambda self: self.clamp(0.0, 6.0)
Tensor.hardtanh = lambda self, min_val=-1.0, max_val=1.0: self.clamp(min_val, max_val)
Tensor.hardsigmoid = lambda self: (self * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0)
Tensor.hardswish = lambda self: self * self.hardsigmoid()
Tensor.sinh = lambda self: (self.exp() - (-self).exp()) * 0.5
Tensor.cosh = lambda self: (self.exp() + (-self).exp()) * 0.5


def _clamp(self, min=None, max=None):
    lo = -_INF if min is None else float(min)
    hi = _INF if max is None else float(max)
    if lo > hi:
        raise ValueError("clamp: min is larger than max")
    return _un(self, "clamp", lo, hi)


Tensor.clamp = _clamp
Tensor.clip = _clamp


def _pow(self, p):
    if isinstance(p, Tensor):
        return _bi(self, p, "pow")
    return _un(self, "pow", float(p))


Tensor.pow = _pow
Tensor.__pow__ = _pow
Tensor.__rpow__ = lambda self, base: _bi(_w(base), self, "pow")
Tensor.maximum = lambda self, o: _bi(self, o, "maximum")
Tensor.minimum = lambda self, o: _bi(self, o, "minimum")
Tensor.atan2 = lambda self, o: _bi(self, o, "atan2")
for _n in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Tensor, _n, (lambda n: lambda self, o: _bi(self, o, n))(_n))
# == is left alone on purpose (tensors stay hashable and `t in list` keeps working): use .eq() / .ne()
Tensor.__lt__ = lambda self, o: _bi(self, o, "lt")
Tensor.__le__ = lambda self, o: _bi(self, o, "le")
Tensor.__gt__ = lambda self, o: _bi(self, o, "gt")
Tensor.__ge__ = lambda self, o: _bi(self, o, "ge")
Tensor.isnan = lambda self: _un(self, "isnan")
Tensor.isinf = lambda self: _un(self, "isinf")
Tensor.isfinite = lambda self: 1.0 - self.isnan() - self.isinf()
Tensor.nan_to_num = lambda self, nan=0.0, posinf=3.4e38, neginf=-3.4e38: where(
    self.isnan(), nan, where(self.isinf() * (self > 0), posinf, where(self.isinf() * (self < 0), neginf, self)))
Tensor.__mod__ = lambda self, o: self - (self / o).floor() * o  # python-style remainder
Tensor.__floordiv__ = lambda self, o: (self / o).floor()


def where(cond, a, b):
    """Element-wise: a where cond is non-zero, else b. a and b may be numbers. Broadcasts."""
    cond, a, b = _w(cond), _w(a), _w(b)
    return Tensor(_lib.mt_where(cond._h, a._h, b._h))


Tensor.masked_fill = lambda self, mask, value: where(mask, value, self)
Tensor.where = lambda self, cond, other: where(cond, self, other)
Tensor.any = lambda self: bool(self.ne(0.0).sum().item() > 0)
Tensor.all = lambda self: bool(self.ne(0.0).sum().item() == self.numel())
Tensor.count_nonzero = lambda self: int(self.ne(0.0).sum().item())


def _mask(n, m, diag, upper):
    return Tensor(_lib.mt_tri_mask(n, m, diag, int(upper)))


def tril(x, diagonal=0):
    return where(_mask(x.shape[-2], x.shape[-1], diagonal, False), x, 0.0)


def triu(x, diagonal=0):
    return where(_mask(x.shape[-2], x.shape[-1], diagonal, True), x, 0.0)


Tensor.tril = tril
Tensor.triu = triu


# ------------------------------------------------------------------ shape
def _dims_args(a):
    return list(a[0]) if len(a) == 1 and isinstance(a[0], (list, tuple)) else list(a)


def permute(self, *dims):
    arr, n = _ints(_dims_args(dims))
    return Tensor(_lib.mt_permute(self._h, arr, n))


def expand(self, *shape):
    arr, n = _ints(_dims_args(shape))
    return Tensor(_lib.mt_expand(self._h, arr, n))


def repeat(self, *reps):
    reps = _dims_args(reps)
    x = self
    while x.ndim < len(reps):
        x = x.unsqueeze(0)
    if len(reps) < x.ndim:
        reps = [1] * (x.ndim - len(reps)) + reps
    for d, r in enumerate(reps):
        if r == 0:
            raise ValueError("repeat: zero repeats are not supported")
        if r > 1:
            x = cat([x] * r, d)
    return x


def flip(self, *dims):
    dims = _dims_args(dims) or list(range(self.ndim))
    x = self
    for d in dims:
        d = _norm_dim(d, self.ndim)
        x = x.index_select(d, list(range(self.shape[d] - 1, -1, -1)))
    return x


def roll(self, shifts, dims=None):
    if dims is None:
        return self.reshape(self.numel()).roll(shifts, 0).reshape(self.shape)
    shifts = shifts if isinstance(shifts, (list, tuple)) else [shifts]
    dims = dims if isinstance(dims, (list, tuple)) else [dims]
    x = self
    for s, d in zip(shifts, dims):
        d = _norm_dim(d, self.ndim)
        n = self.shape[d]
        s %= n
        if s:
            x = x.index_select(d, [(i - s) % n for i in range(n)])
    return x


Tensor.permute = permute
Tensor.expand = expand
Tensor.expand_as = lambda self, o: expand(self, *o.shape)
Tensor.repeat = repeat
Tensor.flip = flip
Tensor.roll = roll
Tensor.view = Tensor.reshape
Tensor.view_as = lambda self, o: self.reshape(o.shape)
Tensor.reshape_as = lambda self, o: self.reshape(o.shape)
Tensor.contiguous = lambda self: self
Tensor.clone = lambda self: self.reshape(self.shape)
Tensor.float = lambda self: self
Tensor.to = lambda self, *a, **k: self
Tensor.cpu = lambda self: self
Tensor.swapaxes = lambda self, a, b: self.transpose(a, b)
Tensor.dim = lambda self: self.ndim
Tensor.nelement = lambda self: self.numel()
Tensor.size = lambda self, dim=None: self.shape if dim is None else self.shape[dim]
Tensor.narrow = lambda self, dim, start, length: self.index_select(dim, list(range(start, start + length)))
Tensor.mT = property(lambda self: self.transpose(-2, -1))


def movedim(self, src, dst):
    nd = self.ndim
    src, dst = _norm_dim(src, nd), _norm_dim(dst, nd)
    order = [d for d in range(nd) if d != src]
    order.insert(dst, src)
    return self.permute(*order)


Tensor.movedim = movedim


def masked_select(self, mask):
    flat = self.reshape(self.numel())
    m = mask.expand(*self.shape).reshape(self.numel()).tolist()
    return flat.index_select(0, [i for i, v in enumerate(m) if v != 0])


Tensor.masked_select = masked_select


def gather(self, dim, index):
    index = index if isinstance(index, Tensor) else tensor(index)
    return Tensor(_lib.mt_gather(self._h, dim, index._h))


def scatter(self, dim, index, src):
    index = index if isinstance(index, Tensor) else tensor(index)
    src = src if isinstance(src, Tensor) else full(*index.shape, value=float(src))
    return Tensor(_lib.mt_scatter(self._h, dim, index._h, src._h, 0))


def scatter_add(self, dim, index, src):
    index = index if isinstance(index, Tensor) else tensor(index)
    return Tensor(_lib.mt_scatter(self._h, dim, index._h, src._h, 1))


Tensor.gather = gather
Tensor.take_along_dim = gather
Tensor.scatter = scatter
Tensor.scatter_add = scatter_add


# ------------------------------------------------------------------ reductions
def _reduce_dims(x, dims, keepdim, fn):
    """Apply a keepdim reduction over several dims."""
    dims = sorted({_norm_dim(d, x.ndim) for d in (dims if isinstance(dims, (list, tuple)) else [dims])}, reverse=True)
    for d in dims:
        x = fn(x, d)
    if not keepdim:
        s = [v for i, v in enumerate(x.shape) if i not in dims]
        x = x.reshape(s or [1])
    return x


def _sum(self, dim=None, keepdim=False):
    if dim is None:
        return Tensor(_lib.mt_sum(self._h))
    return _reduce_dims(self, dim, keepdim, lambda x, d: Tensor(_lib.mt_sum_dim(x._h, d)))


def _mean(self, dim=None, keepdim=False):
    if dim is None:
        return Tensor(_lib.mt_mean(self._h))
    return _reduce_dims(self, dim, keepdim, lambda x, d: Tensor(_lib.mt_mean_dim(x._h, d)))


Tensor.sum = _sum
Tensor.mean = _mean


def _extreme(self, dim, keepdim, is_max):
    dim = _norm_dim(dim, self.ndim)
    total = 1
    for i, s in enumerate(self.shape):
        if i != dim:
            total *= s
    arg = (C.c_int * max(total, 1))()
    v = Tensor(_lib.mt_extreme(self._h, dim, int(is_max), arg))
    shape = list(self.shape)
    del shape[dim]
    idx = _nest(arg[:total], shape) if shape else arg[0]
    if keepdim:
        s = list(self.shape)
        s[dim] = 1
        return v, _nest(arg[:total], s)
    return v.reshape(shape or [1]), idx


def _make_ext(is_max):
    def f(self, dim=None, keepdim=False):
        if isinstance(dim, Tensor):
            return self.maximum(dim) if is_max else self.minimum(dim)
        if dim is None:
            return _extreme(self.reshape(self.numel()), 0, False, is_max)[0]
        return _extreme(self, dim, keepdim, is_max)
    return f


Tensor.max = _make_ext(True)
Tensor.min = _make_ext(False)
def _make_am(is_max):
    def f(self, dim=None, keepdim=False):
        if dim is None:
            return _extreme(self.reshape(self.numel()), 0, False, is_max)[0]
        return _reduce_dims(self, dim, keepdim, lambda x, d: _extreme(x, d, True, is_max)[0])
    return f


Tensor.amax = _make_am(True)
Tensor.amin = _make_am(False)
Tensor.argmin = lambda self, dim=None: (-self).argmax(dim)


def sort(self, dim=-1, descending=False):
    """Returns (values, indices); values follow the gradient, indices is a nested list."""
    dim = _norm_dim(dim, self.ndim)
    n = self.numel()
    out = (C.c_int * max(n, 1))()
    if _lib.mt_argsort(self._h, dim, int(descending), out) != 0:
        raise _err()
    idx = Tensor(K._lib.mt_from_data((C.c_float * n)(*[float(v) for v in out[:n]]), *_ints(self.shape), 0))
    return gather(self, dim, idx), _nest(out[:n], self.shape)


Tensor.sort = sort
Tensor.argsort = lambda self, dim=-1, descending=False: sort(self, dim, descending)[1]
Tensor.cumsum = lambda self, dim: Tensor(_lib.mt_cumsum(self._h, _norm_dim(dim, self.ndim)))


def _prod(self, dim=None, keepdim=False):
    if dim is None:
        flat = self.reshape(self.numel())
        return Tensor(_lib.mt_prod_dim(flat._h, 0)).reshape([1])
    return _reduce_dims(self, dim, keepdim, lambda x, d: Tensor(_lib.mt_prod_dim(x._h, d)))


Tensor.prod = _prod


def _var(self, dim=None, unbiased=True, keepdim=False, correction=None):
    corr = (1 if unbiased else 0) if correction is None else correction
    if dim is None:
        x, n = self.reshape(self.numel()), self.numel()
        d = [0]
    else:
        d = dim if isinstance(dim, (list, tuple)) else [dim]
        x, n = self, 1
        for k in d:
            n *= self.shape[k]
    mu = x.mean(d, keepdim=True)
    v = ((x - mu) ** 2).sum(d, keepdim=keepdim) * (1.0 / max(n - corr, 1))
    return v


Tensor.var = _var
Tensor.std = lambda self, dim=None, unbiased=True, keepdim=False, correction=None: _var(self, dim, unbiased, keepdim, correction).sqrt()


def _norm(self, p=2, dim=None, keepdim=False):
    x = self.reshape(self.numel()) if dim is None else self
    d = 0 if dim is None else dim
    if p == _INF:
        r = x.abs().max(d, keepdim)[0] if dim is not None else x.abs().max()
    elif p == 1:
        r = x.abs().sum(d, keepdim)
    elif p == 2:
        r = (x * x).sum(d, keepdim).sqrt()
    else:
        r = (x.abs() ** p).sum(d, keepdim) ** (1.0 / p)
    return r


Tensor.norm = _norm


def logsumexp(x, dim=-1, keepdim=False):
    m = x.max(dim, True)[0].detach()
    r = (x - m).exp().sum(dim, True).log() + m
    return r if keepdim else r.reshape([v for i, v in enumerate(r.shape) if i != _norm_dim(dim, x.ndim)] or [1])


Tensor.logsumexp = logsumexp


def _softmax(self, dim=-1):
    dim = _norm_dim(dim, self.ndim)
    if dim == self.ndim - 1:
        return Tensor(_lib.mt_softmax(self._h))
    moved = self.movedim(dim, -1)
    return Tensor(_lib.mt_softmax(moved._h)).movedim(-1, dim)


def log_softmax(self, dim=-1):
    dim = _norm_dim(dim, self.ndim)
    if dim == self.ndim - 1:
        return Tensor(_lib.mt_log_softmax(self._h))
    moved = self.movedim(dim, -1)
    return Tensor(_lib.mt_log_softmax(moved._h)).movedim(-1, dim)


Tensor.softmax = _softmax
Tensor.log_softmax = log_softmax


# ------------------------------------------------------------------ in place helpers (no autograd history)
def _ptr(t):
    return _lib.mt_data(t._h)


def copy_(self, src):
    src = _w(src)
    if src.numel() == self.numel():
        C.memmove(_ptr(self), _ptr(src), self.numel() * 4)
    elif src.numel() == 1:
        filled = full(*self.shape, value=src.item())
        C.memmove(_ptr(self), _ptr(filled), self.numel() * 4)
    else:
        raise ValueError("copy_: sizes do not match")
    return self


def _inplace(op):
    def f(self, other):
        with K.no_grad():
            r = op(self, other)
        return copy_(self, r)
    return f


Tensor.copy_ = copy_
Tensor.fill_ = lambda self, v: copy_(self, float(v))
Tensor.zero_ = lambda self: copy_(self, 0.0)
Tensor.add_ = _inplace(lambda a, b: a + b)
Tensor.sub_ = _inplace(lambda a, b: a - b)
Tensor.mul_ = _inplace(lambda a, b: a * b)
Tensor.div_ = _inplace(lambda a, b: a / b)
Tensor.uniform_ = lambda self, a=0.0, b=1.0: copy_(self, rand(*self.shape, lo=a, hi=b))
Tensor.normal_ = lambda self, mean=0.0, std=1.0: copy_(self, randn(*self.shape, scale=std) + mean)
Tensor.clamp_ = lambda self, min=None, max=None: copy_(self, _clamp(self, min, max))


# ------------------------------------------------------------------ creation
def arange(start, end=None, step=1):
    if end is None:
        start, end = 0, start
    n = int(math.ceil((end - start) / step))
    if n < 1:
        raise ValueError("arange: empty range (empty tensors are not supported)")
    return tensor([start + i * step for i in range(n)])


def linspace(start, end, steps):
    if steps == 1:
        return tensor([float(start)])
    return tensor([start + (end - start) * i / (steps - 1) for i in range(steps)])


def eye(n, m=None):
    m = n if m is None else m
    return where(_mask(n, m, 0, True), 1.0, 0.0) * where(_mask(n, m, 0, False), 1.0, 0.0)


zeros_like = lambda x, requires_grad=False: zeros(*x.shape, requires_grad=requires_grad)
ones_like = lambda x, requires_grad=False: ones(*x.shape, requires_grad=requires_grad)
full_like = lambda x, value, requires_grad=False: full(*x.shape, value=value, requires_grad=requires_grad)
rand_like = lambda x: rand(*x.shape)
randn_like = lambda x: randn(*x.shape)


def randint(low, high, *shape):
    shape = _dims_args(shape)
    return (rand(*shape) * (high - low) + low).floor().clamp(low, high - 1)


def randperm(n):
    r = rand(n).tolist()
    ids = sorted(range(n), key=r.__getitem__)
    return tensor([float(v) for v in ids])


def bernoulli(p):
    return rand(*p.shape).lt(p)


def multinomial(probs, num_samples, replacement=False):
    """probs: 1-D tensor of weights. Returns a list of sampled indices."""
    import random as _r
    w = list(probs.tolist())
    out = []
    for _ in range(num_samples):
        tot = sum(w)
        if tot <= 0:
            raise ValueError("multinomial: all weights are zero")
        k = _r.choices(range(len(w)), weights=w)[0]
        out.append(k)
        if not replacement:
            w[k] = 0.0
    return out


def einsum(equation, *operands):
    """Sums of products over named dimensions, e.g. einsum("bij,bjk->bik", a, b). No "..." and no repeated
    letters inside one operand. Plain (batched) matrix products use matmul; everything else multiplies with
    broadcasting and sums, which is fine for small tensors."""
    eq = equation.replace(" ", "")
    if "." in eq:
        raise ValueError("einsum: '...' is not supported")
    lhs, rhs = eq.split("->") if "->" in eq else (eq, None)
    terms = lhs.split(",")
    if len(terms) != len(operands):
        raise ValueError("einsum: %d operands for %d terms" % (len(operands), len(terms)))
    sizes = {}
    for t, x in zip(terms, operands):
        if len(t) != x.ndim or len(set(t)) != len(t):
            raise ValueError("einsum: term '%s' does not fit a %d-d tensor (repeated letters are not supported)" % (t, x.ndim))
        for ch, s in zip(t, x.shape):
            if sizes.setdefault(ch, s) != s:
                raise ValueError("einsum: size mismatch for '%s'" % ch)
    if rhs is None:
        rhs = "".join(sorted(ch for ch in sizes if sum(t.count(ch) for t in terms) == 1))
    if any(ch not in sizes for ch in rhs) or len(set(rhs)) != len(rhs):
        raise ValueError("einsum: bad output '%s'" % rhs)
    if len(terms) == 2 and operands[0].ndim == operands[1].ndim and operands[0].ndim in (2, 3):
        a, b = terms
        pre = a[:-2]
        if (a[:-2] == b[:-2] == rhs[:-2] and a[-1] == b[-2] and rhs[-2:] == a[-2] + b[-1]
                and len({a[-2], a[-1], b[-1]}) == 3 and a[-1] not in pre and a[-2] not in pre and b[-1] not in pre):
            return operands[0] @ operands[1]
    labels = list(rhs) + [ch for ch in sorted(sizes) if ch not in rhs]
    prod = None
    for t, x in zip(terms, operands):
        order = [ch for ch in labels if ch in t]
        y = x.permute(*[t.index(ch) for ch in order]) if len(order) > 1 else x
        y = y.reshape([sizes[ch] if ch in t else 1 for ch in labels])
        prod = y if prod is None else prod * y
    if len(labels) > len(rhs):
        prod = prod.sum(list(range(len(rhs), len(labels))))
    return prod if rhs else prod.reshape([1])


# module-level versions of the methods (ml.sqrt(x), ml.clamp(x, 0, 1), ...), exposed by the package; kept out of this
# file's own namespace so that max / min / sum / abs here stay the Python builtins
FUNCS = {}
def _fn(name):
    def f(x, *a, **k):
        return getattr(x, name)(*a, **k)
    f.__name__ = name
    return f


for _n in ("sqrt", "abs", "sin", "cos", "tan", "atan", "sign", "floor", "ceil", "round", "log1p", "expm1", "erf",
           "softplus", "rsqrt", "square", "mish", "reciprocal", "leaky_relu", "elu", "log2", "log10", "clamp", "clip",
           "pow", "maximum", "minimum", "atan2", "lt", "le", "gt", "ge", "eq", "ne", "isnan", "isinf", "isfinite",
           "permute", "expand", "repeat", "flip", "roll", "gather", "scatter", "scatter_add", "max", "min", "amax",
           "amin", "argmin", "sort", "argsort", "cumsum", "prod", "var", "std", "norm", "movedim", "masked_select",
           "sum", "mean", "exp", "log", "tanh", "sigmoid", "relu", "relu6", "hardtanh", "hardsigmoid", "hardswish",
           "sinh", "cosh", "nan_to_num"):
    FUNCS[_n] = _fn(_n)
masked_fill = lambda x, mask, value: x.masked_fill(mask, value)
softmax = lambda x, dim=-1: x.softmax(dim)
clone = lambda x: x.clone()

FUNCS.update(masked_fill=masked_fill, softmax=softmax, clone=clone)
__all__ = ["where", "tril", "triu", "arange", "linspace", "eye", "zeros_like", "ones_like", "full_like", "rand_like",
           "randn_like", "randint", "randperm", "bernoulli", "multinomial", "einsum", "logsumexp", "log_softmax"]
