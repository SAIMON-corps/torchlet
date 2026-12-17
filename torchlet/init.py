"""Weight initializers, like torch.nn.init (all work in place and return the tensor).
Shapes follow torch: a 2-D weight is (out, in) and conv weights are (out, in, kh, kw). torchlet's own Linear and
Embedding store (in, out): pass linear=True so that fan_in / fan_out are read the right way round."""
import math
from . import _core as K
from ._core import rand, randn, tensor
from . import _ops


def calculate_gain(nonlinearity, param=None):
    if nonlinearity in ("linear", "sigmoid", "conv1d", "conv2d", "conv3d"):
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        slope = 0.01 if param is None else param
        return math.sqrt(2.0 / (1 + slope ** 2))
    if nonlinearity == "selu":
        return 0.75
    raise ValueError("unknown nonlinearity '%s'" % nonlinearity)


def _fans(t, linear=False):
    if t.ndim < 2:
        raise ValueError("fan in / fan out need a tensor with at least 2 dims")
    s = t.shape
    rf = 1
    for v in s[2:]:
        rf *= v
    a, b = (s[1], s[0]) if not linear else (s[0], s[1])
    return a * rf, b * rf


def uniform_(t, a=0.0, b=1.0):
    return t.uniform_(a, b)


def normal_(t, mean=0.0, std=1.0):
    return t.normal_(mean, std)


def constant_(t, val):
    return t.fill_(val)


def zeros_(t):
    return t.fill_(0.0)


def ones_(t):
    return t.fill_(1.0)


def eye_(t):
    if t.ndim != 2:
        raise ValueError("eye_ needs a 2-D tensor")
    return t.copy_(_ops.eye(t.shape[0], t.shape[1]))


def xavier_uniform_(t, gain=1.0, linear=False):
    fi, fo = _fans(t, linear)
    a = gain * math.sqrt(6.0 / (fi + fo))
    return t.uniform_(-a, a)


def xavier_normal_(t, gain=1.0, linear=False):
    fi, fo = _fans(t, linear)
    return t.normal_(0.0, gain * math.sqrt(2.0 / (fi + fo)))


def _kaiming_std(t, a, mode, nonlinearity, linear):
    fi, fo = _fans(t, linear)
    fan = fi if mode == "fan_in" else fo
    return calculate_gain(nonlinearity, a) / math.sqrt(fan)


def kaiming_uniform_(t, a=0.0, mode="fan_in", nonlinearity="leaky_relu", linear=False):
    bound = math.sqrt(3.0) * _kaiming_std(t, a, mode, nonlinearity, linear)
    return t.uniform_(-bound, bound)


def kaiming_normal_(t, a=0.0, mode="fan_in", nonlinearity="leaky_relu", linear=False):
    return t.normal_(0.0, _kaiming_std(t, a, mode, nonlinearity, linear))


def trunc_normal_(t, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Normal samples, redrawn until they fall inside [a, b]."""
    import random
    vals = []
    for _ in range(t.numel()):
        while True:
            v = random.gauss(mean, std)
            if a <= v <= b:
                break
        vals.append(v)
    return t.copy_(tensor(vals).reshape(t.shape))


def orthogonal_(t, gain=1.0):
    """Rows (or columns) are orthonormal: Gram-Schmidt on a random matrix."""
    if t.ndim < 2:
        raise ValueError("orthogonal_ needs at least 2 dims")
    rows = t.shape[0]
    cols = t.numel() // rows
    n, m = (rows, cols) if rows <= cols else (cols, rows)
    mat = randn(n, m).tolist()
    basis = []
    for v in mat:
        for b in basis:
            d = sum(x * y for x, y in zip(v, b))
            v = [x - d * y for x, y in zip(v, b)]
        nrm = math.sqrt(sum(x * x for x in v)) or 1.0
        basis.append([x / nrm for x in v])
    out = basis if rows <= cols else [list(c) for c in zip(*basis)]
    return t.copy_((tensor(out) * gain).reshape(t.shape))
