"""More layers: activations, loss modules, GroupNorm / InstanceNorm, adaptive pooling, Upsample, ModuleList,
MultiheadAttention, TransformerEncoderLayer, RNN / LSTM / GRU. They are added to `ml.nn` (and to `ml`)."""
import math
from . import _core as K
from ._core import Tensor, rand, randn, zeros, ones, cat, stack
from . import _ops
from . import functional as F
from .nn import Module, Linear, LayerNorm, Dropout


# ------------------------------------------------------------------ small helpers
def Parameter(t, requires_grad=True):
    """Marks a tensor as trainable (torch.nn.Parameter)."""
    return t.requires_grad_(requires_grad)


class Identity(Module):
    def forward(self, x): return x


def _act(name, fn, doc=""):
    cls = type(name, (Module,), {"forward": lambda self, x: fn(x), "__doc__": doc or name})
    return cls


Sigmoid = _act("Sigmoid", lambda x: x.sigmoid())
ReLU6 = _act("ReLU6", lambda x: x.relu6())
Mish = _act("Mish", lambda x: x.mish())
Softplus = _act("Softplus", lambda x: x.softplus())
Hardswish = _act("Hardswish", lambda x: x.hardswish())
Hardsigmoid = _act("Hardsigmoid", lambda x: x.hardsigmoid())
SELU = _act("SELU", F.selu)
Softsign = _act("Softsign", F.softsign)


class LeakyReLU(Module):
    def __init__(self, negative_slope=0.01):
        self.negative_slope = negative_slope

    def forward(self, x): return x.leaky_relu(self.negative_slope)


class ELU(Module):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def forward(self, x): return x.elu(self.alpha)


class Hardtanh(Module):
    def __init__(self, min_val=-1.0, max_val=1.0):
        self.min_val, self.max_val = min_val, max_val

    def forward(self, x): return x.clamp(self.min_val, self.max_val)


class Softmax(Module):
    def __init__(self, dim=-1):
        self.dim = dim

    def forward(self, x): return x.softmax(self.dim)


class LogSoftmax(Module):
    def __init__(self, dim=-1):
        self.dim = dim

    def forward(self, x): return x.log_softmax(self.dim)


class GLU(Module):
    def __init__(self, dim=-1):
        self.dim = dim

    def forward(self, x): return F.glu(x, self.dim)


class PReLU(Module):
    def __init__(self, init=0.25):
        self.a = K.full(1, value=init, requires_grad=True)

    def forward(self, x): return x.relu() - self.a * (-x).relu()


# ------------------------------------------------------------------ losses
def _loss(name, fn, **defaults):
    def __init__(self, **kw):
        bad = set(kw) - set(defaults)
        if bad:
            raise TypeError("%s got unexpected arguments %s" % (name, sorted(bad)))
        self._kw = dict(defaults, **kw)

    def forward(self, input, target):
        return fn(input, target, **self._kw)
    return type(name, (Module,), {"__init__": __init__, "forward": forward})


MSELoss = _loss("MSELoss", F.mse_loss, reduction="mean")
L1Loss = _loss("L1Loss", F.l1_loss, reduction="mean")
SmoothL1Loss = _loss("SmoothL1Loss", F.smooth_l1_loss, beta=1.0, reduction="mean")
HuberLoss = _loss("HuberLoss", F.huber_loss, delta=1.0, reduction="mean")
BCELoss = _loss("BCELoss", F.binary_cross_entropy, weight=None, reduction="mean")
BCEWithLogitsLoss = _loss("BCEWithLogitsLoss", F.binary_cross_entropy_with_logits, weight=None, pos_weight=None, reduction="mean")
NLLLoss = _loss("NLLLoss", F.nll_loss, weight=None, ignore_index=-100, reduction="mean")
CrossEntropyLoss = _loss("CrossEntropyLoss", F.cross_entropy, ignore_index=-100, reduction="mean", label_smoothing=0.0, weight=None)
KLDivLoss = _loss("KLDivLoss", F.kl_div, reduction="mean", log_target=False)


# ------------------------------------------------------------------ containers
class ModuleList(Module):
    def __init__(self, modules=()):
        self.layers = list(modules)

    def append(self, m):
        self.layers.append(m)
        return self

    def extend(self, ms):
        self.layers.extend(ms)
        return self

    def __getitem__(self, i): return self.layers[i]
    def __len__(self): return len(self.layers)
    def __iter__(self): return iter(self.layers)

    def forward(self, *a, **k):
        raise RuntimeError("ModuleList has no forward: loop over it")


class ModuleDict(Module):
    def __init__(self, modules=None):
        self.items_ = dict(modules or {})

    def __getitem__(self, k): return self.items_[k]
    def __setitem__(self, k, v): self.items_[k] = v
    def __len__(self): return len(self.items_)
    def __iter__(self): return iter(self.items_)
    def keys(self): return self.items_.keys()
    def values(self): return self.items_.values()
    def items(self): return self.items_.items()

    def forward(self, *a, **k):
        raise RuntimeError("ModuleDict has no forward")


# ------------------------------------------------------------------ normalization / pooling / resize
class GroupNorm(Module):
    """x (N, C, ...): channels are split into num_groups groups, each normalized on its own."""

    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True):
        if num_channels % num_groups:
            raise ValueError("num_channels must be divisible by num_groups")
        self.G, self.Cc, self.eps = num_groups, num_channels, eps
        self.g = ones(num_channels, requires_grad=True) if affine else None
        self.b = zeros(num_channels, requires_grad=True) if affine else None

    def forward(self, x):
        N = x.shape[0]
        y = x.reshape(N, self.G, -1)
        mu = y.mean(2, keepdim=True)
        var = ((y - mu) ** 2).mean(2, keepdim=True)
        y = ((y - mu) * (var + self.eps).rsqrt()).reshape(x.shape)
        if self.g is not None:
            shape = [1, self.Cc] + [1] * (x.ndim - 2)
            y = y * self.g.reshape(shape) + self.b.reshape(shape)
        return y


class InstanceNorm(GroupNorm):
    """Every channel of every sample is normalized on its own (GroupNorm with one channel per group)."""

    def __init__(self, num_features, eps=1e-5, affine=False):
        super().__init__(num_features, num_features, eps, affine)


InstanceNorm1d = InstanceNorm2d = InstanceNorm


class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size):
        self.output_size = output_size

    def forward(self, x): return F.adaptive_avg_pool2d(x, self.output_size)


class AdaptiveMaxPool2d(AdaptiveAvgPool2d):
    def forward(self, x): return F.adaptive_max_pool2d(x, self.output_size)


class Upsample(Module):
    def __init__(self, size=None, scale_factor=None, mode="nearest"):
        self.size, self.scale_factor, self.mode = size, scale_factor, mode

    def forward(self, x): return F.interpolate(x, self.size, self.scale_factor, self.mode)


# ------------------------------------------------------------------ attention / transformer
class MultiheadAttention(Module):
    """Self or cross attention. batch_first=True: inputs (B, T, E); False (torch default): (T, B, E).
    attn_mask (Tq, Tk) and key_padding_mask (B, Tk): a tensor holding only 0 / 1 uses 1 = may NOT attend, like torch
    bool masks (True = blocked); other float masks are added to the scores. Returns (output, weights or None)."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True, batch_first=False):
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.E, self.H, self.p, self.batch_first = embed_dim, num_heads, dropout, batch_first
        self.q_proj, self.k_proj = Linear(embed_dim, embed_dim, bias), Linear(embed_dim, embed_dim, bias)
        self.v_proj, self.out_proj = Linear(embed_dim, embed_dim, bias), Linear(embed_dim, embed_dim, bias)
        self.training = True

    def _heads(self, x, B, T):
        return x.reshape(B, T, self.H, self.E // self.H).permute(0, 2, 1, 3).reshape(B * self.H, T, self.E // self.H)

    def forward(self, query, key=None, value=None, attn_mask=None, key_padding_mask=None, need_weights=False, is_causal=False):
        key = query if key is None else key
        value = key if value is None else value
        if not self.batch_first:
            query, key, value = (t.transpose(0, 1) for t in (query, key, value))
        B, Tq, _ = query.shape
        Tk = key.shape[1]
        q = self._heads(self.q_proj(query), B, Tq)
        k = self._heads(self.k_proj(key), B, Tk)
        v = self._heads(self.v_proj(value), B, Tk)
        s = (q @ k.permute(0, 2, 1)) * (1.0 / math.sqrt(self.E // self.H))
        neg = float("-inf")
        if is_causal:
            s = s.masked_fill(_ops.triu(ones(Tq, Tk), 1 + Tk - Tq) > 0, neg)
        if attn_mask is not None:
            s = s.masked_fill(attn_mask, neg) if F._is_bool_mask(attn_mask) else s + attn_mask
        if key_padding_mask is not None:
            s = s.reshape(B, self.H, Tq, Tk).masked_fill(key_padding_mask.reshape(B, 1, 1, Tk), neg).reshape(B * self.H, Tq, Tk)
        w = s.softmax(-1)
        if self.p and self.training:
            w = K.dropout(w, self.p, True)
        out = (w @ v).reshape(B, self.H, Tq, self.E // self.H).permute(0, 2, 1, 3).reshape(B, Tq, self.E)
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, (w.reshape(B, self.H, Tq, Tk).mean(1) if need_weights else None)


def _ln3(norm, x):
    shape = x.shape
    return norm(x.reshape(-1, shape[-1])).reshape(shape)


class TransformerEncoderLayer(Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", norm_first=False, batch_first=False):
        self._cfg = dict(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout,
                         activation=activation, norm_first=norm_first, batch_first=batch_first)
        self.attn = MultiheadAttention(d_model, nhead, dropout, batch_first=batch_first)
        self.linear1, self.linear2 = Linear(d_model, dim_feedforward), Linear(dim_feedforward, d_model)
        self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)
        self.drop = Dropout(dropout)
        self.act_name, self.norm_first = activation, norm_first
        if activation not in ("relu", "gelu"):
            raise ValueError("activation must be 'relu' or 'gelu'")

    def _ff(self, x):
        h = self.linear1(x)
        h = h.relu() if self.act_name == "relu" else h.gelu()
        return self.drop(self.linear2(self.drop(h)))

    def forward(self, x, src_mask=None, src_key_padding_mask=None, is_causal=False):
        def sa(h):
            return self.drop(self.attn(h, h, h, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, is_causal=is_causal)[0])
        if self.norm_first:
            x = x + sa(_ln3(self.norm1, x))
            return x + self._ff(_ln3(self.norm2, x))
        x = _ln3(self.norm1, x + sa(x))
        return _ln3(self.norm2, x + self._ff(x))


class TransformerEncoder(Module):
    """num_layers fresh copies of `layer` (same settings, new weights)."""

    def __init__(self, layer, num_layers, norm=None):
        self.layers = [layer] + [TransformerEncoderLayer(**layer._cfg) for _ in range(num_layers - 1)]
        self.norm = norm

    def forward(self, x, mask=None, src_key_padding_mask=None, is_causal=False):
        for l in self.layers:
            x = l(x, mask, src_key_padding_mask, is_causal)
        return _ln3(self.norm, x) if self.norm is not None else x


# ------------------------------------------------------------------ recurrent layers
class _RNNBase(Module):
    _gates = 1

    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, bidirectional=False):
        if bidirectional:
            raise NotImplementedError("bidirectional recurrent layers are not supported")
        self.I, self.Hd, self.L, self.batch_first = input_size, hidden_size, num_layers, batch_first
        s = 1.0 / math.sqrt(hidden_size)
        g = self._gates * hidden_size
        self.w_ih = [rand(input_size if l == 0 else hidden_size, g, lo=-s, hi=s, requires_grad=True) for l in range(num_layers)]
        self.w_hh = [rand(hidden_size, g, lo=-s, hi=s, requires_grad=True) for _ in range(num_layers)]
        self.b_ih = [rand(1, g, lo=-s, hi=s, requires_grad=True) if bias else zeros(1, g) for _ in range(num_layers)]
        self.b_hh = [rand(1, g, lo=-s, hi=s, requires_grad=True) if bias else zeros(1, g) for _ in range(num_layers)]

    def _cell(self, l, x, state):
        raise NotImplementedError

    def _init_state(self, B):
        return zeros(B, self.Hd)

    def _out(self, state):
        return state

    def forward(self, x, state=None):
        tdim = 1 if self.batch_first else 0
        T, B = x.shape[tdim], x.shape[1 - tdim]
        seq = [x.index_select(tdim, [t]).reshape(B, x.shape[2]) for t in range(T)]
        finals = []
        for l in range(self.L):
            st = self._init_state(B) if state is None else self._take(state, l)
            outs = []
            for xt in seq:
                st = self._cell(l, xt, st)
                outs.append(self._out(st))
            seq = outs
            finals.append(st)
        y = stack(seq, tdim)
        return y, self._pack(finals)

    def _take(self, state, l):
        return state[l]

    def _pack(self, finals):
        return stack(finals, 0)


class RNN(_RNNBase):
    """Elman RNN with tanh (or relu). Weights are stored (in, out); biases are w_ih-side and w_hh-side like torch."""

    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity="tanh", bias=True, batch_first=False, bidirectional=False):
        super().__init__(input_size, hidden_size, num_layers, bias, batch_first, bidirectional)
        self.nl = nonlinearity

    def _cell(self, l, x, h):
        a = x @ self.w_ih[l] + self.b_ih[l] + h @ self.w_hh[l] + self.b_hh[l]
        return a.tanh() if self.nl == "tanh" else a.relu()


class GRU(_RNNBase):
    _gates = 3

    def _cell(self, l, x, h):
        gi = x @ self.w_ih[l] + self.b_ih[l]
        gh = h @ self.w_hh[l] + self.b_hh[l]
        ir, iz, inn = gi.split(self.Hd, 1)
        hr, hz, hn = gh.split(self.Hd, 1)
        r = (ir + hr).sigmoid()
        z = (iz + hz).sigmoid()
        n = (inn + r * hn).tanh()
        return (1.0 - z) * n + z * h


class LSTM(_RNNBase):
    _gates = 4

    def _init_state(self, B):
        return (zeros(B, self.Hd), zeros(B, self.Hd))

    def _cell(self, l, x, st):
        h, c = st
        g = x @ self.w_ih[l] + self.b_ih[l] + h @ self.w_hh[l] + self.b_hh[l]
        i, f, gg, o = g.split(self.Hd, 1)
        c = f.sigmoid() * c + i.sigmoid() * gg.tanh()
        return (o.sigmoid() * c.tanh(), c)

    def _out(self, st):
        return st[0]

    def _take(self, state, l):
        return (state[0][l], state[1][l])

    def _pack(self, finals):
        return stack([f[0] for f in finals], 0), stack([f[1] for f in finals], 0)


__all__ = ["Parameter", "Identity", "Sigmoid", "ReLU6", "Mish", "Softplus", "Hardswish", "Hardsigmoid", "SELU", "Softsign",
           "LeakyReLU", "ELU", "Hardtanh", "Softmax", "LogSoftmax", "GLU", "PReLU", "MSELoss", "L1Loss", "SmoothL1Loss",
           "HuberLoss", "BCELoss", "BCEWithLogitsLoss", "NLLLoss", "CrossEntropyLoss", "KLDivLoss", "ModuleList",
           "ModuleDict", "GroupNorm", "InstanceNorm", "InstanceNorm1d", "InstanceNorm2d", "AdaptiveAvgPool2d",
           "AdaptiveMaxPool2d", "Upsample", "MultiheadAttention", "TransformerEncoderLayer", "TransformerEncoder",
           "RNN", "GRU", "LSTM"]
