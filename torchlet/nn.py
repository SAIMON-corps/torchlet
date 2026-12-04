"""Layers: Module, Linear, Embedding, LayerNorm, RMSNorm, Dropout, Conv1d, activations, attention."""
import math
import pickle
import ctypes as C
from . import _core as K
from ._core import Tensor, rand, randn, zeros, ones, _lib


class Module:
    def parameters(self):
        out, seen = [], set()

        def visit(o):
            if isinstance(o, Tensor):
                if o.requires_grad and id(o) not in seen:
                    seen.add(id(o))
                    out.append(o)
            elif isinstance(o, Module):
                for v in vars(o).values():
                    visit(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    visit(v)

        visit(self)
        return out

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def __call__(self, *a, **kw):
        return self.forward(*a, **kw)

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def train(self, flag=True):
        """Switch Dropout (and anything with a `training` flag) between train and eval mode."""
        seen = set()

        def visit(o):
            if id(o) in seen:
                return
            seen.add(id(o))
            if isinstance(o, Module):
                if hasattr(o, "training"):
                    o.training = flag
                for v in vars(o).values():
                    visit(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    visit(v)

        visit(self)
        return self

    def eval(self):
        return self.train(False)

    def state(self):
        return [(p.shape, p._flat(_lib.mt_data(p._h))) for p in self.parameters()]

    def load_state(self, st):
        ps = self.parameters()
        assert len(ps) == len(st), "parameter count mismatch (%d vs %d)" % (len(ps), len(st))
        for p, (shape, flat) in zip(ps, st):
            assert tuple(shape) == p.shape, "shape mismatch"
            _lib.mt_copy_in(p._h, (C.c_float * len(flat))(*flat))


def set_training(model, flag=True):
    return model.train(flag)


def save(module, path):
    with open(path, "wb") as f:
        pickle.dump(module.state(), f)


def load(module, path):
    with open(path, "rb") as f:
        module.load_state(pickle.load(f))


class Linear(Module):
    """y = x @ W + b with W of shape (in, out). Works on (N, in) and (B, T, in)."""

    def __init__(self, i, o, bias=True):
        s = 1.0 / math.sqrt(i)
        self.W = rand(i, o, lo=-s, hi=s, requires_grad=True)
        self.b = rand(1, o, lo=-s, hi=s, requires_grad=True) if bias else None

    def forward(self, x):
        y = x @ self.W
        return y + self.b if self.b is not None else y


class Embedding(Module):
    def __init__(self, v, d):
        self.W = randn(v, d, scale=0.02, requires_grad=True)

    def forward(self, ids):
        return K.embedding(self.W, ids)


class LayerNorm(Module):
    def __init__(self, d, eps=1e-5):
        self.g = ones(1, d, requires_grad=True)
        self.b = zeros(1, d, requires_grad=True)
        self.eps = eps

    def forward(self, x):
        return K.layer_norm(x, self.g, self.b, self.eps)


class RMSNorm(Module):
    def __init__(self, d, eps=1e-6):
        self.g = ones(1, d, requires_grad=True)
        self.eps = eps

    def forward(self, x):
        return K.rms_norm(x, self.g, self.eps)


class Dropout(Module):
    def __init__(self, p=0.1):
        self.p = p
        self.training = True

    def forward(self, x):
        return K.dropout(x, self.p, self.training)


class Conv1d(Module):
    def __init__(self, cin, cout, k, stride=1, padding=0):
        s = 1.0 / math.sqrt(cin * k)
        self.W = rand(cout, cin, k, lo=-s, hi=s, requires_grad=True)
        self.b = rand(cout, lo=-s, hi=s, requires_grad=True)
        self.stride, self.padding = stride, padding

    def forward(self, x):
        return K.conv1d(x, self.W, self.b, self.stride, self.padding)


class ReLU(Module):
    def forward(self, x): return x.relu()


class Tanh(Module):
    def forward(self, x): return x.tanh()


class GELU(Module):
    def forward(self, x): return x.gelu()


class SiLU(Module):
    def forward(self, x): return x.silu()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


class CausalSelfAttention(Module):
    """Multi-head causal flash attention; optional RoPE; supports padding (lens) and a KV cache."""

    def __init__(self, C, H, rope=False, bias=True, rope_base=10000.0):
        self.H, self.rope, self.rope_base = H, rope, rope_base
        self.q, self.k, self.v, self.proj = Linear(C, C, bias), Linear(C, C, bias), Linear(C, C, bias), Linear(C, C, bias)

    def _qkv(self, x, B, T, pos0):
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.rope:
            q = K.rope(q, B, T, self.H, pos0, self.rope_base)
            k = K.rope(k, B, T, self.H, pos0, self.rope_base)
        return q, k, v

    def forward(self, x, B, T, lens=None):
        q, k, v = self._qkv(x, B, T, 0)
        return self.proj(K.attention(q, k, v, B, T, self.H, lens))

    def forward_cached(self, x, B, n, cache, pos0):
        q, k, v = self._qkv(x, B, n, pos0)
        cache.append(k, v, n)
        return self.proj(cache.attend(q, self.H, n))
