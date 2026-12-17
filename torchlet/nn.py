"""Layers: Module, Linear, Embedding, LayerNorm, RMSNorm, Dropout, Conv1d, activations, attention."""
import math
import os
import pickle
import ctypes as C
from . import _core as K
from ._core import Tensor, rand, randn, zeros, ones, _lib


class _HookHandle:
    def __init__(self, store, key):
        self._store, self._key = store, key

    def remove(self):
        self._store.pop(self._key, None)


class Module:
    def parameters(self):
        out, seen = [], set()

        def visit(o):
            if isinstance(o, Tensor):
                if o.requires_grad and id(o) not in seen:
                    seen.add(id(o))
                    out.append(o)
            elif isinstance(o, Module):
                for key, v in vars(o).items():
                    if not key.startswith("_"):  # _names hold temporary results, not weights
                        visit(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    visit(v)
            elif isinstance(o, dict):
                for v in o.values():
                    visit(v)

        visit(self)
        return out

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def __call__(self, *a, **kw):
        d = self.__dict__
        pre = d.get("_pre_hooks")
        if pre:
            for h in list(pre.values()):
                r = h(self, a)
                if r is not None:
                    a = r if isinstance(r, tuple) else (r,)
        out = self.forward(*a, **kw)
        post = d.get("_fwd_hooks")
        if post:
            for h in list(post.values()):
                r = h(self, a, out)
                if r is not None:
                    out = r
        return out

    # ---- hooks ----
    def _add_hook(self, store, fn):
        hooks = self.__dict__.setdefault(store, {})
        key = self.__dict__.get("_hook_id", 0)
        self.__dict__["_hook_id"] = key + 1
        hooks[key] = fn
        return _HookHandle(hooks, key)

    def register_forward_hook(self, fn):
        """fn(module, inputs, output) -> optional replacement output. Returns a handle with .remove()."""
        return self._add_hook("_fwd_hooks", fn)

    def register_forward_pre_hook(self, fn):
        """fn(module, inputs) -> optional replacement inputs."""
        return self._add_hook("_pre_hooks", fn)

    # ---- structure ----
    def named_children(self):
        for key, val in vars(self).items():
            if key.startswith("_"):
                continue
            vals = enumerate(val) if isinstance(val, (list, tuple)) else list(val.items()) if isinstance(val, dict) else [(None, val)]
            for i, v in vals:
                if isinstance(v, Module):
                    yield (key if i is None else "%s.%s" % (key, i)), v

    def children(self):
        return [m for _, m in self.named_children()]

    def modules(self):
        return [m for _, m in self.named_modules()]

    def apply(self, fn):
        """Calls fn(module) on every submodule, then on this module."""
        for m in self.children():
            m.apply(fn)
        fn(self)
        return self

    def requires_grad_(self, flag=True):
        for _, t, buf in self._walk("", set()):
            if isinstance(t, Tensor) and not buf:
                t.requires_grad_(flag)
        return self

    def register_buffer(self, name, tensor):
        """A non-trainable tensor that is still part of state_dict()."""
        setattr(self, name, tensor)
        self._buffers = tuple(self._buffers) + (name,)

    def add_module(self, name, module):
        setattr(self, name, module)

    def float(self): return self
    def to(self, *a, **k): return self
    def cpu(self): return self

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
            elif isinstance(o, dict):
                for v in o.values():
                    visit(v)

        visit(self)
        return self

    def eval(self):
        return self.train(False)

    # ---- named state ----
    _buffers = ()  # names of non-trainable tensors that are still part of the state

    def _walk(self, prefix, seen):
        """Yields (name, tensor_or_quantized_weight, is_buffer), each object once."""
        for key, val in vars(self).items():
            if key.startswith("_"):
                continue
            items = [(prefix + key, val)]
            while items:
                name, o = items.pop(0)
                if isinstance(o, (list, tuple)):
                    items = [("%s.%d" % (name, i), v) for i, v in enumerate(o)] + items
                    continue
                if isinstance(o, dict):
                    items = [("%s.%s" % (name, k), v) for k, v in o.items()] + items
                    continue
                if id(o) in seen:
                    continue
                if isinstance(o, Module):
                    seen.add(id(o))
                    yield from o._walk(name + ".", seen)
                elif isinstance(o, Tensor) or getattr(o, "is_quantized", False):
                    seen.add(id(o))
                    yield name, o, key in self._buffers

    def named_parameters(self):
        return [(n, p) for n, p, buf in self._walk("", set())
                if isinstance(p, Tensor) and p.requires_grad and not buf]

    def named_modules(self, prefix=""):
        yield prefix, self
        for key, val in vars(self).items():
            if key.startswith("_"):
                continue
            vals = enumerate(val) if isinstance(val, (list, tuple)) else list(val.items()) if isinstance(val, dict) else [(None, val)]
            for i, v in vals:
                if isinstance(v, Module):
                    name = key if i is None else "%s.%s" % (key, i)
                    yield from v.named_modules(prefix + "." + name if prefix else name)

    def state_dict(self):
        """name -> ("f32", shape, bytes) for tensors, or a quantized record. Includes buffers and frozen weights."""
        out = {}
        for name, t, _ in self._walk("", set()):
            if isinstance(t, Tensor):
                out[name] = ("f32", t.shape, C.string_at(_lib.mt_data(t._h), t.numel() * 4))
            else:
                out[name] = t.record()
        return out

    def load_state_dict(self, state, strict=True):
        """Copies a state_dict into this model. Returns (missing_names, unexpected_names)."""
        mine = {n: t for n, t, _ in self._walk("", set())}
        missing = [n for n in mine if n not in state]
        unexpected = [n for n in state if n not in mine]
        if strict and (missing or unexpected):
            raise KeyError("state_dict mismatch. missing: %s  unexpected: %s" % (missing[:5], unexpected[:5]))
        for name, t in mine.items():  # check everything before changing anything
            if name in state:
                rec = state[name]
                if isinstance(t, Tensor):
                    if rec[0] != "f32" or tuple(rec[1]) != t.shape or len(rec[2]) != t.numel() * 4:
                        raise ValueError("shape or type mismatch for %s" % name)
                else:
                    t.check(name, rec)
        for name, t in mine.items():
            if name in state:
                if isinstance(t, Tensor):
                    C.memmove(_lib.mt_data(t._h), state[name][2], len(state[name][2]))
                else:
                    t.load(state[name])
        return missing, unexpected

    def memory_bytes(self):
        """Bytes used by the weights (fp32 tensors plus quantized matrices)."""
        return sum(t.numel() * 4 if isinstance(t, Tensor) else t.nbytes() for _, t, _ in self._walk("", set()))

    # old v0.6 format (kept so old files and code still work)
    def state(self):
        return [(p.shape, p._flat(_lib.mt_data(p._h))) for p in self.parameters()]

    def load_state(self, st):
        ps = self.parameters()
        if len(ps) != len(st):
            raise ValueError("parameter count mismatch (%d vs %d)" % (len(ps), len(st)))
        for p, (shape, flat) in zip(ps, st):
            if tuple(shape) != p.shape:
                raise ValueError("shape mismatch")
            _lib.mt_copy_in(p._h, (C.c_float * len(flat))(*flat))


def set_training(model, flag=True):
    return model.train(flag)


class _SafeUnpickler(pickle.Unpickler):
    """Only plain data (dict, list, tuple, bytes, str, numbers) can be loaded: a model file can't run code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError("refusing to load %s.%s from a torchlet file" % (module, name))


def _write(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)  # an interrupted save never destroys the previous file


def _read(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def save(module, path):
    _write(module.state_dict(), path)


def load(module, path):
    st = _read(path)
    if isinstance(st, list):  # v0.6 file
        module.load_state(st)
    else:
        module.load_state_dict(st)


def save_checkpoint(path, model, optimizer=None, scheduler=None, **extra):
    """Everything needed to resume training. extra: plain values such as step=100."""
    ck = {"model": model.state_dict(), "extra": extra}
    if optimizer is not None:
        ck["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        ck["scheduler"] = scheduler.state_dict()
    _write(ck, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Restores a save_checkpoint file and returns the extra values."""
    ck = _read(path)
    model.load_state_dict(ck["model"])
    for name, obj in (("optimizer", optimizer), ("scheduler", scheduler)):
        if obj is not None:
            if name not in ck:
                raise KeyError("checkpoint has no %s state" % name)
            obj.load_state_dict(ck[name])
    return ck["extra"]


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

    def project(self, h):
        """h @ W.T: the tied output head."""
        return K.linear_t(h, self.W)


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


class Conv2d(Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, bias=True):
        s = 1.0 / math.sqrt(cin * k * k)
        self.W = rand(cout, cin, k, k, lo=-s, hi=s, requires_grad=True)
        self.b = rand(cout, lo=-s, hi=s, requires_grad=True) if bias else zeros(cout)
        self.stride, self.padding = stride, padding

    def forward(self, x):
        return K.conv2d(x, self.W, self.b, self.stride, self.padding)


class MaxPool2d(Module):
    def __init__(self, k, stride=None, padding=0):
        self.k, self.stride, self.padding = k, stride or k, padding

    def forward(self, x):
        return K.max_pool2d(x, self.k, self.stride, self.padding)


class AvgPool2d(MaxPool2d):
    def forward(self, x):
        return K.avg_pool2d(x, self.k, self.stride, self.padding)


class Flatten(Module):
    def __init__(self, start_dim=1):
        self.start_dim = start_dim

    def forward(self, x):
        return x.flatten(self.start_dim)


class BatchNorm(Module):
    """Normalizes over every dim except dim 1: works on (N, C), (N, C, L) and (N, C, H, W)."""
    _buffers = ("running_mean", "running_var")

    def __init__(self, c, eps=1e-5, momentum=0.1):
        self.g = ones(c, requires_grad=True)
        self.b = zeros(c, requires_grad=True)
        self.running_mean, self.running_var = zeros(c), ones(c)
        self.eps, self.momentum = eps, momentum
        self.training = True

    def forward(self, x):
        return K.batch_norm(x, self.g, self.b, self.running_mean, self.running_var,
                            self.training, self.momentum, self.eps)


BatchNorm1d = BatchNorm2d = BatchNorm


class CausalSelfAttention(Module):
    """Multi-head causal flash attention; optional RoPE; supports padding (lens) and a KV cache.
    n_kv < H gives grouped-query attention: query heads share fewer key/value heads."""

    def __init__(self, C, H, rope=False, bias=True, rope_base=10000.0, n_kv=None):
        n_kv = n_kv or H
        if C % H or H % n_kv:
            raise ValueError("need C divisible by H, and H divisible by n_kv")
        self.H, self.G, self.rope, self.rope_base = H, n_kv, rope, rope_base
        self.kv_width = n_kv * (C // H)
        self.q = Linear(C, C, bias)
        self.k, self.v = Linear(C, self.kv_width, bias), Linear(C, self.kv_width, bias)
        self.proj = Linear(C, C, bias)

    def _qkv(self, x, B, T, pos0):
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.rope:
            q = K.rope(q, B, T, self.H, pos0, self.rope_base)
            k = K.rope(k, B, T, self.G, pos0, self.rope_base)
        return q, k, v

    def forward(self, x, B, T, lens=None):
        q, k, v = self._qkv(x, B, T, 0)
        return self.proj(K.flash_attention(q, k, v, B, self.H, T, T, True, lens))

    def forward_cached(self, x, B, n, cache, pos0, starts=None):
        q, k, v = self._qkv(x, B, n, pos0)
        cache.append(k, v, n)
        return self.proj(cache.attend(q, self.H, n, starts))
