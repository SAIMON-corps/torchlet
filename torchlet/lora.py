"""LoRA: freeze the model and train two small matrices per Linear layer.
    ml.apply_lora(model, r=8)
    opt = ml.optim.AdamW8bit(model.parameters(), lr=1e-3)     # only the LoRA weights
    ... train ...
    ml.save_lora(model, "adapter.tl")     # tiny file
    ml.merge_lora(model)                  # fold into the weights"""
import ctypes as C
import math
from . import _core as K
from ._core import _lib, rand, zeros
from .nn import Module, Linear, Dropout, _write, _read
from .quant import QLinear, _replace


class LoRALinear(Module):
    def __init__(self, base, r=8, alpha=None, dropout=0.0):
        if isinstance(base, QLinear):
            fin, fout = base.Wq.K, base.Wq.N
        else:
            fin, fout = base.W.shape
        if r < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        s = 1.0 / math.sqrt(fin)
        self.lora_A = rand(fin, r, lo=-s, hi=s, requires_grad=True)
        self.lora_B = zeros(r, fout, requires_grad=True)  # zero: the model starts unchanged
        self.scale = (alpha if alpha is not None else r) / r
        self.drop = Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A @ self.lora_B) * self.scale


def apply_lora(model, r=8, alpha=None, dropout=0.0, targets=None):
    """targets: substrings of Linear names to adapt, e.g. ("attn.q", "attn.v"); None = every Linear."""
    for p in model.parameters():
        p.requires_grad_(False)
    count = []

    def convert(name, m):
        if isinstance(m, LoRALinear):
            raise ValueError("this model already has LoRA")
        if type(m) is Linear or type(m) is QLinear:
            if targets is None or any(t in name for t in targets):
                count.append(name)
                return LoRALinear(m, r, alpha, dropout)
            return m
        return None

    _replace(model, convert)
    if not count:
        raise ValueError("no Linear layer matched targets")
    model.__dict__.setdefault("_growth", []).append(("apply_lora", dict(r=r, alpha=alpha, dropout=dropout, targets=None if targets is None else list(targets))))
    return model


@K.no_grad()
def merge_lora(model, requantize=True):
    """Adds the LoRA update into the base weights, removes the adapters and unfreezes the plain weights.
    A quantized base is decoded, updated and quantized again in the same format (requantize=True)."""
    def convert(name, m):
        if not isinstance(m, LoRALinear):
            return None
        if isinstance(m.base, QLinear):
            if not requantize:
                raise ValueError("cannot merge LoRA into a quantized layer with requantize=False")
            q = m.base
            dense = q.Wq.dense().transpose(0, 1)  # (in, out)
            tmp = Linear(dense.shape[0], dense.shape[1], bias=False)
            new = dense + (m.lora_A @ m.lora_B) * m.scale
            C.memmove(_lib.mt_data(tmp.W._h), _lib.mt_data(new._h), new.numel() * 4)
            out = QLinear(tmp, q.Wq.fmt, q.Wq.group)
            out.b = q.b
            return out
        W = m.base.W
        new = W + (m.lora_A @ m.lora_B) * m.scale
        C.memmove(_lib.mt_data(W._h), _lib.mt_data(new._h), W.numel() * 4)
        return m.base

    _replace(model, convert)
    for name, t, is_buffer in model._walk("", set()):
        if not is_buffer and not getattr(t, "is_quantized", False):
            t.requires_grad_(True)
    model.__dict__.setdefault("_growth", []).append(("merge_lora", dict(requantize=requantize)))
    return model


def lora_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if k.endswith((".lora_A", ".lora_B"))}


def save_lora(model, path):
    _write(lora_state_dict(model), path)


def load_lora(model, path):
    """Call apply_lora() with the same settings first."""
    st = _read(path)
    want = set(lora_state_dict(model))
    if set(st) != want:
        raise KeyError("adapter file does not match this model's LoRA layers")
    model.load_state_dict(st, strict=False)
