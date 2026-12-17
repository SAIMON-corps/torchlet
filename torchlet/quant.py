"""Weight quantization for inference (smaller models; activations stay fp32).
    ml.quantize(model, "int8")          # "fp16", "fp8", "fp6", "int8", "int4"
    model.memory_bytes(); ml.save(model, "m-int8.tl")
To load a quantized file: build the same model, call quantize() with the same format, then ml.load()."""
import ctypes as C
from . import _core as K
from ._core import Tensor, _lib, _err, _ints
from .nn import Module, Linear, Embedding

FORMATS = {"fp16": 0, "fp8": 1, "fp6": 2, "int8": 3, "int4": 4}


class QuantWeight:
    """A compressed (N, K) matrix. group: how many weights share one scale (0 = format default)."""
    is_quantized = True

    def __init__(self, weight, fmt, group=0, transpose=False):
        if fmt not in FORMATS:
            raise ValueError("format must be one of %s" % ", ".join(FORMATS))
        R, Cc = weight.shape
        self.fmt, self.group = fmt, int(group or 0)
        self.N, self.K = (Cc, R) if transpose else (R, Cc)
        self._h = _lib.mt_q_create(weight._h, FORMATS[fmt], self.group, int(transpose))
        if not self._h:
            raise _err()

    def __del__(self):
        try:
            _lib.mt_q_free(self._h)
        except Exception:
            pass

    def nbytes(self):
        return _lib.mt_q_bytes(self._h)

    def dense(self):
        """The decoded fp32 (N, K) matrix."""
        return Tensor(_lib.mt_q_dense(self._h))

    def record(self):
        buf = C.create_string_buffer(self.nbytes())
        _lib.mt_q_export(self._h, buf)
        return ("q", self.fmt, (self.N, self.K), self.group, buf.raw[:self.nbytes()])

    def check(self, name, rec):
        if rec[0] != "q" or rec[1] != self.fmt or tuple(rec[2]) != (self.N, self.K) or rec[3] != self.group \
                or len(rec[4]) != self.nbytes():
            raise ValueError("quantized weight mismatch for %s (same model and format needed)" % name)

    def load(self, rec):
        if _lib.mt_q_import(self._h, rec[4], len(rec[4])) != 0:
            raise _err()


class QLinear(Module):
    def __init__(self, lin, fmt, group=0):
        self.Wq = QuantWeight(lin.W, fmt, group, transpose=True)  # stored as (out, in)
        self.b = lin.b
        if self.b is not None:
            self.b.requires_grad_(False)

    def forward(self, x):
        y = Tensor(_lib.mt_q_linear(x._h, self.Wq._h))
        return y + self.b if self.b is not None else y


class QEmbedding(Module):
    def __init__(self, emb, fmt, group=0):
        self.Wq = QuantWeight(emb.W, fmt, group)

    def forward(self, ids):
        arr, n = _ints(ids)
        return Tensor(_lib.mt_q_embed(self.Wq._h, arr, n))

    def project(self, h):
        return Tensor(_lib.mt_q_linear(h._h, self.Wq._h))


def _replace(module, convert, prefix="", seen=None):
    """Swap child modules in place; convert(name, child) returns a replacement or None."""
    seen = {} if seen is None else seen
    for key, val in list(vars(module).items()):
        holder = val if isinstance(val, list) else None
        children = enumerate(val) if isinstance(val, (list, tuple)) else [(None, val)]
        for i, child in list(children):
            if not isinstance(child, Module):
                continue
            name = prefix + key + ("" if i is None else ".%d" % i)
            if id(child) not in seen:
                new = convert(name, child)
                if new is None:
                    _replace(child, convert, name + ".", seen)
                    new = child
                seen[id(child)] = new
            if holder is not None:
                holder[i] = seen[id(child)]
            elif i is None:
                setattr(module, key, seen[id(child)])
    return module


def quantize(model, fmt="int8", group=0, embeddings=True, skip=()):
    """Converts Linear (and Embedding) weights of `model` in place and frees the fp32 copies.
    skip: substrings of module names to keep in fp32, e.g. skip=("head",)."""
    if fmt not in FORMATS:
        raise ValueError("format must be one of %s" % ", ".join(FORMATS))

    def convert(name, m):
        if any(s in name for s in skip):
            return None
        if name.split(".")[-1] == "router":  # MoE routers stay fp32: rounding them changes the routing
            return m
        if type(m) is Linear:
            return QLinear(m, fmt, group)
        if embeddings and type(m) is Embedding:
            return QEmbedding(m, fmt, group)
        return None

    _replace(model, convert)
    model.__dict__.setdefault("_growth", []).append(("quantize", dict(fmt=fmt, group=group, embeddings=embeddings, skip=list(skip))))
    return model.eval()  # call model.train() again to train with a frozen quantized base


def quantize_checked(model, fmt, evaluate_fn, max_rel=0.01, backup=None, **kw):
    """quantize() and measure the cost: evaluate_fn(model) -> loss before and after.
    backup: optional path; the fp32 model is saved there first (ml.load into a fresh model to undo).
    Returns {"before", "after", "rel", "ok"} where ok means the loss rose by at most max_rel (relative)."""
    from .nn import save
    before = evaluate_fn(model)
    if backup:
        save(model, backup)
    quantize(model, fmt, **kw)
    after = evaluate_fn(model)
    rel = (after - before) / max(abs(before), 1e-12)
    return {"before": before, "after": after, "rel": rel, "ok": rel <= max_rel}
