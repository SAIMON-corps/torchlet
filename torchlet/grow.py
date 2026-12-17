"""Progressive growing: make a trained model bigger without losing what it learned.

    ml.grow.add_experts(model, 1)            # new routed expert in every MoE layer, admitted gradually
    ml.grow.add_shared_expert(model, 128)    # new always-on expert (starts as exactly 0)
    ml.grow.add_blocks(model, 1)             # new transformer block that starts as the identity
    ml.grow.widen_experts(model, 32)         # wider FFNs (fp32 models)
    ml.grow.freeze_base(model)               # train only the new parts + routers (+ LoRA)
    ml.grow.param_counts(model)              # total / trainable / active parameters

Every change starts function-preserving: new output projections are zero, so the grown model gives the
same outputs as before until training moves it (new routed experts are additionally hidden from the
router and admitted step by step, see add_experts).  The structure changes are logged in
model._growth, saved by ml.fit in its checkpoints, and replayed by ml.grow.build(), so a run can be
resumed, rolled back, or rebuilt in a fresh process:

    model = ml.grow.build(lambda: ml.Llama(1024, C=192, ...), "phase2.ckpt")

Works on quantized models: the quantized base stays frozen and compressed, the new parts are plain fp32."""
import ctypes as C
import os
from . import _core as K
from ._core import Tensor, _lib, zeros, rand, randn
from .nn import Module, Linear, Embedding, RMSNorm, _read
from .moe import MoE, FeedForward, moe_layers


# ------------------------------------------------------------------------------------------ helpers
def _log(model, op, **kw):
    model.__dict__.setdefault("_growth", []).append((op, kw))


def history(model):
    """The structure changes applied to this model, in order: [(op, options), ...]."""
    return list(model.__dict__.get("_growth", []))


def _new(model, prefix):
    model.__dict__.setdefault("_new_prefixes", []).append(prefix)


def _set(t, values):
    n = t.numel()
    arr = values if isinstance(values, C.Array) else (C.c_float * n)(*values)
    _lib.mt_copy_in(t._h, arr)


def _zero(t):
    _set(t, (C.c_float * t.numel())())


def _cat(parts, dim):
    with K.no_grad():
        out = K.cat(parts, dim)
    return out.requires_grad_(True)


def _blocks(model):
    if not hasattr(model, "blocks"):
        raise ValueError("expected a GPT / Llama model")
    return model.blocks


def _hidden(ff):
    """Hidden width of a FeedForward (plain or quantized)."""
    layer = ff.gate if ff.kind == "swiglu" else ff.fc1
    return layer.W.shape[1] if type(layer) is Linear else layer.Wq.N if hasattr(layer, "Wq") else layer.base.W.shape[1]


def _bias_of(layer):
    layer = getattr(layer, "base", layer)  # LoRA wrapper
    return getattr(layer, "b", None) is not None


def _out_layer(ff):
    return ff.down if ff.kind == "swiglu" else ff.fc2


def _zero_output(ff):
    """Make a FeedForward output exactly 0 (its last projection and bias are zero)."""
    layer = _out_layer(ff)
    _zero(layer.W)
    if layer.b is not None:
        _zero(layer.b)


def _new_ff(dim, hidden, kind, bias):
    ff = FeedForward(dim, hidden, kind, bias)
    _zero_output(ff)
    return ff


# ------------------------------------------------------------------------------------------ growing
def add_experts(model, n=1, hidden=None, ramp_steps=500, hold=20.0):
    """Adds n routed experts to every MoE layer.
    The new expert's last projection is zero (output exactly 0).  Its router column is small noise and
    its router bias starts at -hold, so the router cannot pick it and the model's outputs are unchanged;
    during training the bias rises by hold/ramp_steps per step and the expert is admitted gradually
    (sigmoid routers then balance it automatically).  Keep the routers trainable (freeze_base does)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    layers = [(i, b.moe) for i, b in enumerate(_blocks(model)) if getattr(b, "moe", None) is not None]
    if not layers:
        raise ValueError("this model has no MoE layers (see ml.upcycle_moe)")
    for i, moe in layers:
        h = hidden or _hidden(moe.experts[0])
        kind = moe.experts[0].kind
        bias = _bias_of(moe.experts[0].gate if kind == "swiglu" else moe.experts[0].fc1)
        old = moe.n_experts
        for j in range(n):
            moe.experts.append(_new_ff(moe.dim, h, kind, bias))
            _new(model, "blocks.%d.moe.experts.%d" % (i, old + j))
        with K.no_grad():
            cols = randn(moe.dim, n, scale=0.02)
        moe.router.W = _cat([moe.router.W, cols], 1)
        with K.no_grad():
            moe.route_bias = K.cat([moe.route_bias, K.full(1, n, value=-float(hold))], 1)
            moe.route_ramp = K.cat([moe.route_ramp, K.full(1, n, value=float(hold) / max(1, ramp_steps))], 1)
        moe.n_experts = old + n
        moe.reset_usage()
    _log(model, "add_experts", n=n, hidden=hidden, ramp_steps=ramp_steps, hold=hold)
    return model


def add_shared_expert(model, hidden, n=1):
    """Adds n always-on (shared) experts of the given hidden width to every MoE layer.
    Starts as exactly 0, never touches the router: the safest way to add capacity to a frozen model."""
    layers = [(i, b.moe) for i, b in enumerate(_blocks(model)) if getattr(b, "moe", None) is not None]
    if not layers:
        raise ValueError("this model has no MoE layers (see ml.upcycle_moe)")
    for i, moe in layers:
        kind = moe.experts[0].kind
        bias = _bias_of(moe.experts[0].gate if kind == "swiglu" else moe.experts[0].fc1)
        for _ in range(n):
            moe.shared.append(_new_ff(moe.dim, hidden, kind, bias))
            _new(model, "blocks.%d.moe.shared.%d" % (i, len(moe.shared) - 1))
    _log(model, "add_shared_expert", hidden=hidden, n=n)
    return model


def _config_of(model, blk):
    norm = "rms" if isinstance(blk.ln1, RMSNorm) else "layer"
    moe = None
    hidden = None
    if getattr(blk, "moe", None) is not None:
        m = blk.moe
        moe = dict(n_experts=m.n_experts, top_k=m.top_k, router=m.router_kind, n_shared=len(m.shared), noise=m.noise,
                   capacity_factor=m.capacity_factor, aux_weight=m.aux_weight, z_weight=m.z_weight,
                   balance_rate=m.balance_rate, fused=m.fused)
        hidden = _hidden(m.experts[0])
        kind = m.experts[0].kind
    else:
        kind = blk.mlp_kind
        layer = blk.gate if kind == "swiglu" else blk.fc1
        hidden = layer.W.shape[1] if type(layer) is Linear else layer.Wq.N
    bias = _bias_of(blk.attn.q)
    return dict(norm=norm, mlp=kind, rope=blk.attn.rope, bias=bias, hidden=hidden, n_kv=blk.attn.G, moe=moe)


def add_blocks(model, n=1, at=None):
    """Inserts n new transformer blocks (copying the shape of the last block) that start as the
    identity: attention and FFN output projections are zero.  at = index to insert at (default: the end,
    before the final norm)."""
    from .models import Block
    blocks = _blocks(model)
    cfg = _config_of(model, blocks[-1])
    at = len(blocks) if at is None else int(at)
    for j in range(n):
        blk = Block(model.C, model.H, **cfg)
        _zero(blk.attn.proj.W)
        if blk.attn.proj.b is not None:
            _zero(blk.attn.proj.b)
        if blk.moe is not None:
            for ff in blk.moe.experts + blk.moe.shared:
                _zero_output(ff)
        else:
            layer = blk.down if blk.mlp_kind == "swiglu" else blk.fc2
            _zero(layer.W)
            if layer.b is not None:
                _zero(layer.b)
        blocks.insert(at + j, blk)
    # names of later blocks shifted: re-index the "new" prefixes of earlier growth
    model.__dict__["_new_prefixes"] = [_shift(p, at, n) for p in model.__dict__.get("_new_prefixes", [])]
    for j in range(n):
        _new(model, "blocks.%d" % (at + j))
    _log(model, "add_blocks", n=n, at=at)
    return model


def _shift(prefix, at, n):
    parts = prefix.split(".")
    if parts[0] == "blocks" and len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= at:
        parts[1] = str(int(parts[1]) + n)
    return ".".join(parts)


def _widen(ff, extra, names):
    """ff has the layers in `names` ((gate, up, down) or (fc1, fc2)); new hidden units start with a zero output."""
    first = getattr(ff, names[0])
    if type(first) is not Linear:
        raise ValueError("widen needs plain fp32 layers (use add_shared_expert on a quantized model)")
    fin = first.W.shape[0]
    s = 1.0 / (fin ** 0.5)
    for nm in names[:-1]:
        lin = getattr(ff, nm)
        with K.no_grad():
            cols = rand(fin, extra, lo=-s, hi=s)
        lin.W = _cat([lin.W, cols], 1)
        if lin.b is not None:
            lin.b = _cat([lin.b, zeros(1, extra)], 1)
    out = getattr(ff, names[-1])
    out.W = _cat([out.W, zeros(extra, out.W.shape[1])], 0)


def widen_experts(model, extra):
    """Makes every FFN (dense MLPs, MoE experts and shared experts) `extra` hidden units wider.  New units
    have zero output weights, so outputs are unchanged.  fp32 models only; the whole FFN stays trainable."""
    for blk in _blocks(model):
        if getattr(blk, "moe", None) is not None:
            for ff in blk.moe.experts + blk.moe.shared:
                _widen(ff, extra, ("gate", "up", "down") if ff.kind == "swiglu" else ("fc1", "fc2"))
        else:
            _widen(blk, extra, ("gate", "up", "down") if blk.mlp_kind == "swiglu" else ("fc1", "fc2"))
    _log(model, "widen_experts", extra=extra)
    return model


# ------------------------------------------------------------------------------------------ freezing / counting
def freeze_base(model, train=("router", "lora_"), new=True):
    """Freezes every weight except: the parts added by the grow functions (new=True), and names containing
    one of the strings in `train` (the routers and LoRA adapters by default).  Quantized weights are always frozen.
    Create the optimizer after this call.  Returns {"trainable": n, "frozen": n}."""
    prefixes = tuple(p + "." for p in model.__dict__.get("_new_prefixes", [])) if new else ()
    t = f = 0
    for name, w, is_buffer in model._walk("", set()):
        if not isinstance(w, Tensor) or is_buffer:
            continue
        keep = name.startswith(prefixes) if prefixes else False
        keep = keep or any(s in name for s in train)
        w.requires_grad_(bool(keep))
        if keep:
            t += w.numel()
        else:
            f += w.numel()
    return {"trainable": t, "frozen": f}


def unfreeze(model):
    for name, w, is_buffer in model._walk("", set()):
        if isinstance(w, Tensor) and not is_buffer:
            w.requires_grad_(True)
    return model


def _numel(w):
    return w.numel() if isinstance(w, Tensor) else w.N * w.K


def param_counts(model):
    """{"total", "trainable", "active", "bytes"}: active counts, per MoE layer, only the top_k routed experts
    (plus shared experts, routers and everything else)."""
    total = trainable = 0
    for name, w, is_buffer in model._walk("", set()):
        if is_buffer:
            continue
        total += _numel(w)
        if isinstance(w, Tensor) and w.requires_grad:
            trainable += _numel(w)
    inactive = 0.0
    for _, m in moe_layers(model):
        sizes = [sum(_numel(w) for _, w, b in ex._walk("", set()) if not b) for ex in m.experts]
        inactive += sum(sizes) - m.top_k * (sum(sizes) / len(sizes))
    return {"total": total, "trainable": trainable, "active": int(round(total - inactive)), "bytes": model.memory_bytes()}


# ------------------------------------------------------------------------------------------ replay / rebuild
def apply(model, log):
    """Replays a growth log (from history(model) or a checkpoint) on a freshly built model."""
    from . import quant, lora
    for op, kw in log:
        if op == "add_experts":
            add_experts(model, **kw)
        elif op == "add_shared_expert":
            add_shared_expert(model, **kw)
        elif op == "add_blocks":
            add_blocks(model, **kw)
        elif op == "widen_experts":
            widen_experts(model, **kw)
        elif op == "quantize":
            quant.quantize(model, **kw)
        elif op == "apply_lora":
            lora.apply_lora(model, **kw)
        elif op == "merge_lora":
            lora.merge_lora(model, **kw)
        else:
            raise ValueError("unknown growth step %r" % op)
    return model


def build(factory, path=None):
    """factory() builds the original (smallest) model.  With a checkpoint path (written by ml.fit or
    ml.save_checkpoint(..., growth=ml.grow.history(model))) the recorded growth steps are replayed and
    the weights loaded: the model comes back exactly as it was saved.  Also the way to roll back."""
    model = factory()
    if path and os.path.exists(path):
        ck = _read(path)
        apply(model, ck.get("extra", {}).get("growth", []))
        model.load_state_dict(ck["model"])
    return model
