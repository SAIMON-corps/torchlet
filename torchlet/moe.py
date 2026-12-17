"""Mixture of Experts.

    model = ml.Llama(256, C=128, H=4, layers=4, moe=dict(n_experts=8, top_k=2))   # MoE instead of the MLP
    ml.fit(model, data, ...)                   # the balance losses are added automatically
    print(ml.moe_usage(model))                 # share of tokens each expert gets

Options (MoE(...) or the moe=dict(...) of GPT / Llama):
    n_experts, top_k     how many experts, how many per token
    router               "softmax" (Mixtral) or "sigmoid" (DeepSeek-V3, with a balancing bias)
    n_shared             experts every token goes through
    aux_weight           load-balancing loss            z_weight   router z-loss
    noise                noise added to router logits while training
    capacity_factor      cap on tokens per expert while training (None = no cap)
    hidden, mlp, bias    size and type of each expert ("swiglu" or "gelu")

ml.upcycle_moe(dense_model, ...) turns a trained dense model (or several) into an MoE."""
import ctypes as C
import math
from . import _core as K
from ._core import Tensor, _lib, _vp, _pi, _ints, randn, zeros
from .nn import Module, Linear


class FeedForward(Module):
    def __init__(self, C_, hidden=None, mlp="swiglu", bias=False):
        self.kind = mlp
        if mlp == "swiglu":
            hidden = hidden or ((int(8 * C_ / 3) + 7) // 8) * 8
            self.gate, self.up, self.down = Linear(C_, hidden, bias), Linear(C_, hidden, bias), Linear(hidden, C_, bias)
        elif mlp == "gelu":
            hidden = hidden or 4 * C_
            self.fc1, self.fc2 = Linear(C_, hidden, bias), Linear(hidden, C_, bias)
        else:
            raise ValueError("mlp must be 'swiglu' or 'gelu'")

    def forward(self, x):
        if self.kind == "swiglu":
            return self.down(K.swiglu(self.gate(x), self.up(x)))
        return self.fc2(self.fc1(x).gelu())

    def plain_weights(self):
        """(wg, bg, wu, bu, wd, bd) when every layer is an ordinary fp32 Linear, else None."""
        layers = (self.gate, self.up, self.down) if self.kind == "swiglu" else (None, self.fc1, self.fc2)
        out = []
        for l in layers:
            if l is None:
                out += [None, None]
            elif type(l) is Linear:
                out += [l.W, l.b]
            else:
                return None  # LoRA or quantized layer: use the module path
        return out


class MoE(Module):
    _buffers = ("route_bias", "route_ramp")

    def __init__(self, dim, hidden=None, n_experts=8, top_k=2, mlp="swiglu", bias=False, n_shared=0,
                 router="softmax", noise=0.0, capacity_factor=None, aux_weight=0.01, z_weight=0.001,
                 balance_rate=0.001, fused=True):
        if not 1 <= top_k <= n_experts:
            raise ValueError("need 1 <= top_k <= n_experts")
        if router not in ("softmax", "sigmoid"):
            raise ValueError("router must be 'softmax' or 'sigmoid'")
        if capacity_factor is not None and capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")
        self.dim, self.n_experts, self.top_k, self.router_kind = dim, n_experts, top_k, router
        self.router = Linear(dim, n_experts, bias=False)
        self.experts = [FeedForward(dim, hidden, mlp, bias) for _ in range(n_experts)]
        self.shared = [FeedForward(dim, hidden, mlp, bias) for _ in range(n_shared)]
        self.route_bias = zeros(1, n_experts)
        self.route_ramp = zeros(1, n_experts)  # > 0: admit this (new) expert gradually, see ml.grow
        self.noise, self.capacity_factor = noise, capacity_factor
        self.aux_weight, self.z_weight, self.balance_rate = aux_weight, z_weight, balance_rate
        self.fused = fused
        self.training = True
        self._aux = None
        self.reset_usage()

    def reset_usage(self):
        self.usage, self.dropped, self.routed = [0] * self.n_experts, 0, 0

    def _route(self, logits, train):
        """Chosen expert ids, flat (N*top_k), best first."""
        with K.no_grad():
            score = logits.sigmoid() if self.router_kind == "sigmoid" else logits
            _, idx = (score + self.route_bias).topk(self.top_k, 1)  # the bias only steers the choice, never the weights
        return [e for row in idx for e in row]

    def _capacity(self, chosen, logits, valid):
        """1 = keep, 0 = dropped because the expert is full (its best tokens stay)."""
        n_valid = sum(valid)
        cap = max(1, math.ceil(self.capacity_factor * n_valid * self.top_k / self.n_experts))
        rows, k = logits.tolist(), self.top_k
        queue = [[] for _ in range(self.n_experts)]
        for i, e in enumerate(chosen):
            if valid[i // k]:
                queue[e].append((-rows[i // k][e], i))
        kept = [1] * len(chosen)
        for q in queue:
            for _, i in sorted(q)[cap:]:
                kept[i] = 0
        return kept

    def forward(self, x, mask=None):
        """x: (N, dim) or (B, T, dim). mask: N booleans, False = padding (left out of the statistics)."""
        shape = x.shape
        x2 = x if len(shape) == 2 else x.reshape(-1, self.dim)
        N, E, k = x2.shape[0], self.n_experts, self.top_k
        valid = [bool(v) for v in mask] if mask is not None else [True] * N
        if len(valid) != N:
            raise ValueError("mask length must equal the number of tokens")
        train = self.training and K.is_grad_enabled()
        logits = self.router(x2)
        if train and self.noise:
            logits = logits + randn(N, E, scale=self.noise)
        chosen = self._route(logits, train)
        kept = self._capacity(chosen, logits, valid) if train and self.capacity_factor else [1] * len(chosen)
        ids = [e if keep else -1 for e, keep in zip(chosen, kept)]
        a1, n1 = _ints(chosen)
        a2, _ = _ints(kept)
        w = Tensor(_lib.mt_moe_weights(logits._h, a1, a2, k, int(self.router_kind == "sigmoid")))

        weights = [ex.plain_weights() for ex in self.experts] if self.fused else [None]
        arr, _ = _ints(ids)
        if all(p is not None for p in weights):
            flat = (_vp * (6 * E))(*[None if t is None else t._h for p in weights for t in p])
            y = Tensor(_lib.mt_moe_ffn(x2._h, w._h, arr, flat, E))
        else:
            ys = []
            for e, ex in enumerate(self.experts):
                toks = [i // k for i, v in enumerate(ids) if v == e]
                ys.append(ex(x2.index_select(0, toks)) if toks else None)
            hs = (_vp * E)(*[None if t is None else t._h for t in ys])
            y = Tensor(_lib.mt_moe_combine(hs, E, w._h, arr, self.dim))
        for s in self.shared:
            y = y + s(x2)

        # statistics over real (non-padding) tokens
        count = [0] * E
        for i, e in enumerate(chosen):
            if valid[i // k]:
                if kept[i]:
                    count[e] += 1
                    self.usage[e] += 1
                    self.routed += 1
                else:
                    self.dropped += 1
        self._aux = None
        if train and any(valid):
            self._aux = self._losses(logits, chosen, valid)
            if self.router_kind == "sigmoid" and self.balance_rate:
                self._balance(count)
            self._admit()
        return y if len(shape) == 2 else y.reshape(shape)

    def _losses(self, logits, chosen, valid):
        rows = [i for i, v in enumerate(valid) if v]
        lg = logits if len(rows) == len(valid) else logits.index_select(0, rows)
        loss = None
        if self.aux_weight:
            frac = [0.0] * self.n_experts
            for i, e in enumerate(chosen):
                if valid[i // self.top_k]:
                    frac[e] += 1.0 / (len(rows) * self.top_k)
            mean_p = lg.softmax().mean(0)
            loss = (mean_p * K.tensor([frac])).sum() * float(self.n_experts) * self.aux_weight
        if self.z_weight:
            z = Tensor(_lib.mt_logsumexp(lg._h))
            zl = (z * z).mean() * self.z_weight
            loss = zl if loss is None else loss + zl
        return loss

    def _admit(self):
        """New experts (route_ramp > 0) start hidden from the router (very negative bias) and are admitted
        step by step: the bias rises by route_ramp per training step until it reaches 0."""
        ramp = self.route_ramp.tolist()[0]
        if not any(r > 0 for r in ramp):
            return
        new = [min(0.0, b + r) if r > 0 else b for b, r in zip(self.route_bias.tolist()[0], ramp)]
        _lib.mt_copy_in(self.route_bias._h, (C.c_float * self.n_experts)(*new))
        if all(b >= 0 for b, r in zip(new, ramp) if r > 0):  # everyone admitted: stop ramping
            _lib.mt_copy_in(self.route_ramp._h, (C.c_float * self.n_experts)(*([0.0] * self.n_experts)))

    def _balance(self, count):
        """DeepSeek-V3: lower the bias of busy experts, raise it for idle ones."""
        total = sum(count) or 1
        new = []
        for b, c in zip(self.route_bias.tolist()[0], count):
            diff = c / total - 1.0 / self.n_experts
            new.append(b - self.balance_rate * ((diff > 0) - (diff < 0)))
        _lib.mt_copy_in(self.route_bias._h, (C.c_float * self.n_experts)(*new))


def moe_layers(model):
    return [(name, m) for name, m in model.named_modules() if isinstance(m, MoE)]


def aux_loss(model):
    """Sum of the balance losses from the last forward pass (None if the model has none)."""
    total = None
    for _, m in moe_layers(model):
        if m._aux is not None:
            total = m._aux if total is None else total + m._aux
            m._aux = None
    return total


def moe_usage(model, reset=False):
    """Per MoE layer: share of tokens given to each expert, and share dropped by the capacity cap."""
    out = {}
    for name, m in moe_layers(model):
        total = m.routed + m.dropped
        out[name] = {"share": [u / max(1, m.routed) for u in m.usage], "dropped": m.dropped / max(1, total)}
        if reset:
            m.reset_usage()
    return out


def freeze_experts(model, frozen=True):
    """Freeze (or unfreeze) the expert weights, e.g. to train only the router after upcycling."""
    for _, m in moe_layers(model):
        for ex in m.experts:
            for name, t, is_buffer in ex._walk("", set()):
                if isinstance(t, Tensor):
                    t.requires_grad_(not frozen)


def _copy(dst, src, jitter):
    C.memmove(_lib.mt_data(dst._h), _lib.mt_data(src._h), src.numel() * 4)
    if jitter:
        new = dst + randn(*dst.shape, scale=jitter)
        C.memmove(_lib.mt_data(dst._h), _lib.mt_data(new._h), dst.numel() * 4)


def upcycle_moe(model, n_experts=4, top_k=2, sources=None, jitter=0.0, **options):
    """Replaces every dense MLP of a GPT / Llama with an MoE, in place.
    With no sources each expert starts as a copy of the dense MLP (same outputs as before).
    sources: a list of models with the same shape; expert i is copied from sources[i] (merging
    separately trained models; their other weights are not merged)."""
    if sources is not None:
        n_experts = len(sources)
    for li, blk in enumerate(model.blocks):
        if getattr(blk, "moe", None) is not None:
            raise ValueError("this model already uses MoE")
        kind = blk.mlp_kind
        names = ("gate", "up", "down") if kind == "swiglu" else ("fc1", "fc2")
        first = getattr(blk, names[0])
        if type(first) is not Linear:
            raise ValueError("upcycle needs plain fp32 layers (merge LoRA first, quantize afterwards)")
        dim, hidden = first.W.shape
        moe = MoE(dim, hidden, n_experts, top_k, mlp=kind, bias=first.b is not None, **options)
        for e, ex in enumerate(moe.experts):
            src = blk if sources is None else sources[e].blocks[li]
            for n in names:
                s, d = getattr(src, n), getattr(ex, n)
                with K.no_grad():
                    _copy(d.W, s.W, jitter)
                    if d.b is not None:
                        _copy(d.b, s.b, jitter)
        for n in names:
            delattr(blk, n)
        blk.moe = moe
    return model
