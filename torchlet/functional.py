"""Functional API, like torch.nn.functional:  F = ml.nn.functional;  F.mse_loss(pred, target), F.softmax(x, -1), ...
Losses take reduction="mean" | "sum" | "none". Class targets are plain lists of ints (or a tensor holding ints)."""
import math
from . import _core as K
from ._core import Tensor, tensor, full, zeros, ones, cat, stack
from . import _ops
from ._ops import where


def _ids(t):
    return [int(round(v)) for v in t.reshape(t.numel()).tolist()] if isinstance(t, Tensor) else [int(v) for v in t]


def _red(l, reduction):
    if reduction == "mean":
        return l.mean()
    if reduction == "sum":
        return l.sum()
    if reduction == "none":
        return l
    raise ValueError("reduction must be 'mean', 'sum' or 'none'")


# ---- activations ----
relu = lambda x: x.relu()
gelu = lambda x: x.gelu()
silu = lambda x: x.silu()
sigmoid = lambda x: x.sigmoid()
tanh = lambda x: x.tanh()
softplus = lambda x: x.softplus()
mish = lambda x: x.mish()
elu = lambda x, alpha=1.0: x.elu(alpha)
leaky_relu = lambda x, negative_slope=0.01: x.leaky_relu(negative_slope)
relu6 = lambda x: x.relu6()
hardtanh = lambda x, min_val=-1.0, max_val=1.0: x.hardtanh(min_val, max_val)
hardswish = lambda x: x.hardswish()
hardsigmoid = lambda x: x.hardsigmoid()
softsign = lambda x: x / (x.abs() + 1.0)
selu = lambda x: 1.0507009873554805 * x.elu(1.6732632423543772)
softmax = lambda x, dim=-1: x.softmax(dim)
log_softmax = lambda x, dim=-1: x.log_softmax(dim)
dropout = K.dropout
layer_norm_ = K.layer_norm
rms_norm = K.rms_norm
embedding = K.embedding
swiglu = K.swiglu


def glu(x, dim=-1):
    a, b = x.chunk(2, dim)
    return a * b.sigmoid()


def layer_norm(x, g, b, eps=1e-5):
    return K.layer_norm(x, g, b, eps)


def linear(x, w, b=None):
    """x @ w.T + b with w of shape (out, in), like torch (torchlet's own Linear stores (in, out))."""
    y = K.linear_t(x, w)
    return y + b if b is not None else y


def normalize(x, p=2, dim=1, eps=1e-12):
    return x / x.norm(p, dim, keepdim=True).clamp(min=eps)


def one_hot(target, num_classes):
    ids = _ids(target)
    return tensor([[1.0 if j == t else 0.0 for j in range(num_classes)] for t in ids])


def cosine_similarity(a, b, dim=1, eps=1e-8):
    return (a * b).sum(dim) / (a.norm(2, dim) * b.norm(2, dim)).clamp(min=eps)


def pad(x, pad, mode="constant", value=0.0):
    """pad = (left, right, top, bottom, ...) starting from the last dim, like torch."""
    if mode != "constant":
        raise NotImplementedError("only constant padding")
    for i in range(0, len(pad), 2):
        d = x.ndim - 1 - i // 2
        for amount, before in ((pad[i], True), (pad[i + 1], False)):
            if amount < 0:
                n = x.shape[d]
                x = x.narrow(d, -amount, n + amount) if before else x.narrow(d, 0, n + amount)
            elif amount > 0:
                shape = list(x.shape)
                shape[d] = amount
                block = full(*shape, value=value)
                x = cat([block, x], d) if before else cat([x, block], d)
    return x


def interpolate(x, size=None, scale_factor=None, mode="nearest"):
    """Nearest-neighbour resize of the last 1 or 2 dims of (N, C, L) / (N, C, H, W)."""
    if mode != "nearest":
        raise NotImplementedError("only mode='nearest'")
    nsp = x.ndim - 2
    if nsp not in (1, 2):
        raise ValueError("interpolate: need (N, C, L) or (N, C, H, W)")
    for k in range(nsp):
        n = x.shape[2 + k]
        if size is not None:
            m = size if isinstance(size, int) else size[k]
            idx = [min(n - 1, (i * n) // m) for i in range(m)]
        else:
            f = scale_factor if not isinstance(scale_factor, (tuple, list)) else scale_factor[k]
            m = int(math.floor(n * f))
            idx = [min(n - 1, int(i / f)) for i in range(m)]
        x = x.index_select(2 + k, idx)
    return x


def adaptive_avg_pool2d(x, output_size):
    oh, ow = (output_size, output_size) if isinstance(output_size, int) else output_size
    N, Cc, H, W = x.shape
    if (oh, ow) == (1, 1):
        return x.mean((2, 3)).reshape(N, Cc, 1, 1)
    cells = []
    for i in range(oh):
        h0, h1 = (i * H) // oh, -((-(i + 1) * H) // oh)
        for j in range(ow):
            w0, w1 = (j * W) // ow, -((-(j + 1) * W) // ow)
            cells.append(x.narrow(2, h0, h1 - h0).narrow(3, w0, w1 - w0).mean((2, 3)))
    return stack(cells, 2).reshape(N, Cc, oh, ow)


def adaptive_max_pool2d(x, output_size):
    oh, ow = (output_size, output_size) if isinstance(output_size, int) else output_size
    N, Cc, H, W = x.shape
    cells = []
    for i in range(oh):
        h0, h1 = (i * H) // oh, -((-(i + 1) * H) // oh)
        for j in range(ow):
            w0, w1 = (j * W) // ow, -((-(j + 1) * W) // ow)
            cells.append(x.narrow(2, h0, h1 - h0).narrow(3, w0, w1 - w0).amax((2, 3)))
    return stack(cells, 2).reshape(N, Cc, oh, ow)


# ---- losses ----
def mse_loss(input, target, reduction="mean"):
    d = input - target
    return _red(d * d, reduction)


def l1_loss(input, target, reduction="mean"):
    return _red((input - target).abs(), reduction)


def smooth_l1_loss(input, target, beta=1.0, reduction="mean"):
    d = (input - target).abs()
    if beta == 0:
        return _red(d, reduction)
    return _red(where(d < beta, d * d * (0.5 / beta), d - 0.5 * beta), reduction)


def huber_loss(input, target, delta=1.0, reduction="mean"):
    d = (input - target).abs()
    return _red(where(d <= delta, d * d * 0.5, (d - 0.5 * delta) * delta), reduction)


def binary_cross_entropy(input, target, weight=None, reduction="mean"):
    """input: probabilities in [0, 1]. Logs are clamped at -100 like torch."""
    l = -(target * input.log().clamp(min=-100.0) + (1.0 - target) * (1.0 - input).log().clamp(min=-100.0))
    if weight is not None:
        l = l * weight
    return _red(l, reduction)


def binary_cross_entropy_with_logits(input, target, weight=None, pos_weight=None, reduction="mean"):
    soft = (-input.abs()).exp().log1p()  # log(1 + exp(-|x|))
    if pos_weight is None:
        l = input.clamp(min=0.0) - input * target + soft
    else:
        l = (1.0 - target) * input + (1.0 + (pos_weight - 1.0) * target) * (soft + (-input).clamp(min=0.0))
    if weight is not None:
        l = l * weight
    return _red(l, reduction)


def nll_loss(input, target, weight=None, ignore_index=-100, reduction="mean"):
    """input: log-probabilities (N, C) or (N, C, ...); target: class ids."""
    if input.ndim > 2:
        input = input.movedim(1, -1)
    C = input.shape[-1]
    input = input.reshape(input.numel() // C, C)
    ids = _ids(target)
    if len(ids) != input.shape[0]:
        raise ValueError("nll_loss: %d targets for %d rows" % (len(ids), input.shape[0]))
    for t in ids:
        if t != ignore_index and not 0 <= t < C:
            raise ValueError("nll_loss: target %d out of range" % t)
    safe = [[t if t != ignore_index else 0] for t in ids]
    picked = input.gather(1, safe).reshape(len(ids))
    w = [0.0 if t == ignore_index else (1.0 if weight is None else float(weight.tolist()[t] if isinstance(weight, Tensor) else weight[t])) for t in ids]
    l = -picked * tensor(w)
    if reduction == "mean":
        return l.sum() * (1.0 / max(sum(w), 1e-12))
    return _red(l, reduction)


def cross_entropy(logits, target, ignore_index=-100, reduction="mean", label_smoothing=0.0, weight=None):
    """logits (N, C) or (N, C, d1, ...) like torch. target: class ids (flat list / tensor of ints), or a tensor of
    class probabilities with the shape of logits.
    Plain case (no smoothing / weights, mean) runs the fused C++ kernel."""
    if isinstance(target, Tensor) and target.shape == logits.shape and target.ndim >= 2:
        logp = logits.log_softmax(-1)
        l = -(target * logp).sum(-1)
        if label_smoothing:
            l = (1 - label_smoothing) * l - label_smoothing * logp.mean(-1)
        return _red(l, reduction)
    if logits.ndim > 2:
        logits = logits.movedim(1, -1)  # (N, C, d1, ...) like torch: classes on dim 1
        logits = logits.reshape(logits.numel() // logits.shape[-1], logits.shape[-1])
    if label_smoothing == 0 and weight is None and reduction == "mean":
        return K.cross_entropy(logits, _ids(target), ignore_index)
    logp = logits.log_softmax(-1)
    nll = nll_loss(logp, target, weight, ignore_index, reduction)
    if not label_smoothing:
        return nll
    ids = _ids(target)
    keep = [0.0 if t == ignore_index else 1.0 for t in ids]
    smooth = -logp.mean(-1) * tensor(keep)
    smooth = smooth.sum() * (1.0 / max(sum(keep), 1.0)) if reduction == "mean" else _red(smooth, reduction)
    return nll * (1.0 - label_smoothing) + smooth * label_smoothing


def kl_div(input, target, reduction="mean", log_target=False):
    """input: log-probabilities; target: probabilities (or log-probabilities with log_target=True)."""
    if log_target:
        l = target.exp() * (target - input)
    else:
        l = where(target > 0, target * (target.clamp(min=1e-38).log() - input), 0.0)
    if reduction == "batchmean":
        return l.sum() * (1.0 / input.shape[0])
    return _red(l, reduction)


def scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=None):
    """q (..., Tq, d), k / v (..., Tk, d). attn_mask: a mask holding only 0 / 1 means keep / drop (bool style);
    any other float mask is added to the scores (use -inf to block)."""
    lead = q.shape[:-2]
    Tq, d = q.shape[-2:]
    Tk = k.shape[-2]
    q3, k3, v3 = (t.reshape([-1] + list(t.shape[-2:])) for t in (q, k, v))
    s = (q3 @ k3.permute(0, 2, 1)) * (scale if scale is not None else 1.0 / math.sqrt(d))
    if is_causal:
        s = s.masked_fill(_ops.triu(ones(Tq, Tk), 1 + Tk - Tq) > 0, float("-inf"))
    if attn_mask is not None:
        m = attn_mask.reshape([-1, Tq, Tk]) if attn_mask.ndim > 2 else attn_mask
        s = s.masked_fill(m.eq(0.0), float("-inf")) if _is_bool_mask(attn_mask) else s + m
    out = s.softmax(-1) @ v3
    return out.reshape(list(lead) + [Tq, v.shape[-1]])


def _is_bool_mask(m):
    vals = set(m.reshape(m.numel()).tolist())
    return vals <= {0.0, 1.0}
