"""Training helpers: batches (fixed windows or variable-length sequences with padding), fit loop."""
import math
import random
import time
from . import _core as K
from . import optim as O
from . import sched as S
from .nn import save


def get_batch(data, B, T, rng=random):
    """Random (inputs, targets) windows from a flat token list; both are flat lists of B*T ids."""
    xs, ys = [], []
    for _ in range(B):
        s = rng.randrange(0, len(data) - T - 1)
        xs += data[s:s + T]
        ys += data[s + 1:s + T + 1]
    return xs, ys


def pad_batch(seqs, pad_id=0, ignore_index=-100, max_len=None):
    """Variable-length sequences -> one padded batch for next-token training.
    Returns (xs, ys, lens, B, T): flat inputs, flat targets (padding = ignore_index so the loss skips it),
    valid input length of each sequence, batch size, padded length. Pass lens to the model."""
    seqs = [list(s)[:max_len + 1] if max_len else list(s) for s in seqs]
    if any(len(s) < 2 for s in seqs):
        raise ValueError("every sequence needs at least 2 tokens")
    T = max(len(s) for s in seqs) - 1
    xs, ys, lens = [], [], []
    for s in seqs:
        n = len(s) - 1
        xs += s[:-1] + [pad_id] * (T - n)
        ys += s[1:] + [ignore_index] * (T - n)
        lens.append(n)
    return xs, ys, lens, len(seqs), T


def cosine_lr(step, total, warmup, lr_max, lr_min=0.0):
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * min(1.0, p)))


def fit(model, data, steps, B, T, lr=3e-3, lr_min=None, warmup=0, clip=1.0, weight_decay=0.0,
        optimizer="adamw", schedule=None, log_every=50, save_path=None, save_every=0, seed=0, pad_id=0):
    """Train `model` and return the loss history.
    data       flat token list (random windows of length T) or a list of token lists (variable length,
               padded automatically, padding ignored by the loss)
    optimizer  "adamw" / "adam" / "sgd" / "lion" / "rmsprop" / "adagrad", or an optimizer object
    schedule   callable opt -> scheduler (default: cosine with `warmup`, ending at lr_min)"""
    rng = random.Random(seed)
    lr_min = lr * 0.1 if lr_min is None else lr_min
    params = model.parameters()
    if isinstance(optimizer, str):
        cls = {"adamw": O.AdamW, "adam": O.Adam, "sgd": O.SGD, "lion": O.Lion, "rmsprop": O.RMSprop, "adagrad": O.Adagrad}[optimizer]
        opt = cls(params, lr=lr, weight_decay=weight_decay)
    else:
        opt = optimizer
    sch = schedule(opt) if schedule else S.Cosine(opt, total=steps, min_lr=lr_min, warmup=warmup)
    seqs = bool(data) and isinstance(data[0], (list, tuple))
    model.train(True)
    losses, t0 = [], time.time()
    for step in range(steps):
        opt.zero_grad()
        if seqs:
            batch = []
            for _ in range(B):
                s = data[rng.randrange(len(data))]
                if len(s) > T + 1:  # random window of at most T+1 tokens
                    st = rng.randrange(0, len(s) - T)
                    s = s[st:st + T + 1]
                batch.append(s)
            xs, ys, lens, Bb, Tb = pad_batch(batch, pad_id)
            logits = model(xs, Bb, Tb, lens)
        else:
            xs, ys = get_batch(data, B, T, rng)
            logits = model(xs, B, T)
        loss = K.cross_entropy(logits, ys)
        loss.backward()
        if clip:
            K.clip_grad_norm(params, clip)
        opt.step()
        sch.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps - 1):
            print("step %d/%d  loss %.4f  lr %.2e  %.1fs" % (step, steps, losses[-1], opt.lr, time.time() - t0))
        if save_path and save_every and (step + 1) % save_every == 0:
            save(model, save_path)
    if save_path:
        save(model, save_path)
    model.train(False)
    return losses
