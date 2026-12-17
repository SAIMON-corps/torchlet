"""Training helpers: batches (fixed windows or variable-length sequences with padding), fit loop."""
import math
import os
import random
import time
from . import _core as K
from . import optim as O
from . import sched as S
from .moe import aux_loss
from .nn import save, save_checkpoint, load_checkpoint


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


def peak_memory_mb():
    """Highest memory this process has used so far, in MB."""
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 1024.0


@K.no_grad()
def evaluate(model, data, B=8, T=None, max_batches=None, train_after=False):
    """Mean next-token loss on held-out data, the same windows every call so numbers are comparable.
    data: flat token list (consecutive windows of T tokens) or a list of token lists."""
    T = T or model.max_T
    model.train(False)
    total, count = 0.0, 0
    if data and isinstance(data[0], (list, tuple)):
        chunks = [data[i:i + B] for i in range(0, len(data), B)]
        batches = [pad_batch([s[:T + 1] for s in c]) for c in chunks]
    else:
        wins = (len(data) - 1) // T
        batches = []
        for i in range(0, wins, B):
            xs, ys, n = [], [], min(B, wins - i)
            for w in range(i, i + n):
                xs += data[w * T:(w + 1) * T]
                ys += data[w * T + 1:(w + 1) * T + 1]
            batches.append((xs, ys, None, n, T))
    for bi, (xs, ys, lens, Bb, Tb) in enumerate(batches):
        if max_batches and bi >= max_batches:
            break
        logits = model(xs, Bb, Tb, lens) if lens else model(xs, Bb, Tb)
        n = sum(1 for y in ys if y >= 0)
        total += K.cross_entropy(logits, ys).item() * n
        count += n
    model.train(train_after)
    return total / max(1, count)


def fit(model, data, steps, B, T, lr=3e-3, lr_min=None, warmup=0, clip=1.0, weight_decay=0.0,
        optimizer="adamw", schedule=None, log_every=50, save_path=None, save_every=0, seed=0, pad_id=0, accum_steps=1,
        ckpt=None, ckpt_every=0, ckpt_minutes=0, resume=False, val_data=None, val_every=0, val_batches=None,
        best_path=None, on_step=None, max_minutes=None, meta=None, info=None):
    """Train `model` and return the loss history.
    data       flat token list (random windows of length T) or a list of token lists (variable length,
               padded automatically, padding ignored by the loss)
    optimizer  "adamw" / "adam" / "adamw8bit" / "adam8bit" / "sgd" / "lion" / "rmsprop" / "adagrad",
               or an optimizer object
    accum_steps  gradient accumulation: each step uses accum_steps batches of size B (effective batch
               B * accum_steps with the memory of B)
    schedule   callable opt -> scheduler (default: cosine with `warmup`, ending at lr_min)
    Long runs:
    ckpt, ckpt_every, ckpt_minutes   full checkpoint (weights, optimizer, scheduler, data order, random streams,
               growth log) every N steps and/or every N minutes, and at the end
    resume     continue from `ckpt` if it exists: the run then matches an uninterrupted one bit for bit
    max_minutes  stop (and checkpoint) after this long; call again with resume=True to carry on
    val_data, val_every, val_batches   held-out loss every val_every steps (info["val"] = [(step, loss)]);
               best_path: save the weights whenever the held-out loss improves
    on_step(step, loss, model, opt)    callback; return True to stop
    meta       plain dict stored in every checkpoint;  info: a dict that is filled with step, tokens, val, stopped"""
    rng = random.Random(seed)
    lr_min = lr * 0.1 if lr_min is None else lr_min
    params = model.parameters()
    if isinstance(optimizer, str):
        cls = {"adamw": O.AdamW, "adam": O.Adam, "adamw8bit": O.AdamW8bit, "adam8bit": O.Adam8bit, "sgd": O.SGD, "lion": O.Lion, "rmsprop": O.RMSprop, "adagrad": O.Adagrad}[optimizer]
        opt = cls(params, lr=lr, weight_decay=weight_decay)
    else:
        opt = optimizer
    sch = schedule(opt) if schedule else S.Cosine(opt, total=steps, min_lr=lr_min, warmup=warmup)
    seqs = bool(data) and isinstance(data[0], (list, tuple))
    info = {} if info is None else info
    losses, vals, start, tokens, best = [], [], 0, 0, float("inf")
    if resume and ckpt and os.path.exists(ckpt):
        ex = load_checkpoint(ckpt, model, opt, sch)
        start, losses, vals, tokens = ex["step"], list(ex["losses"]), list(ex["val"]), ex["tokens"]
        best = ex.get("best", best)
        rng.setstate(ex["rng"])
        K.set_rng_state(ex["crng"])
        print("resumed from %s at step %d" % (ckpt, start))
    model.train(True)
    t0 = last_ck = time.time()

    def checkpoint(done):
        if ckpt:
            if os.path.exists(ckpt):
                os.replace(ckpt, ckpt + ".prev")  # keep the one before, in case this file is damaged
            save_checkpoint(ckpt, model, opt, sch, step=done, losses=losses, val=vals, tokens=tokens, best=best,
                            rng=rng.getstate(), crng=K.get_rng_state(), growth=list(model.__dict__.get("_growth", [])),
                            meta=meta or {})

    info["val"], info["best"] = vals, best  # live: on_step can read them
    stopped = False
    for step in range(start, steps):
        opt.zero_grad()
        total = 0.0
        for _ in range(accum_steps):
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
            aux = aux_loss(model)  # MoE balance losses, if any
            full = loss if aux is None else loss + aux
            (full * (1.0 / accum_steps) if accum_steps > 1 else full).backward()
            total += loss.item() / accum_steps
            tokens += len(ys)
        if clip:
            K.clip_grad_norm(params, clip)
        opt.step()
        sch.step()
        losses.append(total)
        done = step + 1
        info["step"], info["tokens"] = done, tokens
        if log_every and (step % log_every == 0 or step == steps - 1):
            print("step %d/%d  loss %.4f  lr %.2e  %.1fs" % (step, steps, losses[-1], opt.lr, time.time() - t0))
        if val_data is not None and val_every and (done % val_every == 0 or done == steps):
            v = evaluate(model, val_data, B, T, val_batches, train_after=True)
            vals.append((done, v))
            print("step %d  held-out loss %.4f" % (done, v))
            if v < best:
                best = v
                info["best"] = best
                if best_path:
                    save(model, best_path)
        if save_path and save_every and done % save_every == 0:
            save(model, save_path)
        timed_out = max_minutes is not None and (time.time() - t0) / 60.0 >= max_minutes
        if on_step is not None and on_step(step, losses[-1], model, opt):
            stopped = True
        if timed_out:
            stopped = True
        due = (ckpt_every and done % ckpt_every == 0) or (ckpt_minutes and (time.time() - last_ck) / 60.0 >= ckpt_minutes)
        if ckpt and (due or stopped or done == steps):
            checkpoint(done)
            last_ck = time.time()
        if stopped:
            break
    if save_path:
        save(model, save_path)
    model.train(False)
    info.update(step=len(losses), tokens=tokens, val=vals, stopped=stopped, best=best)
    return losses
