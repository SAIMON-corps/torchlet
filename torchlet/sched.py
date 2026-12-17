"""Learning-rate schedulers.  Call sched.step() once per training step (after opt.step()).
    sched = ml.sched.Cosine(opt, total=2000, warmup=100, min_lr=1e-5)
Every scheduler also works as a pure function: sched.lr_at(step).  `warmup` (linear, from ~0) works
with all of them; the main schedule then runs over the steps after the warm-up."""
import math


class Scheduler:
    def __init__(self, opt, warmup=0, base_lr=None):
        self.opt = opt
        self.base_lr = float(opt.lr if base_lr is None else base_lr)
        self.warmup = int(warmup)
        self.t = 0
        self.opt.lr = self.lr_at(0)

    def _lr(self, t):  # t counts steps after the warm-up
        return self.base_lr

    def lr_at(self, t):
        if t < self.warmup:
            return self.base_lr * (t + 1) / self.warmup
        return self._lr(t - self.warmup)

    def step(self):
        self.t += 1
        lr = self.lr_at(self.t)
        self.opt.lr = lr
        return lr

    def get_lr(self):
        return self.opt.lr

    def state_dict(self):
        return {"t": self.t, "base_lr": self.base_lr}

    def load_state_dict(self, st):
        self.t, self.base_lr = st["t"], st["base_lr"]
        self.opt.lr = self.lr_at(self.t)


class Constant(Scheduler):
    pass


class Step(Scheduler):
    """lr * gamma every step_size steps."""
    def __init__(self, opt, step_size, gamma=0.1, **kw):
        self.step_size, self.gamma = step_size, gamma
        super().__init__(opt, **kw)

    def _lr(self, t):
        return self.base_lr * self.gamma ** (t // self.step_size)


class MultiStep(Scheduler):
    """lr * gamma at each milestone."""
    def __init__(self, opt, milestones, gamma=0.1, **kw):
        self.milestones, self.gamma = sorted(milestones), gamma
        super().__init__(opt, **kw)

    def _lr(self, t):
        return self.base_lr * self.gamma ** sum(1 for m in self.milestones if t >= m)


class Exponential(Scheduler):
    def __init__(self, opt, gamma, **kw):
        self.gamma = gamma
        super().__init__(opt, **kw)

    def _lr(self, t):
        return self.base_lr * self.gamma ** t


class Linear(Scheduler):
    """Linear decay from base_lr to min_lr over `total` steps (including warm-up)."""
    def __init__(self, opt, total, min_lr=0.0, **kw):
        self.total, self.min_lr = total, min_lr
        super().__init__(opt, **kw)

    def _lr(self, t):
        p = min(1.0, t / max(1, self.total - self.warmup))
        return self.base_lr + (self.min_lr - self.base_lr) * p


class Polynomial(Scheduler):
    def __init__(self, opt, total, power=2.0, min_lr=0.0, **kw):
        self.total, self.power, self.min_lr = total, power, min_lr
        super().__init__(opt, **kw)

    def _lr(self, t):
        p = min(1.0, t / max(1, self.total - self.warmup))
        return self.min_lr + (self.base_lr - self.min_lr) * (1.0 - p) ** self.power


class Cosine(Scheduler):
    """Cosine decay from base_lr to min_lr over `total` steps (including warm-up)."""
    def __init__(self, opt, total, min_lr=0.0, **kw):
        self.total, self.min_lr = total, min_lr
        super().__init__(opt, **kw)

    def _lr(self, t):
        p = min(1.0, t / max(1, self.total - self.warmup))
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * p))


class CosineRestarts(Scheduler):
    """Cosine with warm restarts (SGDR): cycles of length T0, T0*T_mult, ..."""
    def __init__(self, opt, T0, T_mult=1, min_lr=0.0, **kw):
        self.T0, self.T_mult, self.min_lr = T0, T_mult, min_lr
        super().__init__(opt, **kw)

    def _lr(self, t):
        cyc = self.T0
        while t >= cyc:
            t -= cyc
            cyc = int(cyc * self.T_mult) if self.T_mult != 1 else cyc
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * t / cyc))


class OneCycle(Scheduler):
    """Rise to max_lr over pct_start of `total`, then cosine down to max_lr / (div * final_div)."""
    def __init__(self, opt, max_lr, total, pct_start=0.3, div=25.0, final_div=1e4):
        self.max_lr, self.total, self.pct, self.div, self.final_div = max_lr, total, pct_start, div, final_div
        super().__init__(opt, base_lr=max_lr)

    def _lr(self, t):
        start, end = self.max_lr / self.div, self.max_lr / (self.div * self.final_div)
        up = max(1, int(self.total * self.pct))
        if t < up:
            p = t / up
            return start + (self.max_lr - start) * 0.5 * (1.0 - math.cos(math.pi * p))
        p = min(1.0, (t - up) / max(1, self.total - up))
        return end + (self.max_lr - end) * 0.5 * (1.0 + math.cos(math.pi * p))


class Lambda(Scheduler):
    """lr = base_lr * fn(step)."""
    def __init__(self, opt, fn, **kw):
        self.fn = fn
        super().__init__(opt, **kw)

    def _lr(self, t):
        return self.base_lr * self.fn(t)


class ReduceOnPlateau:
    """Multiply lr by `factor` when the metric has not improved for `patience` calls: sched.step(val_loss)."""
    def __init__(self, opt, factor=0.5, patience=10, min_lr=0.0, mode="min", threshold=1e-4):
        self.opt, self.factor, self.patience, self.min_lr, self.mode, self.thr = opt, factor, patience, min_lr, mode, threshold
        self.best = None
        self.bad = 0

    def state_dict(self):
        return {"best": self.best, "bad": self.bad, "lr": self.opt.lr}

    def load_state_dict(self, st):
        self.best, self.bad, self.opt.lr = st["best"], st["bad"], st["lr"]

    def step(self, metric):
        better = self.best is None or (metric < self.best - self.thr if self.mode == "min" else metric > self.best + self.thr)
        if better:
            self.best, self.bad = metric, 0
        else:
            self.bad += 1
            if self.bad > self.patience:
                self.opt.lr = max(self.min_lr, self.opt.lr * self.factor)
                self.bad = 0
        return self.opt.lr
