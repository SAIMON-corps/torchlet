"""Optimizers: SGD, Adam, AdamW, Lion, RMSprop, Adagrad.  Every hyperparameter can be changed any time:
    opt = ml.optim.AdamW(model.parameters(), lr=3e-4);  opt.lr = 1e-4;  opt.set("beta2", 0.95)"""
import ctypes as C
from ._core import _lib, _vp, _err, clip_grad_norm  # noqa: F401  (clip_grad_norm re-exported here)


class _Grouped:
    """Several parameter groups with their own hyperparameters:
        AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3, "weight_decay": 0}], lr=3e-4)
    `lr` scales all groups together (a scheduler keeps their ratios); group.lr etc. are readable per group."""

    def __init__(self, cls, groups, defaults):
        self.groups, self.params = [], []
        for g in groups:
            if "params" not in g:
                raise ValueError("every parameter group needs a 'params' entry")
            hp = dict(defaults)
            hp.update({k: v for k, v in g.items() if k != "params"})
            self.groups.append(cls(g["params"], **hp))
            self.params += self.groups[-1].params
        self._ratio = [o.lr / (self.groups[0].lr or 1.0) for o in self.groups]
        self._name = self.groups[0]._name

    def step(self):
        for o in self.groups:
            o.step()

    def zero_grad(self):
        for o in self.groups:
            o.zero_grad()

    def set(self, key, value):
        for o in self.groups:
            o.set(key, value)

    def get(self, key):
        return self.groups[0].get(key)

    @property
    def lr(self):
        return self.groups[0].lr

    @lr.setter
    def lr(self, value):
        for o, r in zip(self.groups, self._ratio):
            o.lr = value * r

    def set_lr(self, value):
        self.lr = value

    def state_dict(self):
        return {"type": "groups", "groups": [o.state_dict() for o in self.groups], "ratio": list(self._ratio)}

    def load_state_dict(self, st):
        if st.get("type") != "groups" or len(st["groups"]) != len(self.groups):
            raise ValueError("saved optimizer has a different number of parameter groups")
        for o, sd in zip(self.groups, st["groups"]):
            o.load_state_dict(sd)
        self._ratio = list(st["ratio"])


class Optimizer:
    _name = ""

    def __new__(cls, params=None, **hp):
        plist = list(params) if params is not None and not hasattr(params, "_h") else params
        if isinstance(plist, list) and plist and isinstance(plist[0], dict):
            return _Grouped(cls, plist, hp)
        return super().__new__(cls)

    def __init__(self, params, **hp):
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
        if not all(p.requires_grad for p in self.params):
            raise ValueError("optimizer got a frozen parameter (requires_grad=False)")
        self._keys = list(hp)
        self._arr = (_vp * len(self.params))(*[p._h for p in self.params])
        self._o = _lib.mt_opt_create(self._name.encode(), self._arr, len(self.params))
        if not self._o:
            raise _err()
        for k, v in hp.items():
            self.set(k, v)

    def step(self):
        _lib.mt_opt_step(self._o)

    def zero_grad(self):
        _lib.mt_opt_zero_grad(self._o)

    def set(self, key, value):
        if _lib.mt_opt_set(self._o, key.encode(), float(value)) != 0:
            raise KeyError("%s has no hyperparameter '%s'" % (type(self).__name__, key))

    def get(self, key):
        v = C.c_double()
        if _lib.mt_opt_get(self._o, key.encode(), C.byref(v)) != 0:
            raise KeyError("%s has no hyperparameter '%s'" % (type(self).__name__, key))
        return v.value

    def state_dict(self):
        """Moments, step counter and hyperparameters, for resuming training."""
        buf = C.create_string_buffer(max(1, _lib.mt_opt_state_size(self._o)))
        _lib.mt_opt_state_get(self._o, buf)
        return {"type": self._name, "hp": {k: self.get(k) for k in self._keys},
                "shapes": [p.shape for p in self.params], "data": buf.raw[:_lib.mt_opt_state_size(self._o)]}

    def load_state_dict(self, st):
        if st["type"] != self._name:
            raise ValueError("saved optimizer is %s, this one is %s" % (st["type"], self._name))
        if [tuple(s) for s in st["shapes"]] != [p.shape for p in self.params]:
            raise ValueError("saved optimizer state is for different parameters")
        if _lib.mt_opt_state_set(self._o, st["data"], len(st["data"])) != 0:
            raise _err()
        for k, v in st["hp"].items():
            self.set(k, v)

    @property
    def lr(self):
        return self.get("lr")

    @lr.setter
    def lr(self, value):
        self.set("lr", value)

    def set_lr(self, value):  # compatibility with older code
        self.set("lr", value)

    def __del__(self):
        try:
            _lib.mt_opt_free(self._o)
        except Exception:
            pass


class SGD(Optimizer):
    _name = "sgd"

    def __init__(self, params, lr=0.01, momentum=0.0, nesterov=False, weight_decay=0.0):
        super().__init__(params, lr=lr, momentum=momentum, nesterov=float(nesterov), weight_decay=weight_decay)


class Adam(Optimizer):
    """weight_decay is classic L2 added to the gradient (same as torch.optim.Adam). Use AdamW for decoupled decay."""
    _name = "adam"

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr=lr, beta1=betas[0], beta2=betas[1], eps=eps, weight_decay=weight_decay)


class AdamW(Optimizer):
    _name = "adamw"

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr=lr, beta1=betas[0], beta2=betas[1], eps=eps, weight_decay=weight_decay)


class Adam8bit(Adam):
    """Adam with 8-bit moments: about 2 bytes of state per weight instead of 8."""
    _name = "adam8bit"


class AdamW8bit(AdamW):
    """AdamW with 8-bit moments (works with LoRA: pass model.parameters() after apply_lora)."""
    _name = "adamw8bit"


class Lion(Optimizer):
    """Sign-momentum optimizer; one state per weight. Use about 3-10x smaller lr than Adam."""
    _name = "lion"

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, lr=lr, beta1=betas[0], beta2=betas[1], weight_decay=weight_decay)


class RMSprop(Optimizer):
    _name = "rmsprop"

    def __init__(self, params, lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0):
        super().__init__(params, lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay, momentum=momentum)


class Adagrad(Optimizer):
    _name = "adagrad"

    def __init__(self, params, lr=0.01, eps=1e-10, weight_decay=0.0):
        super().__init__(params, lr=lr, eps=eps, weight_decay=weight_decay)
