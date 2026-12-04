"""Optimizers: SGD, Adam, AdamW, Lion, RMSprop, Adagrad.  Every hyperparameter can be changed any time:
    opt = ml.optim.AdamW(model.parameters(), lr=3e-4);  opt.lr = 1e-4;  opt.set("beta2", 0.95)"""
import ctypes as C
from ._core import _lib, _vp, _err, clip_grad_norm  # noqa: F401  (clip_grad_norm re-exported here)


class Optimizer:
    _name = ""

    def __init__(self, params, **hp):
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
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
