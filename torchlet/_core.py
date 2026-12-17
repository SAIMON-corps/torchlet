"""torchlet core: ctypes bridge to libtorchlet.so, Tensor, functional ops and runtime configuration."""
import ctypes as C
import math
import os

# ------------------------------------------------------------------------------------------
# load the shared library (TORCHLET_LIB, next to this package, or one folder up)
# ------------------------------------------------------------------------------------------
def _find_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("TORCHLET_LIB"), os.path.join(here, "libtorchlet.so"),
             os.path.join(os.path.dirname(here), "libtorchlet.so")]
    for p in cands:
        if p and os.path.exists(p):
            return p
    raise ImportError("libtorchlet.so not found: run `sh build.sh` in the torchlet folder, or set TORCHLET_LIB")


_lib = C.CDLL(_find_lib())
_vp, _i, _f, _d = C.c_void_p, C.c_int, C.c_float, C.c_double
_pi, _pf, _pd = C.POINTER(C.c_int), C.POINTER(C.c_float), C.POINTER(C.c_double)
_cp = C.c_char_p


def _sig(name, res, *args):
    fn = getattr(_lib, name)
    fn.restype = res
    fn.argtypes = list(args)


_sig("mt_last_error", _cp)
_sig("mt_version", _cp)
_sig("mt_manual_seed", None, C.c_uint)
_sig("mt_set_num_threads", None, _i)
_sig("mt_get_num_threads", _i)
_sig("mt_set_spin_us", None, _i)
_sig("mt_get_spin_us", _i)
_sig("mt_hardware_threads", _i)
_sig("mt_set_gemm_variant", None, _i)
_sig("mt_get_gemm_variant", _i)
_sig("mt_set_cache_mb", None, _i)
_sig("mt_release_cache", None)
_sig("mt_cache_bytes", C.c_long)
_sig("mt_from_data", _vp, _pf, _pi, _i, _i)
_sig("mt_zeros", _vp, _pi, _i, _i)
_sig("mt_full", _vp, _pi, _i, _f, _i)
_sig("mt_randn", _vp, _pi, _i, _f, _i)
_sig("mt_uniform", _vp, _pi, _i, _f, _f, _i)
_sig("mt_free", None, _vp)
_sig("mt_ndim", _i, _vp)
_sig("mt_shape", None, _vp, _pi)
_sig("mt_numel", C.c_long, _vp)
_sig("mt_data", _vp, _vp)
_sig("mt_grad", _vp, _vp)
_sig("mt_requires_grad", _i, _vp)
_sig("mt_set_requires_grad", _i, _vp, _i)
_sig("mt_copy_in", _i, _vp, _pf)
_sig("mt_zero_grad", _i, _vp)
_sig("mt_detach", _vp, _vp)
for _n in ("add", "sub", "mul", "div", "matmul", "swiglu", "matmul_nt"):
    _sig("mt_" + _n, _vp, _vp, _vp)
for _n in ("neg", "exp", "log", "tanh", "relu", "sigmoid", "sum", "mean", "softmax", "transpose", "gelu", "silu"):
    _sig("mt_" + _n, _vp, _vp)
_sig("mt_sum_dim", _vp, _vp, _i)
_sig("mt_mean_dim", _vp, _vp, _i)
_sig("mt_reshape", _vp, _vp, _pi, _i)
_sig("mt_transpose_dims", _vp, _vp, _i, _i)
_sig("mt_cross_entropy", _vp, _vp, _pi, _i, _i)
_sig("mt_embedding", _vp, _vp, _pi, _i)
_sig("mt_layernorm", _vp, _vp, _vp, _vp, _f)
_sig("mt_rmsnorm", _vp, _vp, _vp, _f)
_sig("mt_rope", _vp, _vp, _i, _i, _i, _i, _f)
_sig("mt_dropout", _vp, _vp, _f, _i)
_sig("mt_conv1d", _vp, _vp, _vp, _vp, _i, _i)
_sig("mt_attention", _vp, _vp, _vp, _vp, _i, _i, _i)
_sig("mt_flash_attention", _vp, _vp, _vp, _vp, _i, _i, _i, _i, _i, _pi, _i)
_sig("mt_backward", _i, _vp)
_sig("mt_opt_create", _vp, _cp, C.POINTER(_vp), _i)
_sig("mt_opt_set", _i, _vp, _cp, _d)
_sig("mt_opt_get", _i, _vp, _cp, _pd)
_sig("mt_opt_step", None, _vp)
_sig("mt_opt_zero_grad", None, _vp)
_sig("mt_opt_free", None, _vp)
_sig("mt_clip_grad_norm", _f, C.POINTER(_vp), _i, _f)
_sig("mt_kv_new", _vp, _i, _i, _i)
_sig("mt_kv_free", None, _vp)
_sig("mt_kv_reset", None, _vp)
_sig("mt_kv_len", _i, _vp)
_sig("mt_kv_bytes", C.c_long, _vp)
_sig("mt_kv_append", _i, _vp, _vp, _vp, _i)
_sig("mt_attention_cached", _vp, _vp, _vp, _i, _i, _pi, _i)
_pv = C.POINTER(C.c_void_p)
_sig("mt_set_grad_enabled", None, _i)
_sig("mt_get_grad_enabled", _i)
_sig("mt_cat", _vp, _pv, _i, _i)
_sig("mt_index_select", _vp, _vp, _i, _pi, _i)
_sig("mt_topk", _vp, _vp, _i, _i, _i, _pi)
_sig("mt_argmax", _i, _vp, _i, _pi)
_sig("mt_rng_state", C.c_long, _cp, C.c_long)
_sig("mt_rng_set_state", _i, _cp, C.c_long)
_sig("mt_sample", _i, _vp, _f, _i, _f, C.POINTER(C.c_float), _pi)
_sig("mt_conv2d", _vp, _vp, _vp, _vp, _i, _i)
_sig("mt_pool2d", _vp, _vp, _i, _i, _i, _i)
_sig("mt_batchnorm", _vp, _vp, _vp, _vp, _vp, _vp, _i, _f, _f)
_sig("mt_opt_state_size", C.c_long, _vp)
_sig("mt_opt_state_get", None, _vp, _vp)
_sig("mt_opt_state_set", _i, _vp, _cp, C.c_long)
_sig("mt_q_create", _vp, _vp, _i, _i, _i)
_sig("mt_q_free", None, _vp)
_sig("mt_q_bytes", C.c_long, _vp)
_sig("mt_q_export", None, _vp, _vp)
_sig("mt_q_import", _i, _vp, _cp, C.c_long)
_sig("mt_q_linear", _vp, _vp, _vp)
_sig("mt_q_embed", _vp, _vp, _pi, _i)
_sig("mt_q_dense", _vp, _vp)
_sig("mt_moe_weights", _vp, _vp, _pi, _pi, _i, _i)
_sig("mt_logsumexp", _vp, _vp)
_sig("mt_moe_combine", _vp, _pv, _i, _vp, _pi, _i)
_sig("mt_moe_ffn", _vp, _vp, _vp, _pi, _pv, _i)


def _err():
    return RuntimeError(_lib.mt_last_error().decode())


def _ints(seq):
    seq = list(seq)
    return (C.c_int * max(len(seq), 1))(*seq), len(seq)


# ------------------------------------------------------------------------------------------
# runtime configuration: callable at any time, from any program
# ------------------------------------------------------------------------------------------
def set_num_threads(n):
    """Number of worker threads for matmul / attention / elementwise ops."""
    _lib.mt_set_num_threads(max(1, int(n)))


def get_num_threads():
    return _lib.mt_get_num_threads()


def set_gemm_kernel(kernel):
    """0 = packed 4x8 micro-kernel (default, fastest on most phones), 1 = row-blocked axpy."""
    _lib.mt_set_gemm_variant(int(kernel))


def get_gemm_kernel():
    return _lib.mt_get_gemm_variant()


def set_cache_mb(mb):
    """Cap (MB) of the buffer-reuse cache for big tensors. 0 disables reuse (lowest memory)."""
    _lib.mt_set_cache_mb(int(mb))


def release_cache():
    """Give all cached buffers back to the system right now."""
    _lib.mt_release_cache()


def manual_seed(s):
    _lib.mt_manual_seed(int(s))


def set_spin_us(us):
    """How long idle worker threads poll before sleeping (microseconds). 0 saves battery."""
    _lib.mt_set_spin_us(int(us))


def config(threads=None, kernel=None, cache_mb=None, seed=None, spin_us=None):
    """ml.config(threads=4, cache_mb=8) changes settings; returns the current settings as a dict."""
    if threads is not None:
        set_num_threads(threads)
    if kernel is not None:
        set_gemm_kernel(kernel)
    if cache_mb is not None:
        set_cache_mb(cache_mb)
    if seed is not None:
        manual_seed(seed)
    if spin_us is not None:
        set_spin_us(spin_us)
    return info()


def info():
    return {"version": _lib.mt_version().decode(), "threads": get_num_threads(),
            "cpu_threads": _lib.mt_hardware_threads(), "kernel": get_gemm_kernel(),
            "cache_bytes": _lib.mt_cache_bytes(), "spin_us": _lib.mt_get_spin_us()}


def _env_setup():
    for var, fn in (("TORCHLET_THREADS", set_num_threads), ("TORCHLET_KERNEL", set_gemm_kernel),
                    ("TORCHLET_CACHE_MB", set_cache_mb)):
        v = os.environ.get(var)
        if v:
            try:
                fn(int(v))
            except ValueError:
                pass


_env_setup()


# ------------------------------------------------------------------------------------------
# Tensor
# ------------------------------------------------------------------------------------------
class Tensor:
    __slots__ = ("_h",)

    def __init__(self, h):
        if not h:
            raise _err()
        self._h = h

    def __del__(self):
        try:
            _lib.mt_free(self._h)
        except Exception:
            pass

    # ---- info ----
    @property
    def shape(self):
        n = _lib.mt_ndim(self._h)
        buf = (C.c_int * max(n, 1))()
        _lib.mt_shape(self._h, buf)
        return tuple(buf[:n])

    def numel(self):
        return _lib.mt_numel(self._h)

    @property
    def requires_grad(self):
        return bool(_lib.mt_requires_grad(self._h))

    def requires_grad_(self, flag=True):
        _lib.mt_set_requires_grad(self._h, int(flag))
        return self

    def _flat(self, ptr):
        return (C.c_float * self.numel()).from_address(ptr)[:]

    def tolist(self):
        flat = self._flat(_lib.mt_data(self._h))
        shape = self.shape
        for d in reversed(shape[1:]):
            flat = [flat[i:i + d] for i in range(0, len(flat), d)]
        return flat if len(shape) > 1 else list(flat)

    def item(self):
        return self._flat(_lib.mt_data(self._h))[0]

    @property
    def grad(self):
        p = _lib.mt_grad(self._h)
        if not p:
            return None
        return Tensor(_lib.mt_from_data((C.c_float * self.numel()).from_address(p), *_ints(self.shape), 0))

    def zero_grad(self):
        _lib.mt_zero_grad(self._h)

    def detach(self):
        return Tensor(_lib.mt_detach(self._h))

    def backward(self):
        if _lib.mt_backward(self._h) != 0:
            raise _err()

    # ---- ops ----
    def __add__(self, o): return _bin(_lib.mt_add, self, o)
    __radd__ = __add__
    def __sub__(self, o): return _bin(_lib.mt_sub, self, o)
    def __rsub__(self, o): return _bin(_lib.mt_sub, _w(o), self)
    def __mul__(self, o): return _bin(_lib.mt_mul, self, o)
    __rmul__ = __mul__
    def __truediv__(self, o): return _bin(_lib.mt_div, self, o)
    def __rtruediv__(self, o): return _bin(_lib.mt_div, _w(o), self)
    def __neg__(self): return Tensor(_lib.mt_neg(self._h))
    def __matmul__(self, o): return Tensor(_lib.mt_matmul(self._h, o._h))
    def exp(self): return Tensor(_lib.mt_exp(self._h))
    def log(self): return Tensor(_lib.mt_log(self._h))
    def tanh(self): return Tensor(_lib.mt_tanh(self._h))
    def relu(self): return Tensor(_lib.mt_relu(self._h))
    def sigmoid(self): return Tensor(_lib.mt_sigmoid(self._h))
    def gelu(self): return Tensor(_lib.mt_gelu(self._h))
    def silu(self): return Tensor(_lib.mt_silu(self._h))
    def softmax(self): return Tensor(_lib.mt_softmax(self._h))
    def transpose(self, d0, d1): return Tensor(_lib.mt_transpose_dims(self._h, d0, d1))

    @property
    def T(self): return Tensor(_lib.mt_transpose(self._h))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        shape = list(shape)
        if -1 in shape:
            known = 1
            for s in shape:
                if s != -1:
                    known *= s
            shape[shape.index(-1)] = self.numel() // known
        return Tensor(_lib.mt_reshape(self._h, *_ints(shape)))

    def _reduce(self, fn_all, fn_dim, dim, keepdim):
        if dim is None:
            return Tensor(fn_all(self._h))
        r = Tensor(fn_dim(self._h, dim))
        if keepdim:
            return r
        s = list(r.shape)
        del s[dim]
        return r.reshape(s or [1])

    def sum(self, dim=None, keepdim=False):
        return self._reduce(_lib.mt_sum, _lib.mt_sum_dim, dim, keepdim)

    def mean(self, dim=None, keepdim=False):
        return self._reduce(_lib.mt_mean, _lib.mt_mean_dim, dim, keepdim)

    # ---- shape, indexing, search ----
    @property
    def ndim(self):
        return _lib.mt_ndim(self._h)

    def __bool__(self):
        return True

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, key):
        """x[i], x[a:b:c], x[..., -1], x[:, None], x[[0, 2]]  (results are copies; gradients flow back)."""
        key = key if isinstance(key, tuple) else (key,)
        shape = self.shape
        used = sum(1 for k in key if k is not None and k is not Ellipsis)
        if used > len(shape) or sum(1 for k in key if k is Ellipsis) > 1:
            raise IndexError("too many indices")
        full_key = []
        for k in key:
            if k is Ellipsis:
                full_key += [slice(None)] * (len(shape) - used)
            else:
                full_key.append(k)
        full_key += [slice(None)] * (len(shape) - sum(1 for k in full_key if k is not None))
        out, d, new_shape = self, 0, []
        for k in full_key:
            if k is None:
                new_shape.append(1)
                continue
            n = shape[d]
            if isinstance(k, slice):
                ids = range(n)[k]
                if k != slice(None):
                    out = out.index_select(d, ids)
                new_shape.append(len(ids))
            elif isinstance(k, (list, tuple)):
                out = out.index_select(d, [range(n)[i] for i in k])
                new_shape.append(len(k))
            else:
                out = out.index_select(d, [range(n)[int(k)]])
            d += 1
        new_shape = new_shape or [1]
        if tuple(new_shape) != out.shape or out is self:
            out = out.reshape(new_shape)
        return out

    def index_select(self, dim, ids):
        arr, n = _ints(ids)
        return Tensor(_lib.mt_index_select(self._h, dim, arr, n))

    def split(self, size, dim=0):
        """size: an int (chunks of that length) or a list of lengths. Returns a list of tensors."""
        n = self.shape[dim]
        if isinstance(size, int):
            if size < 1:
                raise ValueError("split size must be positive")
            sizes = [min(size, n - i) for i in range(0, n, size)]
        else:
            sizes = list(size)
            if sum(sizes) != n:
                raise ValueError("split sizes must add up to %d" % n)
        out, start = [], 0
        for s in sizes:
            out.append(self.index_select(dim, range(start, start + s)))
            start += s
        return out

    def chunk(self, chunks, dim=0):
        return self.split(max(1, -(-self.shape[dim] // chunks)), dim)

    def topk(self, k, dim=-1, largest=True):
        """Returns (values, indices). values is a Tensor; indices is a nested list of ints."""
        shape = list(self.shape)
        out_shape = list(shape)
        out_shape[dim] = k
        total = 1
        for s in out_shape:
            total *= max(s, 0)
        idx = (C.c_int * max(total, 1))()
        h = _lib.mt_topk(self._h, k, dim, int(largest), idx)
        v = Tensor(h)
        return v, _nest(idx[:total], v.shape)

    def argmax(self, dim=None):
        """dim=None: index into the flattened tensor (int). Otherwise a nested list with dim removed."""
        x = self if dim is not None else self.reshape(self.numel())
        d = 0 if dim is None else dim
        shape = list(x.shape)
        del shape[d]
        total = 1
        for s in shape:
            total *= s
        out = (C.c_int * max(total, 1))()
        if _lib.mt_argmax(x._h, d, out) != 0:
            raise _err()
        return _nest(out[:total], shape) if shape else out[0]

    def flatten(self, start_dim=0):
        s = list(self.shape)
        keep = s[:start_dim]
        rest = 1
        for v in s[start_dim:]:
            rest *= v
        return self.reshape(keep + [rest])

    def unsqueeze(self, dim):
        s = list(self.shape)
        s.insert(dim if dim >= 0 else len(s) + 1 + dim, 1)
        return self.reshape(s)

    def squeeze(self, dim=None):
        s = list(self.shape)
        if dim is None:
            s = [v for v in s if v != 1]
        elif s[dim] == 1:
            del s[dim]
        return self.reshape(s or [1])

    def __repr__(self):
        return "tensor(%s%s)" % (self.tolist(), ", requires_grad=True" if self.requires_grad else "")


def _nest(flat, shape):
    flat = list(flat)
    for d in reversed(tuple(shape)[1:]):
        flat = [flat[i:i + d] for i in range(0, len(flat), d)]
    return flat


class no_grad:
    """with ml.no_grad(): ...   or   @ml.no_grad()  -  no graph is recorded, which saves memory."""

    def __enter__(self):
        self._old = _lib.mt_get_grad_enabled()
        _lib.mt_set_grad_enabled(0)
        return self

    def __exit__(self, *exc):
        _lib.mt_set_grad_enabled(self._old)
        return False

    def __call__(self, fn):
        def wrapped(*a, **kw):
            with no_grad():
                return fn(*a, **kw)
        wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
        return wrapped


def is_grad_enabled():
    return bool(_lib.mt_get_grad_enabled())


def cat(tensors, dim=0):
    ts = list(tensors)
    arr = (_vp * max(len(ts), 1))(*[t._h for t in ts])
    return Tensor(_lib.mt_cat(arr, len(ts), dim))


def stack(tensors, dim=0):
    ts = list(tensors)
    if not ts:
        raise ValueError("stack: empty list")
    if any(t.shape != ts[0].shape for t in ts):
        raise ValueError("stack: all tensors need the same shape")
    return cat([t.unsqueeze(dim) for t in ts], dim)


def split(x, size, dim=0): return x.split(size, dim)
def chunk(x, chunks, dim=0): return x.chunk(chunks, dim)
def topk(x, k, dim=-1, largest=True): return x.topk(k, dim, largest)
def argmax(x, dim=None): return x.argmax(dim)


def get_rng_state():
    """The C++ random generator state (weights init, dropout, router noise) as bytes."""
    n = _lib.mt_rng_state(None, 0)
    buf = C.create_string_buffer(n)
    _lib.mt_rng_state(buf, n)
    return buf.raw[:n]


def set_rng_state(state):
    if _lib.mt_rng_set_state(state, len(state)) != 0:
        raise _err()


def sample_rows(logits, temperature, top_k, top_p, us):
    """Picks one token per row of a (B, V) logits tensor in C++ (greedy when temperature <= 0).
    us: one uniform(0,1) number per row."""
    B = logits.shape[0]
    u = (C.c_float * B)(*us)
    out = (C.c_int * B)()
    if _lib.mt_sample(logits._h, float(temperature or 0.0), int(top_k or 0), float(top_p or 0.0), u, out) != 0:
        raise _err()
    return list(out)


def conv2d(x, w, b, stride=1, padding=0):
    """x (B,Cin,H,W), w (Cout,Cin,KH,KW), b (Cout) -> (B,Cout,Ho,Wo)."""
    return Tensor(_lib.mt_conv2d(x._h, w._h, b._h, stride, padding))


def max_pool2d(x, k, stride=None, padding=0):
    return Tensor(_lib.mt_pool2d(x._h, k, stride or k, padding, 1))


def avg_pool2d(x, k, stride=None, padding=0):
    return Tensor(_lib.mt_pool2d(x._h, k, stride or k, padding, 0))


def batch_norm(x, g, b, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    return Tensor(_lib.mt_batchnorm(x._h, g._h, b._h, running_mean._h, running_var._h, int(training), momentum, eps))


def _w(x):
    return x if isinstance(x, Tensor) else tensor([float(x)])


def _bin(fn, a, b):
    a, b = _w(a), _w(b)  # keep both alive until the C call returns
    return Tensor(fn(a._h, b._h))


# ---- creation ----
def tensor(data, requires_grad=False):
    shape, flat = [], []

    def walk(x, depth):
        if isinstance(x, (list, tuple)):
            if len(shape) <= depth:
                shape.append(len(x))
            for y in x:
                walk(y, depth + 1)
        else:
            flat.append(float(x))

    walk(data, 0)
    if not shape:
        shape = [1]
    arr = (C.c_float * len(flat))(*flat)
    return Tensor(_lib.mt_from_data(arr, *_ints(shape), int(requires_grad)))


def zeros(*shape, requires_grad=False):
    return Tensor(_lib.mt_zeros(*_ints(_shape_args(shape)), int(requires_grad)))


def ones(*shape, requires_grad=False):
    return full(*shape, value=1.0, requires_grad=requires_grad)


def full(*shape, value=0.0, requires_grad=False):
    return Tensor(_lib.mt_full(*_ints(_shape_args(shape)), float(value), int(requires_grad)))


def randn(*shape, scale=1.0, requires_grad=False):
    return Tensor(_lib.mt_randn(*_ints(_shape_args(shape)), scale, int(requires_grad)))


def rand(*shape, lo=0.0, hi=1.0, requires_grad=False):
    return Tensor(_lib.mt_uniform(*_ints(_shape_args(shape)), lo, hi, int(requires_grad)))


def _shape_args(shape):
    return shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape


def matmul(a, b): return a @ b
def bmm(a, b): return a @ b
def transpose(x, d0, d1): return x.transpose(d0, d1)


# ---- functional ----
def cross_entropy(logits, targets, ignore_index=-100):
    """Mean cross entropy over targets != ignore_index (use it to skip padding)."""
    arr, n = _ints(targets)
    return Tensor(_lib.mt_cross_entropy(logits._h, arr, n, ignore_index))


def embedding(w, ids):
    arr, n = _ints(ids)
    return Tensor(_lib.mt_embedding(w._h, arr, n))


def layer_norm(x, g, b, eps=1e-5):
    return Tensor(_lib.mt_layernorm(x._h, g._h, b._h, eps))


def rms_norm(x, g, eps=1e-6):
    return Tensor(_lib.mt_rmsnorm(x._h, g._h, eps))


def gelu(x): return x.gelu()
def silu(x): return x.silu()
def swiglu(gate, up): return _bin(_lib.mt_swiglu, gate, up)
def linear_t(x, w): return Tensor(_lib.mt_matmul_nt(x._h, w._h))  # x @ w.T without copying w (tied embeddings)


def rope(x, B, T, H, pos0=0, base=10000.0):
    """Rotary position embedding on x (B*T, C) split into H heads; pos0 = position of the first token."""
    return Tensor(_lib.mt_rope(x._h, B, T, H, pos0, base))


def attention(q, k, v, B, T, H, lens=None):
    """Causal multi-head flash attention, q,k,v: (B*T, C). lens: valid length per sequence (right padding)."""
    if lens is None:
        return Tensor(_lib.mt_attention(q._h, k._h, v._h, B, T, H))
    return flash_attention(q, k, v, B, H, T, T, True, lens)


def flash_attention(q, k, v, B, H, Tq, Tk, causal=True, lens=None):
    arr, n = _ints(lens or [])
    return Tensor(_lib.mt_flash_attention(q._h, k._h, v._h, B, H, Tq, Tk, int(causal), arr, n))


def dropout(x, p=0.1, training=True):
    return Tensor(_lib.mt_dropout(x._h, p, int(training)))


def conv1d(x, w, b, stride=1, padding=0):
    """x (B,Cin,L), w (Cout,Cin,K), b (Cout) -> (B,Cout,Lout)."""
    return Tensor(_lib.mt_conv1d(x._h, w._h, b._h, stride, padding))


class KVCache:
    """Key/value cache for one attention layer (inference only)."""

    def __init__(self, batch, max_len, dim):
        self._h = _lib.mt_kv_new(batch, max_len, dim)
        if not self._h:
            raise _err()
        self.batch, self.max_len, self.dim = batch, max_len, dim

    def __del__(self):
        try:
            _lib.mt_kv_free(self._h)
        except Exception:
            pass

    def __len__(self):
        return _lib.mt_kv_len(self._h)

    def reset(self):
        _lib.mt_kv_reset(self._h)

    def nbytes(self):
        """Memory held right now (grows with the text, not with max_len)."""
        return _lib.mt_kv_bytes(self._h)

    def append(self, k, v, n):
        if _lib.mt_kv_append(self._h, k._h, v._h, n) != 0:
            raise _err()

    def attend(self, q, H, n, starts=None):
        arr, ns = _ints(starts or [])
        return Tensor(_lib.mt_attention_cached(q._h, self._h, H, n, arr, ns))


def clip_grad_norm(params, max_norm):
    """Scale gradients so their global norm is at most max_norm. Returns the norm before clipping."""
    ps = list(params)
    arr = (_vp * len(ps))(*[p._h for p in ps])
    return _lib.mt_clip_grad_norm(arr, len(ps), max_norm)
