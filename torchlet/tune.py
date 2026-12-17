"""Per-device auto-tuner: picks the fastest matmul kernel and thread count (results are identical either
way; only speed changes).   ml.autotune()   returns {"kernel": ..., "threads": ...} and applies it."""
import os
import time
from . import _core as K

NAMES = {0: "packed 4x8 micro-kernel", 1: "row-blocked axpy"}


def _bench(fn, reps):
    fn()
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def _workload():
    """Matmul shapes like a small transformer step: forward, and both backward products."""
    a, b = K.randn(128, 128, requires_grad=True), K.randn(128, 256, requires_grad=True)
    c, d = K.randn(256, 128, requires_grad=True), K.randn(128, 128, requires_grad=True)

    def run():
        (a @ b).sum().backward()
        (c @ d).sum().backward()

    return run


def autotune(verbose=True, max_threads=None, rounds=2):
    """Picks the kernel and thread count.  Every candidate is timed `rounds` times in interleaved rounds (best
    time wins), so a short slowdown cannot decide the result; a thread count must be >10% faster than the
    best smaller one to be chosen (at most 6 threads unless max_threads is given).  The result has "stable": False when the CPU slowed down during the test
    (heat, other apps), in which case it is applied but not cached."""
    run = _workload()
    cap = max_threads or min(6, os.cpu_count() or 4)  # more than 6 gains little on phones and runs hot
    K.set_num_threads(1)
    K.set_gemm_kernel(0)
    first = _bench(run, 5)  # reference speed at the start
    best = {}
    for _ in range(rounds):
        K.set_num_threads(1)
        for v in (0, 1):
            K.set_gemm_kernel(v)
            best[("k", v)] = min(best.get(("k", v), 1e9), _bench(run, 5))
        best_v = min((0, 1), key=lambda x: best[("k", x)])
        K.set_gemm_kernel(best_v)
        for n in range(2, cap + 1):
            K.set_num_threads(n)
            best[("t", n)] = min(best.get(("t", n), 1e9), _bench(run, 5))
    K.set_num_threads(1)
    K.set_gemm_kernel(best_v)
    last = _bench(run, 5)
    stable = last < first * 1.25 and last > first * 0.5
    times = {v: best[("k", v)] for v in (0, 1)}
    tt = {1: times[best_v]}
    for n in range(2, cap + 1):
        tt[n] = best[("t", n)]
    best_t, best_time = 1, tt[1]
    for n in range(2, cap + 1):  # only add threads while each step is clearly (>10%) faster
        if tt[n] < best_time * 0.90:
            best_t, best_time = n, tt[n]
    K.set_gemm_kernel(best_v)
    K.set_num_threads(best_t)
    if verbose:
        print("autotune: kernel = %s (%.2f ms vs %.2f ms)" % (NAMES[best_v], times[best_v] * 1e3, times[1 - best_v] * 1e3))
        print("autotune: threads = %d   (ms per step: %s)%s" % (best_t, ", ".join("%d->%.2f" % (n, t * 1e3) for n, t in tt.items()),
                                                                "" if stable else "   [CPU slowed down during the test: result not cached]"))
    return {"kernel": best_v, "threads": best_t, "stable": stable}


# ---------------------------------------------------------------------------------------
# Automatic default: tune once per device on first import, cache it, apply it on every import.
# Opt out: TORCHLET_AUTOTUNE=0.  Explicit TORCHLET_THREADS / TORCHLET_KERNEL / ml.config() always win.
# ---------------------------------------------------------------------------------------
def _cache_path():
    import platform
    d = os.environ.get("TORCHLET_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "torchlet")
    key = "%s-%s-%d-%s-v2" % (platform.machine(), platform.system(), os.cpu_count() or 0, K.info()["version"])
    return d, os.path.join(d, "tune-%s.json" % key.replace("/", "_").replace(" ", "_"))


def auto_default():
    """Called at import. Applies the cached tuning (or creates it once). Never raises."""
    import json
    try:
        if os.environ.get("TORCHLET_AUTOTUNE", "1") == "0":
            return None
        explicit_t, explicit_k = os.environ.get("TORCHLET_THREADS"), os.environ.get("TORCHLET_KERNEL")
        if explicit_t and explicit_k:
            return None
        d, path = _cache_path()
        res = None
        try:
            with open(path) as f:
                res = json.load(f)
        except Exception:
            res = None
        fresh = isinstance(res, dict) and "threads" in res and "kernel" in res and time.time() - res.get("time", 0) < 30 * 86400
        if not fresh:
            res = autotune(verbose=False)
            K.release_cache()
            if res.get("stable"):
                res["time"] = time.time()
                try:
                    os.makedirs(d, exist_ok=True)
                    with open(path, "w") as f:
                        json.dump(res, f)
                except Exception:
                    pass
        if not explicit_k:
            K.set_gemm_kernel(int(res["kernel"]))
        if not explicit_t:
            K.set_num_threads(int(res["threads"]))
        return res
    except Exception:
        return None
