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


def autotune(verbose=True, max_threads=None):
    run = _workload()
    K.set_num_threads(1)
    times = {}
    for v in (0, 1):
        K.set_gemm_kernel(v)
        times[v] = _bench(run, 5)
    best_v = min(times, key=times.get)
    K.set_gemm_kernel(best_v)
    cap = max_threads or min(8, os.cpu_count() or 4)
    best_t, best_time, tt = 1, times[best_v], {1: times[best_v]}
    for n in range(2, cap + 1):  # only add threads while each step is clearly (>7%) faster
        K.set_num_threads(n)
        tt[n] = _bench(run, 5)
        if tt[n] < best_time * 0.93:
            best_t, best_time = n, tt[n]
    K.set_num_threads(best_t)
    if verbose:
        print("autotune: kernel = %s (%.2f ms vs %.2f ms)" % (NAMES[best_v], times[best_v] * 1e3, times[1 - best_v] * 1e3))
        print("autotune: threads = %d   (ms per step: %s)" % (best_t, ", ".join("%d->%.2f" % (n, t * 1e3) for n, t in tt.items())))
    return {"kernel": best_v, "threads": best_t}
