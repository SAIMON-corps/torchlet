import time, resource
import torchlet as ml


def t_ms(fn, n=20):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


def step_ms(model, B, T, V, n=5):
    xs, ys = [i % V for i in range(B * T)], [(i + 1) % V for i in range(B * T)]

    def run():
        model.zero_grad()
        ml.cross_entropy(model(xs, B, T), ys).backward()
    return t_ms(run, n)


print(ml.info())
ml.autotune()
x, y = ml.randn(256, 256), ml.randn(256, 256)
for th in (1, 2, 4):
    ml.set_num_threads(th)
    print("== threads", th)
    ms = t_ms(lambda: x @ y)
    print("  matmul 256x256   %7.2f ms  %5.2f GFLOPS" % (ms, 2 * 256 ** 3 / ms / 1e6))
    print("  add / relu       %7.3f / %.3f ms" % (t_ms(lambda: x + y), t_ms(lambda: x.relu())))
    print("  softmax          %7.2f ms" % t_ms(lambda: x.softmax()))
    for name, mk in (("GPT", lambda: ml.GPT(256, C=64, H=4, layers=2, max_T=32)),
                     ("Llama", lambda: ml.Llama(256, C=64, H=4, layers=2, max_T=32))):
        print("  %-5s fwd+bwd   %7.2f ms  (C=64, 2 layers, B=4, T=32)" % (name, step_ms(mk(), 4, 32, 256)))
m = ml.Llama(256, C=64, H=4, layers=2, max_T=128)
ml.set_num_threads(ml.autotune(verbose=False)["threads"])
for use_cache in (False, True):
    t0 = time.perf_counter()
    m.generate([1, 2, 3, 4], 60, temperature=0, use_cache=use_cache)
    dt = time.perf_counter() - t0
    print("generate 60 tokens, kv-cache=%-5s %6.1f tokens/s" % (use_cache, 60 / dt))
print("peak memory %.1f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
