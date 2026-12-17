import time, resource
import torchlet as ml


def t_ms(fn, n=20):
    fn()
    times = []
    for _ in range(max(n, 9)):  # median: one slow run (phone busy) does not skew the result
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return sorted(times)[len(times) // 2] * 1000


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
if hasattr(ml, "quantize"):
    for fmt in ("int8", "int4"):
        q = ml.Llama(256, C=64, H=4, layers=2, max_T=128)
        q.load_state_dict(m.state_dict())
        ml.quantize(q, fmt)
        ms = t_ms(lambda: q.generate([1, 2, 3, 4], 60, temperature=0), 9)
        print("generate 60 tokens, %-5s           %6.1f tokens/s" % (fmt, 60 / ms * 1000))
if hasattr(ml, "MoE"):
    xs, ys = [i % 256 for i in range(128)], [(i + 1) % 256 for i in range(128)]
    for th in (1, 4):
        ml.set_num_threads(th)
        for fused in (True, False):
            mm = ml.Llama(256, C=64, H=4, layers=2, max_T=32, moe=dict(n_experts=8, top_k=2, fused=fused))

            def step():
                mm.zero_grad()
                loss = ml.cross_entropy(mm(xs, 4, 32), ys)
                (loss + ml.aux_loss(mm)).backward()
            print("MoE 8x top-2 fwd+bwd %7.2f ms  (%d threads, %s)" % (t_ms(step, 9), th, "fused" if fused else "modules"))
# a realistic small LLM: vocab 1024, 6 layers, MoE 4 experts top-2, sampling (not greedy) - decode and a training step
ml.set_num_threads(4)
big = ml.Llama(1024, C=192, H=6, layers=6, max_T=196, moe=dict(n_experts=4, top_k=2, router="sigmoid"))
pc = ml.grow.param_counts(big)
print("MoE LLM: %.1fM total / %.1fM active parameters" % (pc["total"] / 1e6, pc["active"] / 1e6))
for fmt in (None, "int8"):
    if fmt:
        ml.quantize(big, fmt)
    ms = t_ms(lambda: big.generate([1, 2, 3, 4], 50, temperature=0.8, top_k=40, seed=1), 3)
    print("  generate 50 tokens, sampled, %-5s %6.1f tokens/s" % (fmt or "fp32", 50 / ms * 1000))
big2 = ml.Llama(1024, C=192, H=6, layers=6, max_T=196, moe=dict(n_experts=4, top_k=2, router="sigmoid"))
opt = ml.AdamW8bit(big2.parameters(), lr=1e-3)
bx = [i % 1024 for i in range(4 * 196)]; by = [(i + 1) % 1024 for i in range(4 * 196)]
def train_step():
    opt.zero_grad()
    l = ml.cross_entropy(big2(bx, 4, 196), by)
    (l + ml.aux_loss(big2)).backward()
    opt.step()
ms = t_ms(train_step, 3)
print("  train step B=4 T=196: %.0f ms  (%.0f tokens/s)" % (ms, 4 * 196 / ms * 1000))
print("peak memory %.1f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
