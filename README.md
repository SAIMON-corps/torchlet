# Torchlet

A small PyTorch-style deep learning library with a C++17 core and a Python API (`import torchlet as ml`).
It is built and tuned on a phone (Termux, 32-bit ARM, NEON), runs fp32 only (no lossy quantization), and has no dependencies beyond a C++ compiler and Python 3.

> Status: v0.6, early. It trains and runs small transformers well; it is not a full PyTorch replacement.

## Features

- Reverse-mode autograd with broadcasting, lazy gradient allocation and a buffer-reuse allocator
- Threaded, cache-blocked GEMM with a NEON 4x8 micro-kernel; runtime-adjustable thread count
- LLM building blocks: RMSNorm, LayerNorm, SiLU / GELU / SwiGLU, RoPE, flash attention (online softmax, no T x T matrix), causal attention, weight tying
- KV cache for fast generation, padding-aware batching for mixed-length sequences (`ignore_index` loss)
- Optimizers: SGD (momentum / Nesterov), Adam, AdamW, Lion, RMSprop, Adagrad - all hyperparameters live-editable
- Schedulers: Cosine, CosineRestarts, OneCycle, Linear, Polynomial, Step, MultiStep, Exponential, Lambda, ReduceOnPlateau, all with warm-up
- Ready models: `ml.GPT` (classic) and `ml.Llama` (RMSNorm + SwiGLU + RoPE + tied embeddings), `ml.fit` training loop
- Runtime settings from any program: `ml.config(threads=4, cache_mb=8)`, or env vars `TORCHLET_THREADS`, `TORCHLET_KERNEL`, `TORCHLET_CACHE_MB`, `TORCHLET_LIB`

## Build (Termux, Linux, macOS with clang)

```sh
pkg install clang python git        # Termux
git clone https://github.com/SAIMON-corps/torchlet
cd torchlet
sh build.sh            # builds libtorchlet.so with the right flags for your CPU
sh build.sh test       # optional: C++ correctness suites
python test_py.py      # optional: Python test suite
python bench.py        # optional: benchmark
```

Make it importable from anywhere:

```sh
SP=$(python -c "import site;print(site.getusersitepackages())")
mkdir -p "$SP" && echo "$PWD" > "$SP/torchlet.pth"
```

## Quick start

```python
import torchlet as ml

ml.config(threads=4)                               # change settings any time
model = ml.Llama(vocab=256, C=64, H=4, layers=2, max_T=64)
data = list(open("text.txt", "rb").read())         # byte-level tokens
losses = ml.fit(model, data, steps=300, B=8, T=32, lr=3e-3, optimizer="adamw")
print(model.generate([72, 101], 40, temperature=0.8, top_k=20))   # uses the KV cache

opt = ml.optim.Lion(model.parameters(), lr=1e-4)   # every piece is usable on its own
opt.lr = 5e-5; opt.set("beta2", 0.95)
```

Individual ops: `ml.rms_norm`, `ml.swiglu`, `ml.rope`, `ml.flash_attention`, `ml.cross_entropy(..., ignore_index=-100)`, `ml.linear_t`, `ml.clip_grad_norm`.

## Measured on a phone (armv8l, 8 cores, 4 threads)

| Test | Result |
|---|---|
| matmul 256x256 | 5.2 ms (6.5 GFLOPS) |
| GPT fwd+bwd (C=64, 2 layers, B=4, T=32) | 48.8 ms |
| Llama fwd+bwd, same size | 45.3 ms |
| generate, no KV cache | 56 tokens/s |
| generate, KV cache | 284 tokens/s |
| peak memory (small Llama) | 26 MB |

`ml.autotune()` picks the best kernel and thread count for your device. Numbers vary by device.

## Layout

```
tensor.hpp kernels.hpp alloc.hpp      tensors, autograd, GEMM, allocator
attention.hpp batched.hpp layers.hpp  attention, batched matmul, conv/embedding/norm layers
nn.hpp ops2.hpp flash.hpp optim.hpp   LLM ops, flash attention + KV cache, optimizers
capi.cpp                              C API (ctypes)
torchlet/                             Python package
test9.cpp test10.cpp test_py.py       tests
```

## Limitations

CPU only, fp32 only. Missing so far: `cat` / slicing / `topk`, Conv2d and pooling, optimizer state save/load, grouped-query attention, multi-prompt batched generation. The prebuilt `.so` is architecture specific; build from source for your device.

## License

MIT
