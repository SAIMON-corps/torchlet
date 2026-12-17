# Torchlet

A small PyTorch-style deep learning library with a **C++17 core** (autograd, NEON-tuned kernels, thread pool) and a **Python API** (`import torchlet as ml`).
It was built and tuned on a phone (Termux, 32-bit ARM, 8 cores), trains in fp32, and has no dependencies beyond a C++ compiler and Python 3.

> Status: v0.7. It trains, grows, quantizes and runs small transformers (dense and Mixture-of-Experts) well. It is not a full PyTorch replacement: see [Limitations](#limitations).

## Contents

1. [Install and build](#install-and-build)
2. [Quick start](#quick-start)
3. [Tensors and autograd](#tensors-and-autograd)
4. [Modules and layers](#modules-and-layers)
5. [Models: GPT and Llama](#models-gpt-and-llama)
6. [Training: `fit`, checkpoints, resume, validation](#training)
7. [Optimizers and schedulers](#optimizers-and-schedulers)
8. [Mixture of Experts](#mixture-of-experts)
9. [Quantization (fp16, fp8, fp6, int8, int4)](#quantization)
10. [LoRA and QLoRA](#lora-and-qlora)
11. [Generation and the KV cache](#generation-and-the-kv-cache)
12. [Progressive growing](#progressive-growing)
13. [Speed and memory](#speed-and-memory)
14. [Tests](#tests) · [Layout](#layout) · [Limitations](#limitations) · [License](#license)

---

## Install and build

```sh
pkg install clang python git        # Termux (Linux: apt install clang python3 git)
git clone https://github.com/SAIMON-corps/torchlet
cd torchlet
sh build.sh                         # builds libtorchlet.so with the right flags for your CPU
sh build.sh test                    # optional: C++ correctness suites
```

Make it importable from anywhere:

```sh
SP=$(python -c "import site;print(site.getusersitepackages())")
mkdir -p "$SP" && echo "$PWD" > "$SP/torchlet.pth"
```

The prebuilt `.so` is architecture specific, so build from source on each device. Compiler flags used on ARM: `-O3 -ffast-math -march=armv8-a -mfpu=neon-fp-armv8`.

## Quick start

```python
import torchlet as ml

model = ml.Llama(vocab=256, C=64, H=4, layers=2, max_T=64)       # RMSNorm + SwiGLU + RoPE + tied embeddings
data = list(open("text.txt", "rb").read())                        # byte-level tokens
losses = ml.fit(model, data, steps=300, B=8, T=32, lr=3e-3, optimizer="adamw")
print(model.generate([72, 101], 40, temperature=0.8, top_k=20))   # KV cache, C++ sampler
ml.save(model, "model.tl")
ml.load(model, "model.tl")
```

Kernel and thread count are tuned automatically on first import (see [Speed and memory](#speed-and-memory)); there is nothing to call.

---

## Tensors and autograd

```python
x = ml.randn(4, 10, requires_grad=True)
w = ml.randn(10, 3, scale=0.1, requires_grad=True)
loss = ml.cross_entropy(x @ w, [0, 2, 1, 1])        # class ids are Python ints
loss.backward()
print(w.grad.tolist(), loss.item())

with ml.no_grad():                                   # also usable as a decorator
    y = x @ w
```

- Reverse-mode autograd with broadcasting, lazy gradient allocation and a buffer-reuse allocator.
- There is no bool or int dtype: comparisons return 0/1 float tensors and `==` stays identity (tensors are hashable); use `.eq()` / `.ne()`.
- Everything is fp32. Quantization is for storing and running a model, not for training (see below).

### A broad PyTorch-style API

| Area | Functions |
|---|---|
| Math | `sqrt abs pow sin cos tan atan erf log1p expm1 rsqrt clamp sign floor ceil round exp log tanh sigmoid relu`, `maximum minimum atan2` |
| Compare / select | `< <= > >=`, `.eq() .ne()`, `where`, `masked_fill`, `tril`, `triu` |
| Shapes | `reshape view permute transpose expand repeat flip roll movedim narrow clone`, `cat stack split chunk`, slicing (`x[:, -1]`, `x[..., ::2]`, index lists), `gather scatter scatter_add`, `einsum` |
| Reductions | `sum mean` (several dims), `max min amax amin argmax argmin sort argsort topk cumsum prod var std norm logsumexp`, `softmax(dim)`, `log_softmax(dim)` |
| Creation | `zeros ones full arange linspace eye randn rand randint randperm bernoulli multinomial`, `*_like` |
| In place | `copy_ fill_ zero_ add_ mul_ uniform_ normal_ clamp_` |
| `ml.nn.functional` (`F`) | activations, `linear`, `normalize`, `one_hot`, `pad`, `interpolate`, adaptive pooling, `scaled_dot_product_attention`, losses: `mse_loss l1_loss smooth_l1_loss huber_loss binary_cross_entropy[_with_logits] nll_loss cross_entropy kl_div cosine_similarity` |
| `ml.nn.init` | `xavier_* kaiming_* normal_ uniform_ trunc_normal_ orthogonal_ eye_ constant_ zeros_ ones_` |

`cross_entropy` supports `ignore_index`, `label_smoothing`, class `weight`, soft targets and `(N, C, d)` layouts. `torchlet.nn.Linear` stores weights as `(in, out)`; `F.linear` and `nn.init` follow torch's `(out, in)` unless you pass `linear=True`.

```python
w = ml.nn.Parameter(ml.zeros(10, 3))
ml.nn.init.xavier_uniform_(w)
loss = ml.nn.functional.cross_entropy(x @ w, [0, 2, 1, 1], label_smoothing=0.1)
```

## Modules and layers

```python
class Net(ml.nn.Module):
    def __init__(self):
        self.fc1, self.fc2 = ml.nn.Linear(10, 32), ml.nn.Linear(32, 3)
    def forward(self, x):
        return self.fc2(self.fc1(x).relu())

net = Net()
net.parameters()                 # trainable tensors
net.named_parameters()           # ("fc1.W", tensor), ...
net.state_dict(); net.load_state_dict(sd)
net.train(); net.eval()
net.register_forward_hook(lambda m, inp, out: None)
```

Layers: `Linear Embedding LayerNorm RMSNorm Dropout Conv1d Conv2d MaxPool2d AvgPool2d BatchNorm1d/2d GroupNorm InstanceNorm AdaptiveAvg/MaxPool2d Upsample Flatten Sequential ModuleList ModuleDict`, activations (`ReLU Tanh GELU SiLU ...`), losses as modules, `MultiheadAttention`, `TransformerEncoderLayer / TransformerEncoder`, `RNN LSTM GRU` (not bidirectional), `CausalSelfAttention` (flash attention, RoPE, grouped-query).

Also: `apply`, `children`, `modules`, `requires_grad_`, `register_buffer`, `add_module`, `float/to/cpu` (no-ops), `memory_bytes()`.

```python
dataset = ml.TokenDataset(tokens, T=64)
loader = ml.DataLoader(dataset, batch_size=8, shuffle=True)
for xs, ys in loader: ...
```

## Models: GPT and Llama

```python
ml.GPT(vocab, C=64, H=4, layers=2, max_T=64)       # LayerNorm, GELU MLP, learned positions
ml.Llama(vocab, C=64, H=4, layers=2, max_T=64)     # RMSNorm, SwiGLU, RoPE, no bias, tied embeddings
```

Every option can be mixed: `GPT(..., norm="rms", mlp="swiglu", pos="rope", bias=False, tie_weights=True)`.

| Option | Meaning |
|---|---|
| `n_kv_heads=2` | grouped-query attention (fewer key/value heads, smaller KV cache) |
| `mlp_hidden=N` | FFN hidden width (default `8C/3` rounded for SwiGLU, `4C` for GELU) |
| `moe=dict(...)` | Mixture of Experts instead of the FFN, see below |

Forward pass: `logits = model(xs, B, T)` where `xs` is a flat list of `B*T` token ids; `lens=[...]` marks right-padded rows.

## Training

```python
losses = ml.fit(model, data, steps=2000, B=8, T=196, lr=3e-3, warmup=100, clip=1.0,
                optimizer="adamw8bit", accum_steps=4)
```

`data` is a flat token list (random windows of length `T`) or a list of token lists (variable length, padded, padding ignored by the loss).
`optimizer` is a name (`adamw adam adamw8bit adam8bit sgd lion rmsprop adagrad`) or an optimizer object. MoE balance losses are added automatically.

### Long runs: checkpoints, bit-exact resume, validation

```python
info = {}
ml.fit(model, train_tokens, steps=100_000, B=4, T=196, lr=3e-3, warmup=500, optimizer="adamw8bit",
       ckpt="run.ckpt", ckpt_minutes=30,          # full checkpoint every 30 min (and at the end)
       resume=True,                               # carry on from run.ckpt if it exists
       max_minutes=240,                           # stop after 4 h (a checkpoint is written); run again to continue
       val_data=val_tokens, val_every=1000,       # held-out loss, info["val"] = [(step, loss), ...]
       best_path="best.tl",                       # weights of the best held-out loss
       on_step=lambda step, loss, model, opt: False,   # callback, return True to stop
       meta={"phase": "pretrain"}, info=info)
print(info)   # step, tokens, val, stopped, best
```

A checkpoint stores the weights, optimizer state (also 8-bit), scheduler, the data order, the C++ and Python random streams (router noise, dropout) and the growth log. A resumed run is **bit-identical** to an uninterrupted one (tested with 8-bit AdamW and router noise). The previous checkpoint is kept as `run.ckpt.prev`. Writes are atomic: an interrupted save never destroys the old file.

Manual versions:

```python
ml.save_checkpoint("ck.tl", model, opt, sch, step=100)
extra = ml.load_checkpoint("ck.tl", model, opt, sch)
ml.evaluate(model, val_tokens, B=8, T=196)         # same windows every call, so numbers compare across phases
ml.peak_memory_mb()
```

`ml.save` / `ml.load` use a safe pickle reader: a model file cannot run code.

## Optimizers and schedulers

SGD (momentum / Nesterov), Adam, AdamW, **Adam8bit / AdamW8bit** (block-wise 8-bit moments, about 4x less optimizer memory, same quality in tests), Lion, RMSprop, Adagrad. All hyperparameters are live-editable (`opt.lr = 1e-4; opt.set("beta2", 0.95)`), and state can be saved and restored exactly (`opt.state_dict()`).
The update step is fused NEON code. Parameter groups: `ml.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}])`.

Schedulers (all with warm-up, all usable as pure functions via `.lr_at(step)`): `Cosine CosineRestarts OneCycle Linear Polynomial Step MultiStep Exponential Lambda ReduceOnPlateau`.

```python
opt = ml.AdamW8bit(model.parameters(), lr=3e-3, weight_decay=0.1)
sch = ml.sched.Cosine(opt, total=1000, warmup=50, min_lr=3e-4)
...
opt.step(); sch.step()
```

---

## Mixture of Experts

```python
model = ml.Llama(1024, C=192, H=6, layers=6, max_T=196,
                 moe=dict(n_experts=8, top_k=2, router="sigmoid", n_shared=1))
ml.fit(model, data, steps=300, B=4, T=196)         # balance losses are added automatically
print(ml.moe_usage(model))                         # share of tokens per expert, per layer
print(ml.grow.param_counts(model))                 # total / active / trainable parameters
```

| `moe=dict(...)` option | Meaning |
|---|---|
| `n_experts`, `top_k` | number of experts and how many each token uses |
| `router` | `"softmax"` (Mixtral) or `"sigmoid"` (DeepSeek-V3: a bias that balances load without extra loss) |
| `n_shared` | experts every token goes through |
| `hidden`, `mlp`, `bias` | size and type (`"swiglu"` / `"gelu"`) of each expert |
| `aux_weight`, `z_weight` | load-balancing loss and router z-loss weights |
| `balance_rate` | speed of the sigmoid router's balancing bias |
| `noise` | noise added to router logits while training |
| `capacity_factor` | cap on tokens per expert while training (`None` = no cap) |
| `fused` | run all experts in one C++ call (default) |

Experts run in parallel threads. Padding tokens are left out of the routing statistics. Routers always stay fp32. Works with the KV cache, LoRA, quantization, 8-bit optimizers and checkpoints.

**Active parameters** = everything except the `n_experts - top_k` unused routed experts per layer. Embedding, attention, routers, shared experts and the `top_k` chosen experts count. `ml.grow.param_counts(model)["active"]` reports it.

### Upcycling a dense model

```python
dense = ml.Llama(256, C=64, H=4, layers=2)
ml.upcycle_moe(dense, n_experts=4, top_k=2)        # each expert starts as a copy: same outputs at first
ml.freeze_experts(dense)                           # train only the router
ml.upcycle_moe(model, sources=[a, b, c])           # or merge experts from separately trained models
```

Not included: expert-choice routing.

## Quantization

Weights are stored compressed and decoded while they are used; activations stay fp32. This is for smaller files and less memory at inference, and as a frozen base for training new parts.

```python
ml.quantize(model, "int8")                         # "fp16" | "fp8" | "fp6" | "int8" | "int4"
ml.quantize(model, "int4", group=64, skip=("head",), embeddings=True)
print(model.memory_bytes())
ml.save(model, "m-int8.tl")
# to load: build the same model, quantize with the same format, then ml.load(model, "m-int8.tl")
```

Measured on a small test model (C=64, 2 layers; real models and text will differ):

| format | weight error | size vs fp32 | notes |
|---|---|---|---|
| fp16 | 0.02% | 50% | near lossless |
| int8 | 0.6% | 27% | usually the best choice; fastest quantized decode |
| fp8 | 2.5% | 27% | |
| fp6 | 5.0% | 20% | |
| int4 | 8.1% | 16% | group-wise scales; smallest |

Details:
- Covers `Linear` and `Embedding` (also the tied output head). MoE routers stay fp32 because rounding them changes the routing.
- Small-batch decoding (1 to 8 tokens) multiplies straight from the int8 / int4 codes without decoding the matrix first.
- Gradients flow *through* quantized layers to the activations, so a quantized base can be frozen while new fp32 parts train (see [Progressive growing](#progressive-growing)).
- `quantize()` leaves the model in eval mode; call `model.train()` to train with a frozen quantized base.

Check what quantizing costs before you commit:

```python
rep = ml.quant.quantize_checked(model, "int8", lambda m: ml.evaluate(m, val_tokens, 8, 196),
                                max_rel=0.01, backup="model-fp32.tl")
print(rep)     # {"before": ..., "after": ..., "rel": ..., "ok": True}   ok = loss rose by at most 1%
```

## 8-bit optimizers

`Adam8bit` / `AdamW8bit` keep both moments in 8 bits with block-wise scaling (about 4x less state than fp32). They train like their fp32 versions in tests (final loss within 1%), checkpoint and resume exactly, and work with LoRA and MoE.

## LoRA and QLoRA

```python
ml.apply_lora(model, r=8, alpha=16, dropout=0.0, targets=("attn",))   # targets=None: every Linear
opt = ml.AdamW8bit(model.parameters(), lr=1e-3)                        # only the adapters train
ml.save_lora(model, "adapter.tl")                                      # tiny file
ml.load_lora(model, "adapter.tl")                                      # after apply_lora with the same settings
ml.merge_lora(model)                                                   # fold into the weights
```

- The adapter starts at zero: outputs are unchanged until training.
- On a quantized base (QLoRA style) the base stays frozen and compressed. `merge_lora` decodes, adds the update and quantizes again in the same format (`requantize=True`).

---

## Generation and the KV cache

```python
out = model.generate([72, 101], 50, temperature=0.8, top_k=40, top_p=0.95, seed=1)   # prompt + 50 tokens
outs = model.generate_batch([[72, 105], [65]], 50, temperature=0.0, eos_id=0)        # any prompt lengths
```

- Cached decoding: one token per step with a per-layer KV cache. When the window (`max_T`) fills, decoding restarts from the most recent half.
- The KV cache grows with the text actually generated (capacity doubles, up to `max_T`), so a model with a long `max_T` does not pay for it up front. `cache.nbytes()` shows the memory in use.
- Sampling (greedy, temperature, top-k, top-p) runs in C++ and is reproducible with `seed`. Batched generation equals one-by-one generation.
- Grouped-query attention (`n_kv_heads`) makes the cache smaller; MoE decode reads only the chosen experts.

```python
caches = model.new_caches(batch=1)                       # low-level
logits = model.forward_cached(ids, 1, len(ids), caches, 0)
```

---

## Progressive growing

Make a trained model bigger without throwing away what it learned. Every step starts as a **function-preserving** change (new output projections are zero), so the grown model gives the same outputs until training moves it. Works on fp32 and on quantized models (the quantized base stays compressed and frozen; new parts are plain fp32).

```python
ml.grow.add_experts(model, 1)          # a new routed expert in every MoE layer, admitted gradually
ml.grow.add_shared_expert(model, 128)  # a new always-on expert, starts at exactly 0 (never touches the router)
ml.grow.add_blocks(model, 1)           # a new transformer block that starts as the identity (at=index to insert)
ml.grow.widen_experts(model, 32)       # wider FFNs, fp32 models only
ml.grow.freeze_base(model)             # train only the new parts + routers (+ LoRA adapters)
ml.grow.param_counts(model)            # {"total", "trainable", "active", "bytes"}
```

How a new routed expert is introduced (`add_experts(model, n, hidden=None, ramp_steps=500, hold=20.0)`): its last projection is zero, its router column is small noise and its router *selection bias* starts at `-hold`. The router cannot pick it, so outputs are exactly unchanged. During training the bias rises by `hold/ramp_steps` per step and the expert is admitted gradually (a sigmoid router keeps balancing it afterwards). Keep routers trainable (`freeze_base` does). Once admitted, the router weights of existing experts are renormalized slightly: a short low-learning-rate training phase recovers that.

### Structure log, rebuild, rollback

Every growth step, `quantize`, `apply_lora` and `merge_lora` is recorded (`ml.grow.history(model)`) and saved in the checkpoints that `ml.fit` writes. `ml.grow.build` replays them:

```python
factory = lambda: ml.Llama(1024, C=192, H=6, layers=6, max_T=196, moe=dict(n_experts=4, top_k=2, router="sigmoid"))
model = ml.grow.build(factory, "phase2.ckpt")     # smallest model + replayed growth + weights: exactly as saved
rolled_back = ml.grow.build(factory, "phase1.ckpt")   # rollback = build from the earlier checkpoint
```

### A full pretrain, quantize, expand, train, validate loop

```python
import torchlet as ml

factory = lambda: ml.Llama(1024, C=192, H=6, layers=6, max_T=196,
                           moe=dict(n_experts=4, top_k=2, router="sigmoid"))
model = ml.grow.build(factory, "p0.ckpt")                                   # resumes if p0.ckpt exists
ml.fit(model, train, steps=50_000, B=4, T=196, lr=3e-3, warmup=500, optimizer="adamw8bit",
       ckpt="p0.ckpt", ckpt_minutes=30, resume=True, val_data=val, val_every=2000, best_path="p0-best.tl")
base_loss = ml.evaluate(model, val, 8, 196)

rep = ml.quant.quantize_checked(model, "int8", lambda m: ml.evaluate(m, val, 8, 196), max_rel=0.01)
assert rep["ok"], rep                                                       # keep going only if within 1%
ml.save_checkpoint("q.ckpt", model, growth=ml.grow.history(model))          # restore point before growing

ml.grow.add_shared_expert(model, 64)
ml.grow.add_experts(model, 1, ramp_steps=500)
ml.grow.freeze_base(model)                                                  # new parts + routers only
model.train()
ml.fit(model, fresh_tokens, steps=3000, B=4, T=196, lr=2e-4, optimizer="adamw8bit",
       ckpt="p1.ckpt", ckpt_minutes=30, resume=True)
new_loss = ml.evaluate(model, val, 8, 196)
if new_loss > base_loss * 1.005:                                            # regressed: roll back
    model = ml.grow.build(factory, "q.ckpt")
```

---

## Speed and memory

Everything below is on by default; nothing needs to be called.

| Feature | What it does |
|---|---|
| NEON kernels | 4x8 packed GEMM micro-kernel, fused Adam/AdamW/8-bit updates, vector exp, flash attention with 4-way dot products |
| Small-batch path | decoding (1 to 4 rows) streams weight rows directly instead of packing |
| Quantized decode | multiplies straight from int8 / int4 codes |
| Flash attention | online softmax, no `T x T` matrix; attention threads start earlier |
| Fused MoE | all experts in one C++ call, run in parallel |
| Thread pool | persistent workers that spin briefly (`ml.config(spin_us=0)` saves battery) |
| C++ sampler | no per-token Python loop over the vocabulary |
| Lazy KV cache | memory follows the text, not `max_T` |
| Auto-tune | first import on a device times the kernels and thread counts (~0.2 s), keeps the best of two interleaved rounds, caches the result in `~/.cache/torchlet`, applies it on every import. A result measured while the CPU was slowing down is not cached. Re-runs after 30 days |

Control:

```python
ml.config(threads=4, kernel=0, cache_mb=8, spin_us=200, seed=0)   # change anything at any time; returns the settings
ml.autotune()                                                     # re-run the tuner by hand (at most 6 threads)
ml.info()                                                         # version, threads, kernel, cache
```

Environment: `TORCHLET_THREADS`, `TORCHLET_KERNEL`, `TORCHLET_CACHE_MB`, `TORCHLET_AUTOTUNE=0` (turn the automatic tuning off), `TORCHLET_CACHE_DIR`, `TORCHLET_LIB`.

Measured on a realme narzo 50i class phone (armv8l, 8 cores, 4 threads, cool): matmul 256x256 about 7 GFLOPS; small Llama (C=64, 2 layers, B=4, T=32) forward+backward 28.6 ms; cached generation about 380 tokens/s fp32 and 420 tokens/s int8 for that tiny model (mostly Python call overhead); peak memory 40 MB. Sustained speed drops 30 to 50% when the phone gets hot, so benchmark after a cool-down. For larger models sampling and the output head dominate and the C++ sampler helps most.

Measured peak memory (x86, whole process, 8.2M-parameter MoE Llama with 4.6M active, T=196, 8-bit AdamW): about 167 MB with `B=2` and 240 MB with `B=4`; use `B=2, accum_steps=2` to get the memory of `B=2` with the batch of `B=4`. `cache_mb` has almost no effect on the peak.

Rules of thumb for sizing training on a phone (estimates, not promises): about 6 FLOPs per active parameter per token, 3 to 4 GFLOPS sustained at 4 threads, about 10 bytes per parameter for fp32 weights + gradients + 8-bit Adam state.

## Tests

```sh
sh build.sh test        # C++: kernels, autograd, allocator
python test_py.py       # core API
python test_v07.py      # features: cat/slicing/topk, Conv2d, quantization, LoRA, 8-bit Adam, resume
python test_moe.py      # Mixture of Experts
python test_ops.py      # tensor ops
python test_nn2.py      # functional API, layers, init, parameter groups
python test_grow.py     # growing, frozen int8 base, bit-exact resume, rollback, C++ sampler, KV cache
python bench.py         # benchmark
```

Each prints `ALL PASS` on success.

## Layout

```
tensor.hpp kernels.hpp alloc.hpp        tensors, autograd, GEMM, allocator
simd.hpp                                NEON kernels
attention.hpp batched.hpp layers.hpp    attention, batched matmul, conv / embedding / norm layers
nn.hpp ops2.hpp flash.hpp optim.hpp     LLM ops, flash attention + KV cache, optimizers
extra.hpp quant.hpp moe.hpp ops3.hpp    cat/slicing/topk, Conv2d, quantization, MoE, math/gather/sort ops
capi.cpp                                C API (ctypes), sampler, random-state save/restore
torchlet/                               Python package (nn, optim, sched, models, moe, quant, lora, grow, train, data, tune)
test9.cpp test10.cpp test_*.py          tests
```

## Limitations

CPU only; training math is fp32 (there is no fp16/bf16 training). Quantization covers `Linear` and `Embedding` weights, not Conv layers. Not included: ConvTranspose and 3-D convolutions, grouped or dilated convolutions, bidirectional RNNs, bool / int dtypes, double backward, expert-choice MoE routing, width (embedding size) growth, ONNX export, distributed training. Growing supports GPT / Llama models (new experts, shared experts, blocks, wider FFNs). The prebuilt `.so` is architecture specific.

## License

MIT
