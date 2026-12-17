"""torchlet: a small PyTorch-style library with a C++ core (autograd, threaded NEON-ready kernels).

    import torchlet as ml
    ml.config(threads=4, cache_mb=8)        # change settings at any time, from any program
    model = ml.models.Llama(vocab=256, C=128, H=4, layers=4, max_T=128)
    opt = ml.optim.AdamW(model.parameters(), lr=3e-4)
"""
from ._core import (Tensor, tensor, zeros, ones, full, randn, rand, matmul, bmm, transpose,
                    cross_entropy, embedding, layer_norm, rms_norm, gelu, silu, swiglu, linear_t, rope,
                    attention, flash_attention, dropout, conv1d, KVCache, clip_grad_norm,
                    config, info, set_num_threads, get_num_threads, set_gemm_kernel, get_gemm_kernel,
                    set_cache_mb, release_cache, manual_seed, set_spin_us,
                    no_grad, is_grad_enabled, cat, stack, split, chunk, topk, argmax,
                    conv2d, max_pool2d, avg_pool2d, batch_norm, sample_rows, get_rng_state, set_rng_state)
from . import _ops
from ._ops import *
globals().update(_ops.FUNCS)
from . import nn, optim, sched, models, train, tune, data, quant, lora, moe
from . import functional, init, layers_extra, grow
from .layers_extra import *
for _n in layers_extra.__all__:
    setattr(nn, _n, getattr(layers_extra, _n))
nn.functional, nn.init = functional, init
cross_entropy = functional.cross_entropy  # same fused kernel by default, plus label smoothing / weights / soft targets
from .nn import (Module, Linear, Embedding, LayerNorm, RMSNorm, Dropout, Conv1d, ReLU, Tanh, GELU, SiLU,
                 Sequential, CausalSelfAttention, save, load, set_training,
                 Conv2d, MaxPool2d, AvgPool2d, Flatten, BatchNorm, BatchNorm1d, BatchNorm2d,
                 save_checkpoint, load_checkpoint)
from .optim import SGD, Adam, AdamW, Adam8bit, AdamW8bit, Lion, RMSprop, Adagrad
from .models import GPT, Llama
from .train import get_batch, pad_batch, cosine_lr, fit, evaluate, peak_memory_mb
from .tune import autotune
from .moe import MoE, FeedForward, aux_loss, moe_usage, upcycle_moe, freeze_experts
from .data import Dataset, ListDataset, TokenDataset, DataLoader
from .quant import quantize
from .lora import apply_lora, merge_lora, save_lora, load_lora, lora_state_dict

__version__ = "0.7"
tune.auto_default()  # per-device kernel/thread choice: cached after the first import, no call needed
