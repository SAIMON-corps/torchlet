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
                    set_cache_mb, release_cache, manual_seed)
from . import nn, optim, sched, models, train, tune
from .nn import (Module, Linear, Embedding, LayerNorm, RMSNorm, Dropout, Conv1d, ReLU, Tanh, GELU, SiLU,
                 Sequential, CausalSelfAttention, save, load, set_training)
from .optim import SGD, Adam, AdamW, Lion, RMSprop, Adagrad
from .models import GPT, Llama
from .train import get_batch, pad_batch, cosine_lr, fit
from .tune import autotune

__version__ = "0.6"
