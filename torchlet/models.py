"""Transformer language models.
    GPT(vocab, C=64, H=4, layers=2, max_T=64)                      classic: LayerNorm, GELU MLP, learned positions
    Llama(vocab, C=64, H=4, layers=2, max_T=64)                    modern: RMSNorm, SwiGLU, RoPE, no bias, tied embeddings
Every option can be mixed:  GPT(..., norm="rms", mlp="swiglu", pos="rope", bias=False, tie_weights=True)"""
import math
import random
from . import _core as K
from .nn import Module, Linear, Embedding, LayerNorm, RMSNorm, CausalSelfAttention


class Block(Module):
    def __init__(self, C, H, norm="layer", mlp="gelu", rope=False, bias=True, hidden=None):
        Norm = RMSNorm if norm == "rms" else LayerNorm
        self.mlp_kind = mlp
        self.ln1, self.attn, self.ln2 = Norm(C), CausalSelfAttention(C, H, rope=rope, bias=bias), Norm(C)
        if mlp == "swiglu":
            hidden = hidden or ((int(8 * C / 3) + 7) // 8) * 8
            self.gate, self.up, self.down = Linear(C, hidden, bias), Linear(C, hidden, bias), Linear(hidden, C, bias)
        else:
            hidden = hidden or 4 * C
            self.fc1, self.fc2 = Linear(C, hidden, bias), Linear(hidden, C, bias)

    def _mlp(self, h):
        if self.mlp_kind == "swiglu":
            return self.down(K.swiglu(self.gate(h), self.up(h)))
        return self.fc2(self.fc1(h).gelu())

    def forward(self, x, B, T, lens=None):
        x = x + self.attn(self.ln1(x), B, T, lens)
        return x + self._mlp(self.ln2(x))

    def forward_cached(self, x, B, n, cache, pos0):
        x = x + self.attn.forward_cached(self.ln1(x), B, n, cache, pos0)
        return x + self._mlp(self.ln2(x))


def _sample(logits, temperature, top_k, top_p, rng):
    if temperature is None or temperature <= 0:
        return max(range(len(logits)), key=logits.__getitem__)
    logits = [l / temperature for l in logits]
    if top_k:
        cut = sorted(logits, reverse=True)[min(top_k, len(logits)) - 1]
        logits = [l if l >= cut else -1e30 for l in logits]
    m = max(logits)
    w = [math.exp(l - m) for l in logits]
    if top_p and top_p < 1.0:
        order = sorted(range(len(w)), key=w.__getitem__, reverse=True)
        total, acc, keep = sum(w), 0.0, set()
        for i in order:
            keep.add(i)
            acc += w[i] / total
            if acc >= top_p:
                break
        w = [x if i in keep else 0.0 for i, x in enumerate(w)]
    return rng.choices(range(len(w)), weights=w)[0]


class GPT(Module):
    def __init__(self, vocab, C=64, H=4, layers=2, max_T=64, norm="layer", mlp="gelu", pos="learned",
                 bias=True, tie_weights=False, mlp_hidden=None):
        self.max_T, self.C, self.H, self.pos_kind = max_T, C, H, pos
        self.tok = Embedding(vocab, C)
        if pos == "learned":
            self.pos = Embedding(max_T, C)
        self.blocks = [Block(C, H, norm, mlp, rope=(pos == "rope"), bias=bias, hidden=mlp_hidden) for _ in range(layers)]
        self.lnf = RMSNorm(C) if norm == "rms" else LayerNorm(C)
        self.tied = tie_weights
        if not tie_weights:
            self.head = Linear(C, vocab, bias)

    def _embed(self, idx, B, T, pos0=0):
        x = self.tok(idx)
        if self.pos_kind == "learned":
            x = x + self.pos(list(range(pos0, pos0 + T)) * B)
        return x

    def _logits(self, h):
        return K.linear_t(h, self.tok.W) if self.tied else self.head(h)

    def forward(self, idx, B, T, lens=None):
        """idx: flat list of B*T token ids. lens: valid length of each sequence when right-padded.
        Returns logits (B*T, vocab)."""
        x = self._embed(idx, B, T)
        for blk in self.blocks:
            x = blk(x, B, T, lens)
        return self._logits(self.lnf(x))

    def forward_cached(self, idx, B, n, caches, pos0):
        x = self._embed(idx, B, n, pos0)
        for blk, c in zip(self.blocks, caches):
            x = blk.forward_cached(x, B, n, c, pos0)
        return self._logits(self.lnf(x))

    def new_caches(self, batch=1):
        return [K.KVCache(batch, self.max_T, self.C) for _ in self.blocks]

    def generate(self, prompt, n, temperature=1.0, top_k=None, top_p=None, seed=None, use_cache=True):
        """Returns prompt + n new tokens. temperature=0 is greedy. use_cache=True decodes one token per
        step with a KV cache (much faster than recomputing the whole context)."""
        rng = random.Random(seed)
        ids = list(prompt)
        if not use_cache:
            for _ in range(n):
                ctx = ids[-self.max_T:]
                logits = self.forward(ctx, 1, len(ctx)).tolist()[-1]
                ids.append(_sample(logits, temperature, top_k, top_p, rng))
            return ids
        caches = self.new_caches(1)

        def prefill(tokens):
            for c in caches:
                c.reset()
            return self.forward_cached(tokens, 1, len(tokens), caches, 0).tolist()[-1]

        logits = prefill(ids[-self.max_T:])
        for _ in range(n):
            nxt = _sample(logits, temperature, top_k, top_p, rng)
            ids.append(nxt)
            if len(caches[0]) >= self.max_T:  # window full: restart from the most recent half
                logits = prefill(ids[-(self.max_T // 2):])
            else:
                logits = self.forward_cached([nxt], 1, 1, caches, len(caches[0])).tolist()[0]
        return ids


class Llama(GPT):
    """GPT with RMSNorm + SwiGLU + RoPE + no biases + tied embeddings."""

    def __init__(self, vocab, C=64, H=4, layers=2, max_T=64, **kw):
        opts = dict(norm="rms", mlp="swiglu", pos="rope", bias=False, tie_weights=True)
        opts.update(kw)
        super().__init__(vocab, C, H, layers, max_T, **opts)
