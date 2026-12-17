"""Transformer language models.
    GPT(vocab, C=64, H=4, layers=2, max_T=64)                      classic: LayerNorm, GELU MLP, learned positions
    Llama(vocab, C=64, H=4, layers=2, max_T=64)                    modern: RMSNorm, SwiGLU, RoPE, no bias, tied embeddings
Every option can be mixed:  GPT(..., norm="rms", mlp="swiglu", pos="rope", bias=False, tie_weights=True)"""
import math
import random
from . import _core as K
from .nn import Module, Linear, Embedding, LayerNorm, RMSNorm, CausalSelfAttention
from .moe import MoE


class Block(Module):
    def __init__(self, C, H, norm="layer", mlp="gelu", rope=False, bias=True, hidden=None, n_kv=None, moe=None):
        Norm = RMSNorm if norm == "rms" else LayerNorm
        self.mlp_kind = mlp
        self.ln1, self.attn, self.ln2 = Norm(C), CausalSelfAttention(C, H, rope=rope, bias=bias, n_kv=n_kv), Norm(C)
        self.moe = None
        if moe is not None:
            opts = dict(hidden=hidden, mlp=mlp, bias=bias)
            opts.update(moe)
            self.moe = MoE(C, **opts)
        elif mlp == "swiglu":
            hidden = hidden or ((int(8 * C / 3) + 7) // 8) * 8
            self.gate, self.up, self.down = Linear(C, hidden, bias), Linear(C, hidden, bias), Linear(hidden, C, bias)
        else:
            hidden = hidden or 4 * C
            self.fc1, self.fc2 = Linear(C, hidden, bias), Linear(hidden, C, bias)

    def _mlp(self, h, mask=None):
        if self.moe is not None:
            return self.moe(h, mask)
        if self.mlp_kind == "swiglu":
            return self.down(K.swiglu(self.gate(h), self.up(h)))
        return self.fc2(self.fc1(h).gelu())

    def forward(self, x, B, T, lens=None):
        x = x + self.attn(self.ln1(x), B, T, lens)
        mask = None
        if self.moe is not None and lens is not None:  # padding tokens don't count in the router statistics
            mask = [t < lens[b] for b in range(B) for t in range(T)]
        return x + self._mlp(self.ln2(x), mask)

    def forward_cached(self, x, B, n, cache, pos0, starts=None):
        x = x + self.attn.forward_cached(self.ln1(x), B, n, cache, pos0, starts)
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
                 bias=True, tie_weights=False, mlp_hidden=None, n_kv_heads=None, moe=None):
        self.max_T, self.C, self.H, self.pos_kind = max_T, C, H, pos
        self.tok = Embedding(vocab, C)
        if pos == "learned":
            self.pos = Embedding(max_T, C)
        self.blocks = [Block(C, H, norm, mlp, rope=(pos == "rope"), bias=bias, hidden=mlp_hidden, n_kv=n_kv_heads, moe=moe) for _ in range(layers)]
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
        return self.tok.project(h) if self.tied else self.head(h)

    def forward(self, idx, B, T, lens=None):
        """idx: flat list of B*T token ids. lens: valid length of each sequence when right-padded.
        Returns logits (B*T, vocab)."""
        x = self._embed(idx, B, T)
        for blk in self.blocks:
            x = blk(x, B, T, lens)
        return self._logits(self.lnf(x))

    def forward_cached(self, idx, B, n, caches, pos0, starts=None):
        """starts: number of left-padding tokens per row (for batched generation)."""
        x = self.tok(idx)
        if self.pos_kind == "learned":
            pads = starts or [0] * B
            x = x + self.pos([max(0, p - pads[b]) for b in range(B) for p in range(pos0, pos0 + n)])
        for blk, c in zip(self.blocks, caches):
            x = blk.forward_cached(x, B, n, c, pos0, starts)
        return self._logits(self.lnf(x))

    def new_caches(self, batch=1):
        return [K.KVCache(batch, self.max_T, blk.attn.kv_width) for blk in self.blocks]

    @K.no_grad()
    def generate(self, prompt, n, temperature=1.0, top_k=None, top_p=None, seed=None, use_cache=True):
        """Returns prompt + n new tokens. temperature=0 is greedy. use_cache=True decodes one token per
        step with a KV cache (much faster than recomputing the whole context)."""
        if not use_cache:
            rng, ids = random.Random(seed), list(prompt)
            for _ in range(n):
                ctx = ids[-self.max_T:]
                logits = self.forward(ctx, 1, len(ctx))[-1].tolist()
                ids.append(_sample(logits, temperature, top_k, top_p, rng))
            return ids
        return self.generate_batch([prompt], n, temperature, top_k, top_p, seed)[0]

    @K.no_grad()
    def generate_batch(self, prompts, n, temperature=1.0, top_k=None, top_p=None, seed=None, eos_id=None):
        """Generates for several prompts (any lengths) at once. Returns one token list per prompt.
        A row stops growing after it produces eos_id."""
        rng = random.Random(seed)
        seqs = [list(p) for p in prompts]
        if not seqs or any(not s for s in seqs):
            raise ValueError("every prompt needs at least 1 token")
        B = len(seqs)
        done = [False] * B
        caches = self.new_caches(B)

        def pick(logits):
            """One token per row (C++ sampler); a finished row still draws so seeds stay aligned."""
            return K.sample_rows(logits, temperature, top_k, top_p, [rng.random() for _ in range(B)])

        def prefill(limit):
            ctx = [s[-limit:] for s in seqs]
            T = max(len(c) for c in ctx)
            starts = [T - len(c) for c in ctx]
            for c in caches:
                c.reset()
            flat = [t for c, p in zip(ctx, starts) for t in [0] * p + c]
            out = self.forward_cached(flat, B, T, caches, 0, starts)
            return out.index_select(0, [b * T + T - 1 for b in range(B)]), starts

        logits, starts = prefill(self.max_T)
        for step in range(n):
            new = pick(logits)
            for b in range(B):
                if not done[b]:
                    seqs[b].append(new[b])
                    done[b] = new[b] == eos_id
            if step == n - 1 or all(done):
                break
            if len(caches[0]) >= self.max_T:  # window full: restart from the most recent half
                logits, starts = prefill(self.max_T // 2)
            else:
                logits = self.forward_cached(new, B, 1, caches, len(caches[0]), starts)
        return seqs


class Llama(GPT):
    """GPT with RMSNorm + SwiGLU + RoPE + no biases + tied embeddings."""

    def __init__(self, vocab, C=64, H=4, layers=2, max_T=64, **kw):
        opts = dict(norm="rms", mlp="swiglu", pos="rope", bias=False, tie_weights=True)
        opts.update(kw)
        super().__init__(vocab, C, H, layers, max_T, **opts)
