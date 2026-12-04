#pragma once
// Flash attention (online softmax, never stores the T x T score matrix) and the KV cache for generation.
#include "tensor.hpp"

namespace mt {

// ---------- flash attention (CPU) ----------
// q: (B*Tq, C), k,v: (B*Tk, C), C = H*hd. Keys are processed in blocks of 64 with an online
// softmax (running max + running sum), so the score matrix is never stored: extra memory is two
// floats per query row. Backward recomputes the probabilities from those two floats.
//   causal: query i sees keys j <= i + (Tk - Tq)   (Tq == Tk for training, Tq == 1 for decoding)
//   lens:   optional valid key count per batch row (right padding); keys >= lens[b] are masked
struct AttnShape {
    int B, H, Tq, Tk, C, hd;
    bool causal;
    float scale;
    const int* lens;
};
inline int attn_klen(const AttnShape& s, int b) { return s.lens ? std::min(s.Tk, std::max(0, s.lens[b])) : s.Tk; }
inline int attn_jmax(const AttnShape& s, int i, int kl) { return s.causal ? std::min(kl, i + (s.Tk - s.Tq) + 1) : kl; }

inline void flash_fwd(const AttnShape& s, const float* Q, const float* K, const float* V, long kbs, float* O, float* St) {
    long work = (long)s.B * s.H * s.Tq * s.Tk * s.hd / (s.causal ? 2 : 1);
    parallel_for(s.B * s.H, work, [&](int b0, int b1) {
        constexpr int BC = 64;
        float sc[BC];
        for (int bh = b0; bh < b1; bh++) {
            int b = bh / s.H, h = bh % s.H;
            int kl = attn_klen(s, b);
            const float* Kb = K + (long)b * kbs + (long)h * s.hd;
            const float* Vb = V + (long)b * kbs + (long)h * s.hd;
            for (int i = 0; i < s.Tq; i++) {
                const float* qi = Q + ((long)b * s.Tq + i) * s.C + (long)h * s.hd;
                float* oi = O + ((long)b * s.Tq + i) * s.C + (long)h * s.hd;
                float* st = St + ((long)bh * s.Tq + i) * 2;
                std::memset(oi, 0, sizeof(float) * s.hd);
                int jm = attn_jmax(s, i, kl);
                if (jm <= 0) { st[0] = 0.f; st[1] = 0.f; continue; }
                float m = -1e30f, l = 0.f;
                for (int j0 = 0; j0 < jm; j0 += BC) {
                    int jn = std::min(BC, jm - j0);
                    float bm = -1e30f;
                    for (int t = 0; t < jn; t++) {
                        sc[t] = dot(qi, Kb + (long)(j0 + t) * s.C, s.hd) * s.scale;
                        bm = std::max(bm, sc[t]);
                    }
                    if (bm > m) {
                        float corr = fast_exp(m - bm);
                        l *= corr;
                        for (int d = 0; d < s.hd; d++) oi[d] *= corr;
                        m = bm;
                    }
                    float lb = 0.f;  // separate loops: the exp loop vectorizes, the axpy loop streams V rows
                    for (int t = 0; t < jn; t++) { sc[t] = fast_exp(sc[t] - m); lb += sc[t]; }
                    l += lb;
                    for (int t = 0; t < jn; t++) axpy1(oi, Vb + (long)(j0 + t) * s.C, sc[t], s.hd);
                }
                float inv = 1.f / l;
                for (int d = 0; d < s.hd; d++) oi[d] *= inv;
                st[0] = m;
                st[1] = inv;
            }
        }
    });
}

inline Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, int B, int H, int Tq, int Tk,
                              bool causal, const std::vector<int>& lens = {}) {
    int C = q->shape.back();
    if (C % H != 0 || q->numel() != (size_t)B * Tq * C || k->numel() != (size_t)B * Tk * C || v->numel() != k->numel() ||
        k->shape.back() != C || v->shape.back() != C)
        throw std::runtime_error("flash_attention: bad shapes");
    if (!lens.empty() && (int)lens.size() != B) throw std::runtime_error("flash_attention: lens size");
    int hd = C / H;
    auto lp = std::make_shared<std::vector<int>>(lens);
    AttnShape s{B, H, Tq, Tk, C, hd, causal, 1.f / std::sqrt((float)hd), lp->empty() ? nullptr : lp->data()};
    auto o = out_like_raw({B * Tq, C}, {q, k, v});
    auto stat = std::make_shared<std::vector<float>>((size_t)B * H * Tq * 2);
    flash_fwd(s, q->data.data(), k->data.data(), v->data.data(), (long)Tk * C, o->data.data(), stat->data());
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [q, k, v, op, stat, lp, s]() mutable {
            s.lens = lp->empty() ? nullptr : lp->data();
            const float* St = stat->data();
            long work = (long)s.B * s.H * s.Tq * s.Tk * s.hd / (s.causal ? 2 : 1) * 2;
            parallel_for(s.B * s.H, work, [&](int b0, int b1) {
                for (int bh = b0; bh < b1; bh++) {
                    int b = bh / s.H, h = bh % s.H;
                    int kl = attn_klen(s, b);
                    for (int i = 0; i < s.Tq; i++) {
                        int jm = attn_jmax(s, i, kl);
                        if (jm <= 0) continue;
                        size_t ri = ((size_t)b * s.Tq + i) * s.C + (size_t)h * s.hd;
                        const float* qi = q->data.data() + ri;
                        const float* doi = op->grad.data() + ri;
                        float m = St[((size_t)bh * s.Tq + i) * 2], inv = St[((size_t)bh * s.Tq + i) * 2 + 1];
                        float Di = dot(doi, op->data.data() + ri, s.hd);
                        for (int j = 0; j < jm; j++) {
                            size_t rj = ((size_t)b * s.Tk + j) * s.C + (size_t)h * s.hd;
                            const float* kj = k->data.data() + rj;
                            float p = fast_exp(dot(qi, kj, s.hd) * s.scale - m) * inv;
                            float dp = dot(doi, v->data.data() + rj, s.hd);
                            float ds = p * (dp - Di) * s.scale;
                            if (v->requires_grad) axpy1(v->grad.data() + rj, doi, p, s.hd);
                            if (q->requires_grad) axpy1(q->grad.data() + ri, kj, ds, s.hd);
                            if (k->requires_grad) axpy1(k->grad.data() + rj, qi, ds, s.hd);
                        }
                    }
                }
            });
        };
    }
    return o;
}

// training-time shortcut: causal self attention, q,k,v (B*T, C)
inline Tensor flash_causal(const Tensor& q, const Tensor& k, const Tensor& v, int B, int T, int H) {
    return flash_attention(q, k, v, B, H, T, T, true);
}

// ---------- KV cache for generation (inference only, no autograd) ----------
struct KVCache {
    int B, maxT, C, len = 0;
    std::vector<float> k, v;
    KVCache(int B_, int maxT_, int C_) : B(B_), maxT(maxT_), C(C_), k((size_t)B_ * maxT_ * C_), v((size_t)B_ * maxT_ * C_) {}
};
// append n new positions (k_new, v_new: (B*n, C))
inline void kv_append(KVCache& c, const Tensor& k, const Tensor& v, int n) {
    if (k->numel() != (size_t)c.B * n * c.C || v->numel() != k->numel()) throw std::runtime_error("kv_append: bad shapes");
    if (c.len + n > c.maxT) throw std::runtime_error("kv cache full");
    for (int b = 0; b < c.B; b++) {
        std::memcpy(&c.k[((size_t)b * c.maxT + c.len) * c.C], &k->data[(size_t)b * n * c.C], sizeof(float) * n * c.C);
        std::memcpy(&c.v[((size_t)b * c.maxT + c.len) * c.C], &v->data[(size_t)b * n * c.C], sizeof(float) * n * c.C);
    }
    c.len += n;
}
// causal attention of n new queries (B*n, C) against everything in the cache (call after kv_append)
inline Tensor attention_cached(const Tensor& q, KVCache& c, int H, int n) {
    if (q->numel() != (size_t)c.B * n * c.C || c.C % H != 0) throw std::runtime_error("attention_cached: bad shapes");
    int hd = c.C / H;
    AttnShape s{c.B, H, n, c.len, c.C, hd, true, 1.f / std::sqrt((float)hd), nullptr};
    auto o = make_raw({c.B * n, c.C}, false);
    std::vector<float> st((size_t)c.B * H * n * 2);
    flash_fwd(s, q->data.data(), c.k.data(), c.v.data(), (long)c.maxT * c.C, o->data.data(), st.data());
    return o;
}

}  // namespace mt
