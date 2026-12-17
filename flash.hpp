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
    int kC = 0;                  // width of one k/v row (grouped-query: fewer heads than q)
    int rep = 1;                 // query heads sharing one key/value head
    const int* starts = nullptr; // optional first valid key per batch row (left padding)
};
inline int attn_kstart(const AttnShape& s, int b) { return s.starts ? std::max(0, s.starts[b]) : 0; }
inline int attn_klen(const AttnShape& s, int b) { return s.lens ? std::min(s.Tk, std::max(0, s.lens[b])) : s.Tk; }
inline int attn_jmax(const AttnShape& s, int i, int kl) { return s.causal ? std::min(kl, i + (s.Tk - s.Tq) + 1) : kl; }

inline void flash_fwd(const AttnShape& s, const float* Q, const float* K, const float* V, long kbs, float* O, float* St) {
    long work = (long)s.B * s.H * s.Tq * s.Tk * (s.hd + EXP_COST) / (s.causal ? 2 : 1) * 4;  // x4: threads pay off earlier than the generic estimate
    parallel_for(s.B * s.H, work, [&](int b0, int b1) {
        constexpr int BC = 64;
        float sc[BC];
        for (int bh = b0; bh < b1; bh++) {
            int b = bh / s.H, h = bh % s.H;
            int kl = attn_klen(s, b);
            const float* Kb = K + (long)b * kbs + (long)(h / s.rep) * s.hd;
            const float* Vb = V + (long)b * kbs + (long)(h / s.rep) * s.hd;
            int j_first = attn_kstart(s, b);
            for (int i = 0; i < s.Tq; i++) {
                const float* qi = Q + ((long)b * s.Tq + i) * s.C + (long)h * s.hd;
                float* oi = O + ((long)b * s.Tq + i) * s.C + (long)h * s.hd;
                float* st = St + ((long)bh * s.Tq + i) * 2;
                std::memset(oi, 0, sizeof(float) * s.hd);
                int jm = attn_jmax(s, i, kl);
                if (jm <= j_first) { st[0] = 0.f; st[1] = 0.f; continue; }
                float m = -1e30f, l = 0.f;
                for (int j0 = j_first; j0 < jm; j0 += BC) {
                    int jn = std::min(BC, jm - j0);
                    float bm = -1e30f;
                    int t = 0;
                    for (; t + 4 <= jn; t += 4) {
                        dot4(qi, Kb + (long)(j0 + t) * s.kC, s.kC, s.hd, sc + t);
                        for (int u = 0; u < 4; u++) { sc[t + u] *= s.scale; bm = std::max(bm, sc[t + u]); }
                    }
                    for (; t < jn; t++) {
                        sc[t] = dot(qi, Kb + (long)(j0 + t) * s.kC, s.hd) * s.scale;
                        bm = std::max(bm, sc[t]);
                    }
                    if (bm > m) {
                        float corr = fast_exp(m - bm);
                        l *= corr;
                        for (int d = 0; d < s.hd; d++) oi[d] *= corr;
                        m = bm;
                    }
                    float lb = 0.f;  // separate loops: the exp loop vectorizes, the axpy loop streams V rows
                    for (int t = 0; t < jn; t++) sc[t] -= m;
                    vexp(sc, sc, jn);
                    for (int t = 0; t < jn; t++) lb += sc[t];
                    l += lb;
                    for (int t = 0; t < jn; t++) axpy1(oi, Vb + (long)(j0 + t) * s.kC, sc[t], s.hd);
                }
                float inv = 1.f / l;
                for (int d = 0; d < s.hd; d++) oi[d] *= inv;
                st[0] = m;
                st[1] = inv;
            }
        }
    });
}

// q: (B*Tq, H*hd); k, v: (B*Tk, G*hd) with H a multiple of G (G < H is grouped-query attention)
inline Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, int B, int H, int Tq, int Tk,
                              bool causal, const std::vector<int>& lens = {}) {
    int C = q->shape.back(), kC = k->shape.back();
    if (H < 1 || C % H != 0) throw std::runtime_error("flash_attention: bad head count");
    int hd = C / H;
    if (kC % hd != 0 || kC == 0 || H % (kC / hd) != 0 || q->numel() != (size_t)B * Tq * C ||
        k->numel() != (size_t)B * Tk * kC || v->numel() != k->numel() || v->shape.back() != kC)
        throw std::runtime_error("flash_attention: bad shapes");
    if (!lens.empty() && (int)lens.size() != B) throw std::runtime_error("flash_attention: lens size");
    int G = kC / hd;
    auto lp = std::make_shared<std::vector<int>>(lens);
    AttnShape s{B, H, Tq, Tk, C, hd, causal, 1.f / std::sqrt((float)hd), lp->empty() ? nullptr : lp->data()};
    s.kC = kC;
    s.rep = H / G;
    auto o = out_like_raw({B * Tq, C}, {q, k, v});
    auto stat = std::make_shared<std::vector<float>>((size_t)B * H * Tq * 2);
    flash_fwd(s, q->data.data(), k->data.data(), v->data.data(), (long)Tk * kC, o->data.data(), stat->data());
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [q, k, v, op, stat, lp, s, G]() mutable {
            s.lens = lp->empty() ? nullptr : lp->data();
            const float* St = stat->data();
            long work = (long)s.B * s.H * s.Tq * s.Tk * (s.hd + EXP_COST) / (s.causal ? 2 : 1) * 8;
            // one job per (batch, key head): heads that share keys run together, so no write races
            parallel_for(s.B * G, work, [&](int g0, int g1) {
                std::vector<float> pv, dp_;
                for (int bg = g0; bg < g1; bg++) {
                    int b = bg / G, grp = bg % G;
                    int kl = attn_klen(s, b);
                    for (int h = grp * s.rep; h < (grp + 1) * s.rep; h++) {
                        int bh = b * s.H + h;
                        for (int i = 0; i < s.Tq; i++) {
                            int jm = attn_jmax(s, i, kl);
                            if (jm <= 0) continue;
                            size_t ri = ((size_t)b * s.Tq + i) * s.C + (size_t)h * s.hd;
                            const float* qi = q->data.data() + ri;
                            const float* doi = op->grad.data() + ri;
                            float m = St[((size_t)bh * s.Tq + i) * 2], inv = St[((size_t)bh * s.Tq + i) * 2 + 1];
                            float Di = dot(doi, op->data.data() + ri, s.hd);
                            pv.resize(jm);
                            dp_.resize(jm);
                            const float* kb = k->data.data() + (size_t)b * s.Tk * s.kC + (size_t)grp * s.hd;
                            const float* vb = v->data.data() + (size_t)b * s.Tk * s.kC + (size_t)grp * s.hd;
                            int j4 = 0;
                            for (; j4 + 4 <= jm; j4 += 4) {
                                dot4(qi, kb + (size_t)j4 * s.kC, s.kC, s.hd, &pv[j4]);
                                dot4(doi, vb + (size_t)j4 * s.kC, s.kC, s.hd, &dp_[j4]);
                            }
                            for (int j = j4; j < jm; j++) {
                                pv[j] = dot(qi, kb + (size_t)j * s.kC, s.hd);
                                dp_[j] = dot(doi, vb + (size_t)j * s.kC, s.hd);
                            }
                            for (int j = 0; j < jm; j++) pv[j] = pv[j] * s.scale - m;
                            vexp(pv.data(), pv.data(), jm);
                            for (int j = 0; j < jm; j++) {
                                size_t rj = ((size_t)b * s.Tk + j) * s.kC + (size_t)grp * s.hd;
                                const float* kj = k->data.data() + rj;
                                float p = pv[j] * inv;
                                float dp = dp_[j];
                                float ds = p * (dp - Di) * s.scale;
                                if (v->requires_grad) axpy1(v->grad.data() + rj, doi, p, s.hd);
                                if (q->requires_grad) axpy1(q->grad.data() + ri, kj, ds, s.hd);
                                if (k->requires_grad) axpy1(k->grad.data() + rj, qi, ds, s.hd);
                            }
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
// Memory grows with the text actually generated (capacity doubles up to maxT), not with maxT up front.
struct KVCache {
    int B, maxT, C, len = 0, cap = 0;
    std::vector<float> k, v;
    KVCache(int B_, int maxT_, int C_) : B(B_), maxT(maxT_), C(C_) {}
    void reserve(int need) {
        if (need <= cap) return;
        int nc = std::max(cap ? cap * 2 : 64, need);
        nc = std::min(nc, maxT);
        std::vector<float> nk((size_t)B * nc * C), nv((size_t)B * nc * C);
        for (int b = 0; b < B && len > 0; b++) {
            std::memcpy(&nk[(size_t)b * nc * C], &k[(size_t)b * cap * C], sizeof(float) * len * C);
            std::memcpy(&nv[(size_t)b * nc * C], &v[(size_t)b * cap * C], sizeof(float) * len * C);
        }
        k.swap(nk); v.swap(nv); cap = nc;
    }
    size_t bytes() const { return (k.size() + v.size()) * sizeof(float); }
};
// append n new positions (k_new, v_new: (B*n, C))
inline void kv_append(KVCache& c, const Tensor& k, const Tensor& v, int n) {
    if (k->numel() != (size_t)c.B * n * c.C || v->numel() != k->numel()) throw std::runtime_error("kv_append: bad shapes");
    if (c.len + n > c.maxT) throw std::runtime_error("kv cache full");
    c.reserve(c.len + n);
    for (int b = 0; b < c.B; b++) {
        std::memcpy(&c.k[((size_t)b * c.cap + c.len) * c.C], &k->data[(size_t)b * n * c.C], sizeof(float) * n * c.C);
        std::memcpy(&c.v[((size_t)b * c.cap + c.len) * c.C], &v->data[(size_t)b * n * c.C], sizeof(float) * n * c.C);
    }
    c.len += n;
}
// causal attention of n new queries (B*n, H*hd) against everything in the cache (call after kv_append).
// The cache width c.C may be smaller than H*hd (grouped-query). starts: first real token per row.
inline Tensor attention_cached(const Tensor& q, KVCache& c, int H, int n, const std::vector<int>& starts = {}) {
    int C = q->shape.back();
    if (H < 1 || C % H != 0 || q->numel() != (size_t)c.B * n * C) throw std::runtime_error("attention_cached: bad shapes");
    int hd = C / H;
    if (c.C % hd != 0 || H % (c.C / hd) != 0) throw std::runtime_error("attention_cached: cache width mismatch");
    if (!starts.empty() && (int)starts.size() != c.B) throw std::runtime_error("attention_cached: starts size");
    AttnShape s{c.B, H, n, c.len, C, hd, true, 1.f / std::sqrt((float)hd), nullptr};
    s.kC = c.C;
    s.rep = H / (c.C / hd);
    s.starts = starts.empty() ? nullptr : starts.data();
    auto o = make_raw({c.B * n, C}, false);
    std::vector<float> st((size_t)c.B * H * n * 2);
    flash_fwd(s, q->data.data(), c.k.data(), c.v.data(), (long)c.cap * c.C, o->data.data(), st.data());
    return o;
}

}  // namespace mt
