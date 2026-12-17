#pragma once
// LLM building blocks: RMSNorm, SiLU / SwiGLU, matmul with transposed weight (tied embeddings),
// rotary embeddings (RoPE), cross entropy with ignore_index.
#include <mutex>
#include "attention.hpp"

namespace mt {

// ---------- x (..., K) times W (N, K)^T -> (..., N). Backward is fused, no transposed copy ----------
inline Tensor matmul_nt(const Tensor& x, const Tensor& W) {
    if (W->shape.size() != 2 || x->shape.empty() || x->shape.back() != W->shape[1])
        throw std::runtime_error("matmul_nt: bad shapes");
    int Kin = W->shape[1], Nout = W->shape[0];
    int M = (int)(x->numel() / Kin);
    auto shp = x->shape;
    shp.back() = Nout;
    auto o = out_like(shp, {x, W});  // gemm accumulates, so this one is zeroed
    gemm_nt(x->data.data(), W->data.data(), o->data.data(), M, Nout, Kin);
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, W, op, M, Kin, Nout]() {
            if (x->requires_grad) gemm_nn(op->grad.data(), W->data.data(), x->grad.data(), M, Nout, Kin);
            if (W->requires_grad) gemm_tn(op->grad.data(), x->data.data(), W->grad.data(), M, Nout, Kin);
        };
    }
    return o;
}

// ---------- RMSNorm: y = x / sqrt(mean(x^2) + eps) * g,  g shape (1,D) or (D) ----------
inline Tensor rmsnorm(const Tensor& x, const Tensor& g, float eps = 1e-6f) {
    int D = x->shape.back();
    if ((int)g->numel() != D) throw std::runtime_error("rmsnorm: gain size");
    int R = (int)(x->numel() / D);
    auto o = out_like_raw(x->shape, {x, g});
    auto rs = std::make_shared<std::vector<float>>(R);
    {
        const float* X = x->data.data();
        const float* G = g->data.data();
        float* Y = o->data.data();
        float* RS = rs->data();
        parallel_for(R, (long)R * D * 4, [&](int r0, int r1) {
            for (int r = r0; r < r1; r++) {
                const float* xr = X + (size_t)r * D;
                float inv = 1.f / std::sqrt(dot(xr, xr, D) / (float)D + eps);
                RS[r] = inv;
                float* yr = Y + (size_t)r * D;
                for (int i = 0; i < D; i++) yr[i] = xr[i] * inv * G[i];
            }
        }, 8);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, g, op, rs, D, R]() {
            const float* G = g->data.data();
            for (int r = 0; r < R; r++) {
                const float* go = op->grad.data() + (size_t)r * D;
                const float* xr = x->data.data() + (size_t)r * D;
                float inv = (*rs)[r], s = 0.f;
                for (int i = 0; i < D; i++) s += go[i] * G[i] * xr[i];
                float k = inv * inv * inv * s / (float)D;
                if (x->requires_grad) {
                    float* gx = x->grad.data() + (size_t)r * D;
                    for (int i = 0; i < D; i++) gx[i] += inv * G[i] * go[i] - xr[i] * k;
                }
                if (g->requires_grad) {
                    float* gg = g->grad.data();
                    for (int i = 0; i < D; i++) gg[i] += go[i] * xr[i] * inv;
                }
            }
        };
    }
    return o;
}

// ---------- SiLU and SwiGLU:  swiglu(gate, up) = silu(gate) * up ----------
inline Tensor silu(const Tensor& a) {
    return exp_unary(a,
        [](const float* x, float* y, int n) {
            float s[256];
            vsigmoid(s, x, n);
            for (int i = 0; i < n; i++) y[i] = x[i] * s[i];
        },
        [](const float* x, const float* g, float* d, int n) {
            float s[256];
            vsigmoid(s, x, n);
            for (int i = 0; i < n; i++) d[i] += g[i] * s[i] * (1.f + x[i] * (1.f - s[i]));
        });
}
inline Tensor swiglu(const Tensor& gate, const Tensor& up) {
    if (gate->shape != up->shape) {  // rare broadcasting case
        return binary(gate, up,
            [](float x, float y) { return x / (1.f + fast_exp(-x)) * y; },
            [](float x, float y, float g) { float s = 1.f / (1.f + fast_exp(-x)); return g * y * s * (1.f + x * (1.f - s)); },
            [](float x, float, float g) { return g * x / (1.f + fast_exp(-x)); });
    }
    auto o = out_like_raw(gate->shape, {gate, up});
    int n = (int)o->numel();
    {
        const float* X = gate->data.data();
        const float* U = up->data.data();
        float* Y = o->data.data();
        parallel_for(n, (long)n * EXP_COST, [&](int b, int e) {
            float sg[256];
            for (int i0 = b; i0 < e; i0 += 256) {
                int m = std::min(256, e - i0);
                vsigmoid(sg, X + i0, m);
                for (int i = 0; i < m; i++) Y[i0 + i] = X[i0 + i] * sg[i] * U[i0 + i];
            }
        }, 256);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [gate, up, op, n]() {
            const float* X = gate->data.data();
            const float* U = up->data.data();
            const float* G = op->grad.data();
            float* dX = gate->requires_grad ? gate->grad.data() : nullptr;
            float* dU = up->requires_grad ? up->grad.data() : nullptr;
            parallel_for(n, (long)n * EXP_COST, [&](int b, int e) {
                float sg[256];
                for (int i0 = b; i0 < e; i0 += 256) {
                    int m = std::min(256, e - i0);
                    const float *x = X + i0, *u = U + i0, *g = G + i0;
                    vsigmoid(sg, x, m);
                    if (dX) { float* d = dX + i0; for (int i = 0; i < m; i++) d[i] += g[i] * u[i] * sg[i] * (1.f + x[i] * (1.f - sg[i])); }
                    if (dU) { float* d = dU + i0; for (int i = 0; i < m; i++) d[i] += g[i] * x[i] * sg[i]; }
                }
            }, 256);
        };
    }
    return o;
}

// ---------- rotary position embedding on (B*T, C) viewed as H heads, pairs (2i, 2i+1) ----------
struct RopeTab {
    int hd = 0, n = 0;
    float base = 0.f;
    std::vector<float> c, s;
};
inline const RopeTab& rope_tab(int hd, float base, int upto) {
    static thread_local RopeTab t;
    if (t.hd != hd || t.base != base) { t = RopeTab(); t.hd = hd; t.base = base; }
    if (upto > t.n) {
        int nn = std::max(upto, t.n * 2), half = hd / 2;
        t.c.resize((size_t)nn * half);
        t.s.resize((size_t)nn * half);
        for (int p = t.n; p < nn; p++)
            for (int i = 0; i < half; i++) {
                double ang = (double)p * std::pow((double)base, -2.0 * i / hd);
                t.c[(size_t)p * half + i] = (float)std::cos(ang);
                t.s[(size_t)p * half + i] = (float)std::sin(ang);
            }
        t.n = nn;
    }
    return t;
}
inline Tensor rope(const Tensor& x, int B, int T, int H, int pos0 = 0, float base = 10000.f) {
    int C = x->shape.back();
    if (x->numel() != (size_t)B * T * C || C % H != 0 || (C / H) % 2 != 0) throw std::runtime_error("rope: bad shapes");
    int hd = C / H, half = hd / 2;
    auto o = out_like_raw(x->shape, {x});
    auto run = [=](const float* X, float* Y, bool inverse) {
        const RopeTab& tb = rope_tab(hd, base, pos0 + T);
        const float* TC = tb.c.data();
        const float* TS = tb.s.data();
        parallel_for(B * T, (long)B * T * C * 2, [&](int r0, int r1) {
            for (int r = r0; r < r1; r++) {
                int t = r % T;
                const float* cs = TC + (size_t)(pos0 + t) * half;
                const float* sn = TS + (size_t)(pos0 + t) * half;
                const float* xr = X + (size_t)r * C;
                float* yr = Y + (size_t)r * C;
                for (int h = 0; h < H; h++)
                    for (int i = 0; i < half; i++) {
                        float a = xr[h * hd + 2 * i], b = xr[h * hd + 2 * i + 1];
                        float cc = cs[i], ss = inverse ? -sn[i] : sn[i];
                        yr[h * hd + 2 * i] = a * cc - b * ss;
                        yr[h * hd + 2 * i + 1] = a * ss + b * cc;
                    }
            }
        }, 8);
    };
    run(x->data.data(), o->data.data(), false);
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, run]() {
            // gradient of a rotation is the inverse rotation; accumulate into x->grad
            FVec tmp(op->grad.size());
            run(op->grad.data(), tmp.data(), true);
            for (size_t i = 0; i < tmp.size(); i++) x->grad[i] += tmp[i];
        };
    }
    return o;
}

// ---------- cross entropy, mean over targets != ignore_index (padding), logits (N, C) ----------
// Backward recomputes the softmax from two floats per row instead of storing N x C probabilities.
inline Tensor cross_entropy_ignore(const Tensor& logits, const std::vector<int>& tgt, int ignore = -100) {
    int N = logits->shape[0], C = logits->shape[1];
    if ((int)tgt.size() != N) throw std::runtime_error("cross_entropy: target size");
    int cnt = 0;
    for (int t : tgt) {
        if (t == ignore) continue;
        if (t < 0 || t >= C) throw std::runtime_error("cross_entropy: target out of range");
        cnt++;
    }
    auto o = out_like({1}, {logits});
    auto rowst = std::make_shared<std::vector<float>>((size_t)N * 2);  // max, 1/sum
    std::vector<double> rl(N, 0.0);
    {
        const float* X = logits->data.data();
        float* RS = rowst->data();
        parallel_for(N, (long)N * C * EXP_COST, [&](int r0, int r1) {
            std::vector<float> tmp(C);
            for (int r = r0; r < r1; r++) {
                if (tgt[r] == ignore) { RS[2 * r] = 0.f; RS[2 * r + 1] = 0.f; continue; }
                const float* x = X + (size_t)r * C;
                float mx = *std::max_element(x, x + C), s = 0.f;
                for (int i = 0; i < C; i++) tmp[i] = x[i] - mx;
                vexp(tmp.data(), tmp.data(), C);
                for (int i = 0; i < C; i++) s += tmp[i];
                RS[2 * r] = mx;
                RS[2 * r + 1] = 1.f / s;
                rl[r] = (double)std::log(s) - (double)(x[tgt[r]] - mx);
            }
        }, 4);
    }
    double tot = 0;
    for (double v : rl) tot += v;
    o->data[0] = cnt ? (float)(tot / cnt) : 0.f;
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [logits, op, rowst, tgt, N, C, cnt, ignore]() {
            if (!cnt) return;
            float g = op->grad[0] / (float)cnt;
            const float* RS = rowst->data();
            parallel_for(N, (long)N * C * EXP_COST, [&](int r0, int r1) {
                std::vector<float> tmp(C);
                for (int r = r0; r < r1; r++) {
                    if (tgt[r] == ignore) continue;
                    const float* x = logits->data.data() + (size_t)r * C;
                    float* gx = logits->grad.data() + (size_t)r * C;
                    float mx = RS[2 * r], inv = RS[2 * r + 1];
                    for (int i = 0; i < C; i++) tmp[i] = x[i] - mx;
                    vexp(tmp.data(), tmp.data(), C);
                    for (int i = 0; i < C; i++) gx[i] += g * tmp[i] * inv;
                    gx[tgt[r]] -= g;
                }
            }, 4);
        };
    }
    return o;
}

}  // namespace mt
