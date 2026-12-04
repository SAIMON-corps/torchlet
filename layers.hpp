#pragma once
#include "batched.hpp"
#include <cstdint>

namespace mt {

inline std::mt19937& global_rng() { static std::mt19937 r(0); return r; }

// inverted dropout; 1 byte per element mask, identity when not training
inline Tensor dropout(const Tensor& x, float p, bool training) {
    if (!training || p <= 0.f) return x;
    if (p >= 1.f) throw std::runtime_error("dropout: p must be < 1");
    auto o = out_like(x->shape, {x});
    size_t n = o->numel();
    auto mask = std::make_shared<std::vector<uint8_t>>(n);
    float scale = 1.f / (1.f - p);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    auto& r = global_rng();
    for (size_t i = 0; i < n; i++) {
        bool keep = u(r) >= p;
        (*mask)[i] = keep;
        o->data[i] = keep ? x->data[i] * scale : 0.f;
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, mask, n, scale]() {
            for (size_t i = 0; i < n; i++) if ((*mask)[i]) x->grad[i] += op->grad[i] * scale;
        };
    }
    return o;
}

// x (B,Cin,L), w (Cout,Cin,K), bias (Cout) -> (B,Cout,Lout). im2col + gemm; columns are
// recomputed in backward (one small scratch buffer instead of storing them for the whole batch).
inline Tensor conv1d(const Tensor& x, const Tensor& w, const Tensor& bias, int stride = 1, int pad = 0) {
    if (x->shape.size() != 3 || w->shape.size() != 3 || bias->shape.size() != 1)
        throw std::runtime_error("conv1d: need x(B,Cin,L), w(Cout,Cin,K), bias(Cout)");
    int B = x->shape[0], Cin = x->shape[1], L = x->shape[2];
    int Cout = w->shape[0], K = w->shape[2];
    if (w->shape[1] != Cin || bias->shape[0] != Cout) throw std::runtime_error("conv1d: channel mismatch");
    if (stride < 1 || pad < 0) throw std::runtime_error("conv1d: bad stride/pad");
    int Lout = (L + 2 * pad - K) / stride + 1;
    if (Lout <= 0) throw std::runtime_error("conv1d: kernel larger than input");
    int CK = Cin * K;
    auto o = out_like({B, Cout, Lout}, {x, w, bias});

    auto im2col = [=](const float* xb, float* cols) {
        for (int c = 0; c < Cin; c++)
            for (int k = 0; k < K; k++) {
                float* row = cols + (size_t)(c * K + k) * Lout;
                const float* xc = xb + (size_t)c * L;
                for (int t = 0; t < Lout; t++) {
                    int pos = t * stride - pad + k;
                    row[t] = (pos >= 0 && pos < L) ? xc[pos] : 0.f;
                }
            }
    };

    std::vector<float> cols((size_t)CK * Lout);
    for (int b = 0; b < B; b++) {
        im2col(x->data.data() + (size_t)b * Cin * L, cols.data());
        float* ob = o->data.data() + (size_t)b * Cout * Lout;
        gemm_nn(w->data.data(), cols.data(), ob, Cout, CK, Lout);
        for (int co = 0; co < Cout; co++) {
            float bv = bias->data[co];
            for (int t = 0; t < Lout; t++) ob[(size_t)co * Lout + t] += bv;
        }
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [=]() {
            std::vector<float> cols((size_t)CK * Lout), dcols;
            if (x->requires_grad) dcols.resize((size_t)CK * Lout);
            for (int b = 0; b < B; b++) {
                const float* G = op->grad.data() + (size_t)b * Cout * Lout;
                if (bias->requires_grad)
                    for (int co = 0; co < Cout; co++) {
                        float s = 0.f;
                        for (int t = 0; t < Lout; t++) s += G[(size_t)co * Lout + t];
                        bias->grad[co] += s;
                    }
                if (w->requires_grad) {
                    im2col(x->data.data() + (size_t)b * Cin * L, cols.data());
                    gemm_nt(G, cols.data(), w->grad.data(), Cout, CK, Lout);
                }
                if (x->requires_grad) {
                    std::fill(dcols.begin(), dcols.end(), 0.f);
                    gemm_tn(w->data.data(), G, dcols.data(), Cout, CK, Lout);
                    float* dx = x->grad.data() + (size_t)b * Cin * L;
                    for (int c = 0; c < Cin; c++)
                        for (int k = 0; k < K; k++) {
                            const float* row = dcols.data() + (size_t)(c * K + k) * Lout;
                            for (int t = 0; t < Lout; t++) {
                                int pos = t * stride - pad + k;
                                if (pos >= 0 && pos < L) dx[(size_t)c * L + pos] += row[t];
                            }
                        }
                }
            }
        };
    }
    return o;
}

}  // namespace mt
