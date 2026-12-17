#pragma once
// v0.7 ops: cat, slicing, index_select, topk, argmax, Conv2d, pooling, BatchNorm.
#include <numeric>
#include <cstdint>
#include "tensor.hpp"

namespace mt {

inline int norm_dim(int d, int nd) {
    if (d < 0) d += nd;
    if (d < 0 || d >= nd) throw std::runtime_error("dimension out of range");
    return d;
}
// view a shape as (outer, n, inner) around dim d
inline void split_dims(const std::vector<int>& s, int d, size_t& outer, size_t& n, size_t& inner) {
    outer = inner = 1;
    n = (size_t)s[d];
    for (int i = 0; i < d; i++) outer *= (size_t)s[i];
    for (int i = d + 1; i < (int)s.size(); i++) inner *= (size_t)s[i];
}

inline Tensor cat(const std::vector<Tensor>& xs, int dim) {
    if (xs.empty()) throw std::runtime_error("cat: empty list");
    int nd = (int)xs[0]->shape.size();
    dim = norm_dim(dim, nd);
    auto shp = xs[0]->shape;
    shp[dim] = 0;
    bool rg = false;
    for (auto& x : xs) {
        if ((int)x->shape.size() != nd) throw std::runtime_error("cat: rank mismatch");
        for (int i = 0; i < nd; i++)
            if (i != dim && x->shape[i] != shp[i]) throw std::runtime_error("cat: shape mismatch");
        shp[dim] += x->shape[dim];
        rg = rg || x->requires_grad;
    }
    auto o = make_raw(shp, false);
    if (rg && grad_enabled()) { o->requires_grad = true; o->parents = xs; }
    size_t outer, n, inner;
    split_dims(shp, dim, outer, n, inner);
    size_t off = 0;
    for (auto& x : xs) {
        size_t len = (size_t)x->shape[dim] * inner;
        if (len)
            for (size_t r = 0; r < outer; r++)
                std::memcpy(o->data.data() + r * n * inner + off, x->data.data() + r * len, len * sizeof(float));
        off += len;
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [xs, op, outer, n, inner, dim]() {
            size_t off = 0;
            for (auto& x : xs) {
                size_t len = (size_t)x->shape[dim] * inner;
                if (x->requires_grad)
                    for (size_t r = 0; r < outer; r++)
                        for (size_t i = 0; i < len; i++) x->grad[r * len + i] += op->grad[r * n * inner + off + i];
                off += len;
            }
        };
    }
    return o;
}

// picks entries `ids` along dim (ids may repeat). Used for slicing and index_select.
inline Tensor index_select(const Tensor& a, int dim, const std::vector<int>& ids) {
    dim = norm_dim(dim, (int)a->shape.size());
    size_t outer, n, inner;
    split_dims(a->shape, dim, outer, n, inner);
    for (int i : ids)
        if (i < 0 || (size_t)i >= n) throw std::runtime_error("index out of range");
    auto shp = a->shape;
    shp[dim] = (int)ids.size();
    auto o = out_like_raw(shp, {a});
    size_t m = ids.size();
    for (size_t r = 0; r < outer; r++)
        for (size_t k = 0; k < m; k++)
            std::memcpy(o->data.data() + (r * m + k) * inner, a->data.data() + (r * n + ids[k]) * inner, inner * sizeof(float));
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, ids, outer, n, inner, m]() {
            for (size_t r = 0; r < outer; r++)
                for (size_t k = 0; k < m; k++) {
                    float* g = a->grad.data() + (r * n + ids[k]) * inner;
                    const float* og = op->grad.data() + (r * m + k) * inner;
                    for (size_t i = 0; i < inner; i++) g[i] += og[i];
                }
        };
    }
    return o;
}

// top k along dim, sorted. indices (same shape as the result) are written to idx.
inline Tensor topk(const Tensor& a, int k, int dim, bool largest, std::vector<int>& idx) {
    dim = norm_dim(dim, (int)a->shape.size());
    size_t outer, n, inner;
    split_dims(a->shape, dim, outer, n, inner);
    if (k < 0 || (size_t)k > n) throw std::runtime_error("topk: k out of range");
    auto shp = a->shape;
    shp[dim] = k;
    auto o = out_like_raw(shp, {a});
    idx.assign(o->numel(), 0);
    auto src = std::make_shared<std::vector<size_t>>(o->numel());
    std::vector<int> ord(n);
    for (size_t r = 0; r < outer; r++)
        for (size_t c = 0; c < inner; c++) {
            const float* x = a->data.data() + r * n * inner + c;
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int i, int j) {
                float u = x[(size_t)i * inner], v = x[(size_t)j * inner];
                if (u != v) return largest ? u > v : u < v;
                return i < j;  // ties: lowest index first
            });
            for (int t = 0; t < k; t++) {
                size_t oi = (r * k + t) * inner + c, ai = (r * n + ord[t]) * inner + c;
                o->data[oi] = a->data[ai];
                idx[oi] = ord[t];
                (*src)[oi] = ai;
            }
        }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, src]() { for (size_t i = 0; i < src->size(); i++) a->grad[(*src)[i]] += op->grad[i]; };
    }
    return o;
}

// index of the maximum along dim (first one on ties); result has outer*inner entries
inline void argmax(const Tensor& a, int dim, std::vector<int>& out) {
    dim = norm_dim(dim, (int)a->shape.size());
    size_t outer, n, inner;
    split_dims(a->shape, dim, outer, n, inner);
    if (!n) throw std::runtime_error("argmax: empty dimension");
    out.assign(outer * inner, 0);
    for (size_t r = 0; r < outer; r++)
        for (size_t c = 0; c < inner; c++) {
            const float* x = a->data.data() + r * n * inner + c;
            size_t best = 0;
            for (size_t i = 1; i < n; i++)
                if (x[i * inner] > x[best * inner]) best = i;
            out[r * inner + c] = (int)best;
        }
}

// x (B,Cin,H,W), w (Cout,Cin,KH,KW), bias (Cout) -> (B,Cout,Ho,Wo). im2col + gemm.
inline Tensor conv2d(const Tensor& x, const Tensor& w, const Tensor& bias, int stride = 1, int pad = 0) {
    if (x->shape.size() != 4 || w->shape.size() != 4 || bias->shape.size() != 1)
        throw std::runtime_error("conv2d: need x(B,Cin,H,W), w(Cout,Cin,KH,KW), bias(Cout)");
    int B = x->shape[0], Cin = x->shape[1], Hi = x->shape[2], Wi = x->shape[3];
    int Cout = w->shape[0], KH = w->shape[2], KW = w->shape[3];
    if (w->shape[1] != Cin || bias->shape[0] != Cout) throw std::runtime_error("conv2d: channel mismatch");
    if (stride < 1 || pad < 0) throw std::runtime_error("conv2d: bad stride/pad");
    if (Hi + 2 * pad < KH || Wi + 2 * pad < KW) throw std::runtime_error("conv2d: kernel larger than input");
    int Ho = (Hi + 2 * pad - KH) / stride + 1, Wo = (Wi + 2 * pad - KW) / stride + 1;
    int L = Ho * Wo, CK = Cin * KH * KW;
    auto o = out_like({B, Cout, Ho, Wo}, {x, w, bias});

    // visit(row in cols, position in cols row, offset inside one input image)
    auto visit = [=](auto&& f) {
        for (int c = 0; c < Cin; c++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    int row = (c * KH + kh) * KW + kw;
                    for (int i = 0; i < Ho; i++) {
                        int y = i * stride - pad + kh;
                        if (y < 0 || y >= Hi) continue;
                        for (int j = 0; j < Wo; j++) {
                            int z = j * stride - pad + kw;
                            if (z >= 0 && z < Wi) f((size_t)row * L + (size_t)i * Wo + j, ((size_t)c * Hi + y) * Wi + z);
                        }
                    }
                }
    };

    size_t img = (size_t)Cin * Hi * Wi, oimg = (size_t)Cout * L;
    std::vector<float> cols((size_t)CK * L);
    for (int b = 0; b < B; b++) {
        std::fill(cols.begin(), cols.end(), 0.f);
        const float* xb = x->data.data() + (size_t)b * img;
        visit([&](size_t c, size_t s) { cols[c] = xb[s]; });
        float* ob = o->data.data() + (size_t)b * oimg;
        gemm_nn(w->data.data(), cols.data(), ob, Cout, CK, L);
        for (int co = 0; co < Cout; co++) {
            float bv = bias->data[co];
            for (int t = 0; t < L; t++) ob[(size_t)co * L + t] += bv;
        }
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [=]() {
            std::vector<float> cols((size_t)CK * L), dcols;
            if (x->requires_grad) dcols.resize((size_t)CK * L);
            for (int b = 0; b < B; b++) {
                const float* G = op->grad.data() + (size_t)b * oimg;
                if (bias->requires_grad)
                    for (int co = 0; co < Cout; co++) {
                        float s = 0.f;
                        for (int t = 0; t < L; t++) s += G[(size_t)co * L + t];
                        bias->grad[co] += s;
                    }
                if (w->requires_grad) {
                    std::fill(cols.begin(), cols.end(), 0.f);
                    const float* xb = x->data.data() + (size_t)b * img;
                    visit([&](size_t c, size_t s) { cols[c] = xb[s]; });
                    gemm_nt(G, cols.data(), w->grad.data(), Cout, CK, L);
                }
                if (x->requires_grad) {
                    std::fill(dcols.begin(), dcols.end(), 0.f);
                    gemm_tn(w->data.data(), G, dcols.data(), Cout, CK, L);
                    float* dx = x->grad.data() + (size_t)b * img;
                    visit([&](size_t c, size_t s) { dx[s] += dcols[c]; });
                }
            }
        };
    }
    return o;
}

// max or average pooling on (B,C,H,W). Padding counts as -inf (max) or as zeros (average), like PyTorch.
inline Tensor pool2d(const Tensor& x, int k, int stride, int pad, bool is_max) {
    if (x->shape.size() != 4) throw std::runtime_error("pool2d: need (B,C,H,W)");
    if (k < 1 || stride < 1 || pad < 0 || pad > k / 2) throw std::runtime_error("pool2d: bad kernel/stride/pad");
    int B = x->shape[0], C = x->shape[1], Hi = x->shape[2], Wi = x->shape[3];
    if (Hi + 2 * pad < k || Wi + 2 * pad < k) throw std::runtime_error("pool2d: kernel larger than input");
    int Ho = (Hi + 2 * pad - k) / stride + 1, Wo = (Wi + 2 * pad - k) / stride + 1;
    auto o = out_like_raw({B, C, Ho, Wo}, {x});
    auto best = std::make_shared<std::vector<size_t>>(is_max ? o->numel() : 0);
    float inv = 1.f / (float)(k * k);
    size_t oi = 0;
    for (size_t p = 0; p < (size_t)B * C; p++)
        for (int i = 0; i < Ho; i++)
            for (int j = 0; j < Wo; j++, oi++) {
                int y0 = i * stride - pad, z0 = j * stride - pad;
                float acc = is_max ? -3.4e38f : 0.f;
                size_t at = 0;
                for (int y = std::max(0, y0); y < std::min(Hi, y0 + k); y++)
                    for (int z = std::max(0, z0); z < std::min(Wi, z0 + k); z++) {
                        size_t s = (p * Hi + y) * Wi + z;
                        float v = x->data[s];
                        if (!is_max) acc += v;
                        else if (v >= acc) { acc = v; at = s; }
                    }
                o->data[oi] = is_max ? acc : acc * inv;
                if (is_max) (*best)[oi] = at;
            }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [=]() {
            size_t oi = 0;
            for (size_t p = 0; p < (size_t)B * C; p++)
                for (int i = 0; i < Ho; i++)
                    for (int j = 0; j < Wo; j++, oi++) {
                        if (is_max) { x->grad[(*best)[oi]] += op->grad[oi]; continue; }
                        int y0 = i * stride - pad, z0 = j * stride - pad;
                        for (int y = std::max(0, y0); y < std::min(Hi, y0 + k); y++)
                            for (int z = std::max(0, z0); z < std::min(Wi, z0 + k); z++)
                                x->grad[(p * Hi + y) * Wi + z] += op->grad[oi] * inv;
                    }
        };
    }
    return o;
}

// BatchNorm over every dim except 1: x (N,C) or (N,C,...). rm / rv are the running statistics.
inline Tensor batchnorm(const Tensor& x, const Tensor& g, const Tensor& b, const Tensor& rm, const Tensor& rv,
                        bool training, float momentum, float eps) {
    if (x->shape.size() < 2) throw std::runtime_error("batchnorm: need (N,C,...)");
    int C = x->shape[1];
    if ((int)g->numel() != C || (int)b->numel() != C || (int)rm->numel() != C || (int)rv->numel() != C)
        throw std::runtime_error("batchnorm: channel mismatch");
    size_t N = (size_t)x->shape[0], S = x->numel() / (N * C), cnt = N * S;
    if (training && cnt < 2) throw std::runtime_error("batchnorm: needs more than 1 value per channel in training");
    auto o = out_like_raw(x->shape, {x, g, b});
    auto mean = std::make_shared<std::vector<float>>(C);
    auto rstd = std::make_shared<std::vector<float>>(C);
    for (int c = 0; c < C; c++) {
        double m = rm->data[c], v = rv->data[c];
        if (training) {
            double s = 0, q = 0;
            for (size_t n = 0; n < N; n++)
                for (size_t i = 0; i < S; i++) s += x->data[(n * C + c) * S + i];
            m = s / (double)cnt;
            for (size_t n = 0; n < N; n++)
                for (size_t i = 0; i < S; i++) { double d = x->data[(n * C + c) * S + i] - m; q += d * d; }
            v = q / (double)cnt;
            rm->data[c] = (float)((1 - momentum) * rm->data[c] + momentum * m);
            rv->data[c] = (float)((1 - momentum) * rv->data[c] + momentum * q / (double)(cnt - 1));
        }
        (*mean)[c] = (float)m;
        (*rstd)[c] = 1.f / std::sqrt((float)v + eps);
        float mu = (*mean)[c], rs = (*rstd)[c];
        for (size_t n = 0; n < N; n++)
            for (size_t i = 0; i < S; i++) {
                size_t at = (n * C + c) * S + i;
                o->data[at] = (x->data[at] - mu) * rs * g->data[c] + b->data[c];
            }
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, g, b, op, mean, rstd, training, N, S, C, cnt]() {
            for (int c = 0; c < C; c++) {
                float mu = (*mean)[c], rs = (*rstd)[c], gm = g->data[c];
                double s1 = 0, s2 = 0;
                for (size_t n = 0; n < N; n++)
                    for (size_t i = 0; i < S; i++) {
                        size_t at = (n * C + c) * S + i;
                        float go = op->grad[at], xh = (x->data[at] - mu) * rs;
                        s1 += go;
                        s2 += (double)go * xh;
                    }
                if (g->requires_grad) g->grad[c] += (float)s2;
                if (b->requires_grad) b->grad[c] += (float)s1;
                if (!x->requires_grad) continue;
                float m1 = (float)(s1 / (double)cnt), m2 = (float)(s2 / (double)cnt);
                for (size_t n = 0; n < N; n++)
                    for (size_t i = 0; i < S; i++) {
                        size_t at = (n * C + c) * S + i;
                        float go = op->grad[at];
                        if (training) go -= m1 + (x->data[at] - mu) * rs * m2;
                        x->grad[at] += go * gm * rs;
                    }
            }
        };
    }
    return o;
}

}  // namespace mt
