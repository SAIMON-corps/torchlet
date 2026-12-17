#pragma once
// Weight quantization for inference: fp16, fp8, fp6, int8, int4. Activations stay fp32, so the only
// loss comes from the weights. A matrix is stored as (N outputs, K inputs); rows are decoded to fp32
// in small panels while multiplying, so the full fp32 copy never exists.
#include <cstdint>
#include "tensor.hpp"

namespace mt {

enum QKind { Q_FP16 = 0, Q_FP8 = 1, Q_FP6 = 2, Q_INT8 = 3, Q_INT4 = 4 };

inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
    int exp = (int)((x >> 23) & 0xff) - 127 + 15;
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);  // clamp to the largest finite half
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int sh = 14 - exp;
        uint32_t half = mant >> sh, rem = mant & ((1u << sh) - 1), mid = 1u << (sh - 1);
        if (rem > mid || (rem == mid && (half & 1))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)exp << 10) | (mant >> 13), rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1))) half++;
    return (uint16_t)(sign | std::min(half, 0x7bffu));
}
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 31, mant = h & 0x3ffu, x;
    if (exp == 0) {
        float v = (float)mant * (1.f / 16777216.f);
        return sign ? -v : v;
    }
    x = sign | ((exp + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// magnitude of code c in a small float format with ebits exponent and mbits mantissa bits
inline float minifloat(int c, int ebits, int mbits) {
    int e = c >> mbits, m = c & ((1 << mbits) - 1), bias = (1 << (ebits - 1)) - 1;
    if (e == 0) return std::ldexp((float)m / (float)(1 << mbits), 1 - bias);
    return std::ldexp(1.f + (float)m / (float)(1 << mbits), e - bias);
}

struct QMat {
    int N = 0, K = 0, kind = 0, bits = 8, group = 0;
    size_t stride = 0;                // bytes per row
    std::vector<uint8_t> codes;
    std::vector<float> scale, off;    // one per (row, group)
    float table[256];                 // decode table (all formats except fp16)

    int groups() const { return group ? (K + group - 1) / group : 0; }

    void setup(int n, int k, int kd, int grp) {
        if (n < 1 || k < 1 || kd < Q_FP16 || kd > Q_INT4) throw std::runtime_error("quantize: bad arguments");
        N = n; K = k; kind = kd;
        bits = kd == Q_FP16 ? 16 : kd == Q_FP6 ? 6 : kd == Q_INT4 ? 4 : 8;
        group = kd == Q_FP16 ? 0 : (grp > 0 ? std::min(grp, k) : (kd == Q_INT4 ? std::min(64, k) : k));
        stride = ((size_t)K * bits + 7) / 8;
        codes.assign((size_t)N * stride, 0);
        scale.assign((size_t)N * groups(), 0.f);
        off.assign(kd == Q_INT4 ? (size_t)N * groups() : 0, 0.f);
        std::fill(table, table + 256, 0.f);
        if (kd == Q_INT8) for (int c = 0; c < 256; c++) table[c] = (float)(c - 128);
        if (kd == Q_INT4) for (int c = 0; c < 16; c++) table[c] = (float)c;
        if (kd == Q_FP8) for (int c = 0; c < 128; c++) { table[c] = minifloat(c, 4, 3); table[c + 128] = -table[c]; }
        if (kd == Q_FP6) for (int c = 0; c < 32; c++) { table[c] = minifloat(c, 3, 2); table[c + 32] = -table[c]; }
    }

    void put(uint8_t* row, int j, unsigned c) const {
        if (bits == 8) row[j] = (uint8_t)c;
        else if (bits == 4) row[j >> 1] |= (uint8_t)(c << ((j & 1) * 4));
        else if (bits == 16) { row[2 * j] = (uint8_t)c; row[2 * j + 1] = (uint8_t)(c >> 8); }
        else {
            size_t bit = (size_t)j * 6;
            row[bit >> 3] |= (uint8_t)(c << (bit & 7));
            if ((bit & 7) > 2) row[(bit >> 3) + 1] |= (uint8_t)(c >> (8 - (bit & 7)));
        }
    }

    // decode row n into K floats
    void decode_row(int n, float* out) const {
        const uint8_t* row = codes.data() + (size_t)n * stride;
        if (kind == Q_FP16) {
            // written without branches so the compiler can vectorize it
            for (int j = 0; j < K; j++) {
                uint32_t h = (uint32_t)row[2 * j] | ((uint32_t)row[2 * j + 1] << 8);
                uint32_t mag = (h & 0x7fffu) << 13, sign = (h & 0x8000u) << 16, x;
                // normal numbers: add the exponent bias (127 - 15); zero and subnormals: exact integer value
                uint32_t normal = mag + (112u << 23);
                float sub = (float)(h & 0x3ffu) * (1.f / 16777216.f);
                std::memcpy(&x, &sub, 4);
                x = (h & 0x7c00u) ? normal : x;
                x |= sign;
                std::memcpy(out + j, &x, 4);
            }
            return;
        }
        int G = groups();
        for (int g = 0; g < G; g++) {
            int j0 = g * group, j1 = std::min(K, j0 + group);
            float sc = scale[(size_t)n * G + g], of = off.empty() ? 0.f : off[(size_t)n * G + g];
            if (kind == Q_INT8) for (int j = j0; j < j1; j++) out[j] = sc * (float)((int)row[j] - 128);
            else if (kind == Q_INT4) {
                int j = j0;
                if (j & 1) { out[j] = sc * (float)(row[j >> 1] >> 4) + of; j++; }
                for (; j + 2 <= j1; j += 2) {
                    unsigned byte = row[j >> 1];
                    out[j] = sc * (float)(byte & 15) + of;
                    out[j + 1] = sc * (float)(byte >> 4) + of;
                }
                if (j < j1) out[j] = sc * (float)(row[j >> 1] & 15) + of;
            }
            else if (bits == 8) for (int j = j0; j < j1; j++) out[j] = sc * table[row[j]];
            else for (int j = j0; j < j1; j++) {
                size_t bit = (size_t)j * 6;
                unsigned w = row[bit >> 3];
                if ((bit & 7) > 2) w |= (unsigned)row[(bit >> 3) + 1] << 8;
                out[j] = sc * table[(w >> (bit & 7)) & 63] + of;
            }
        }
    }

    // nearest code for a value already divided by the scale (fp8 / fp6)
    unsigned nearest(float v) const {
        int half = kind == Q_FP8 ? 128 : 32;
        float a = std::fabs(v);
        int lo = (int)(std::upper_bound(table, table + half, a) - table) - 1;
        if (lo < 0) lo = 0;
        if (lo + 1 < half && table[lo + 1] - a < a - table[lo]) lo++;
        return (unsigned)(v < 0 ? lo + half : lo);
    }

    void encode(const float* W) {  // W: (N, K) row major
        parallel_for(N, (long)N * K * 16, [&](int n0, int n1) {
            std::vector<unsigned> best_c, c;
            for (int n = n0; n < n1; n++) {
                const float* x = W + (size_t)n * K;
                uint8_t* row = codes.data() + (size_t)n * stride;
                if (kind == Q_FP16) {
                    for (int j = 0; j < K; j++) put(row, j, f32_to_f16(x[j]));
                    continue;
                }
                int G = groups();
                for (int g = 0; g < G; g++) {
                    int j0 = g * group, len = std::min(K, j0 + group) - j0;
                    const float* v = x + j0;
                    float lo = v[0], hi = v[0], mx = 0.f;
                    for (int j = 0; j < len; j++) { lo = std::min(lo, v[j]); hi = std::max(hi, v[j]); mx = std::max(mx, std::fabs(v[j])); }
                    double best_err = -1;
                    float bs = 0.f, bo = 0.f;
                    c.assign(len, 0);
                    // try a few clipping ranges and keep the one with the smallest squared error
                    for (int step = 0; step < 8; step++) {
                        float shrink = 1.f - 0.04f * step, sc, of = 0.f;
                        if (kind == Q_INT4) { sc = (hi - lo) * shrink / 15.f; of = lo + (hi - lo) * (1.f - shrink) * 0.5f; }
                        else if (kind == Q_INT8) sc = mx * shrink / 127.f;
                        else sc = mx * shrink / table[(kind == Q_FP8 ? 128 : 32) - 1];
                        float inv = sc > 0.f ? 1.f / sc : 0.f;
                        double err = 0;
                        for (int j = 0; j < len; j++) {
                            unsigned code;
                            if (kind == Q_INT4) code = (unsigned)std::max(0, std::min(15, (int)std::lround((v[j] - of) * inv)));
                            else if (kind == Q_INT8) code = (unsigned)(128 + std::max(-127, std::min(127, (int)std::lround(v[j] * inv))));
                            else code = nearest(v[j] * inv);
                            c[j] = code;
                            double d = (double)v[j] - (sc * table[code] + of);
                            err += d * d;
                        }
                        if (best_err < 0 || err < best_err) { best_err = err; bs = sc; bo = of; best_c = c; }
                    }
                    scale[(size_t)n * G + g] = bs;
                    if (!off.empty()) off[(size_t)n * G + g] = bo;
                    for (int j = 0; j < len; j++) put(row, j0 + j, best_c[j]);
                }
            }
        }, 1);
    }

    size_t bytes() const { return codes.size() + (scale.size() + off.size()) * sizeof(float); }
};

constexpr int QPANEL = 32;

// x (..., K) @ Wq^T (K, N) -> (..., N). Gradient flows to x (so LoRA can sit on a quantized base).
inline Tensor qlinear(const Tensor& x, const std::shared_ptr<QMat>& q) {
    int K = q->K, N = q->N;
    if (x->shape.empty() || x->shape.back() != K) throw std::runtime_error("qlinear: bad shapes");
    int M = (int)(x->numel() / K);
    auto shp = x->shape;
    shp.back() = N;
    auto o = out_like(shp, {x});
    int panels = (N + QPANEL - 1) / QPANEL;
    const float* X = x->data.data();
    float* Y = o->data.data();
    // each thread decodes and multiplies its own panels
    bool direct = q->kind == Q_INT8 || (q->kind == Q_INT4 && q->group % 2 == 0);
    std::vector<float> sx;  // per (row of x, group) sum of x: the 4-bit offset term
    if (M <= 8 && q->kind == Q_INT4 && direct) {
        int G = q->groups();
        sx.assign((size_t)M * G, 0.f);
        for (int m = 0; m < M; m++)
            for (int g = 0; g < G; g++) {
                int j0 = g * q->group, j1 = std::min(K, j0 + q->group);
                float t = 0.f;
                for (int j = j0; j < j1; j++) t += X[(size_t)m * K + j];
                sx[(size_t)m * G + g] = t;
            }
    }
    if (M <= 8) {  // decoding a few tokens: decode one row at a time and dot it, no packing
        parallel_for(N, (long)N * K * (M + 8), [&](int a, int b) {
            thread_local std::vector<float> row;
            if (row.size() < (size_t)K) row.resize(K);
            int G = q->groups();
            for (int n = a; n < b; n++) {
                if (direct) {  // multiply straight from the compressed codes: no fp32 copy of the row
                    const uint8_t* codes = q->codes.data() + (size_t)n * q->stride;
                    for (int m = 0; m < M; m++) {
                        const float* x = X + (size_t)m * K;
                        float acc = 0.f;
                        for (int g = 0; g < G; g++) {
                            int j0 = g * q->group, len = std::min(K, j0 + q->group) - j0;
                            float sc = q->scale[(size_t)n * G + g];
                            if (q->kind == Q_INT8) acc += sc * dot_u8s(x + j0, codes + j0, len);
                            else acc += sc * dot_u4(x + j0, codes + (j0 >> 1), len) + q->off[(size_t)n * G + g] * sx[(size_t)m * G + g];
                        }
                        Y[(size_t)m * N + n] = acc;
                    }
                    continue;
                }
                q->decode_row(n, row.data());
                for (int m = 0; m < M; m++) Y[(size_t)m * N + n] = dot(X + (size_t)m * K, row.data(), K);
            }
        }, 8);
    } else
    parallel_for(panels, (long)N * K * (M + 8), [&](int a, int b) {
        std::vector<float> panel((size_t)std::min(QPANEL, N) * K);
        for (int pi = a; pi < b; pi++) {
            int n0 = pi * QPANEL, p = std::min(QPANEL, N - n0);
            for (int i = 0; i < p; i++) q->decode_row(n0 + i, &panel[(size_t)i * K]);
            gemm_general(X, K, 1, panel.data(), 1, K, Y + n0, N, M, p, K);
        }
    }, 1);
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, q, M, K, N]() {
            std::vector<float> panel((size_t)std::min(QPANEL, N) * K);
            for (int n0 = 0; n0 < N; n0 += QPANEL) {
                int p = std::min(QPANEL, N - n0);
                for (int i = 0; i < p; i++) q->decode_row(n0 + i, &panel[(size_t)i * K]);
                // dx (M,K) += g[:, n0:n0+p] (M,p) @ panel (p,K)
                gemm_general(op->grad.data() + n0, N, 1, panel.data(), K, 1, x->grad.data(), K, M, K, p);
            }
        };
    }
    return o;
}

// rows of a quantized matrix as fp32 (embedding lookup, inference only)
inline Tensor qembed(const std::shared_ptr<QMat>& q, const std::vector<int>& ids) {
    auto o = make_raw({(int)ids.size(), q->K}, false);
    for (size_t i = 0; i < ids.size(); i++) {
        if (ids[i] < 0 || ids[i] >= q->N) throw std::runtime_error("embedding: id out of range");
        q->decode_row(ids[i], o->data.data() + i * q->K);
    }
    return o;
}

}  // namespace mt
