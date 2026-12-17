#pragma once
#include "nn.hpp"

namespace mt {

// gelu(x) = x * sigmoid(2u), u = sqrt(2/pi) * (x + 0.044715 x^3)  (identical to the tanh form)
inline Tensor gelu(const Tensor& a) {
    // s = sigmoid(2u) = 1 / (1 + exp(-2u))
    auto sig = [](float* s, const float* x, int n) {
        const float k = 0.7978845608f;
        for (int i = 0; i < n; i++) s[i] = -2.f * k * (x[i] + 0.044715f * x[i] * x[i] * x[i]);
        vexp(s, s, n);
        for (int i = 0; i < n; i++) s[i] = 1.f / (1.f + s[i]);
    };
    return exp_unary(a,
        [sig](const float* x, float* y, int n) {
            float s[256];
            sig(s, x, n);
            for (int i = 0; i < n; i++) y[i] = x[i] * s[i];
        },
        [sig](const float* x, const float* g, float* d, int n) {
            const float k = 0.7978845608f;
            float s[256];
            sig(s, x, n);
            for (int i = 0; i < n; i++)
                d[i] += g[i] * (s[i] + 2.f * x[i] * s[i] * (1.f - s[i]) * k * (1.f + 3.f * 0.044715f * x[i] * x[i]));
        });
}

// Fused causal multi-head attention. q,k,v: (B*T, C), C = H*hd. One job per (batch, head).
// Memory: only the per-row softmax statistics (max, 1/sum) are kept, not the T x T probability
// matrix; backward recomputes each row's probabilities with the same arithmetic as forward.
inline Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int B, int T, int H) {
    int C = q->shape[1];
    if (q->shape[0] != B * T || C % H != 0 || k->shape != q->shape || v->shape != q->shape)
        throw std::runtime_error("causal_attention: bad shapes");
    int hd = C / H;
    float scale = 1.f / std::sqrt((float)hd);
    auto o = out_like({B * T, C}, {q, k, v});
    auto stat = std::make_shared<std::vector<float>>((size_t)B * H * T * 2);  // [max, 1/sum] per row
    const float *Q = q->data.data(), *K = k->data.data(), *V = v->data.data();
    float* O = o->data.data();
    float* S = stat->data();
    long work = (long)B * H * T * T * hd / 2;
    parallel_for(B * H, work, [&](int b0, int b1) {
        std::vector<float> row(T);
        for (int bh = b0; bh < b1; bh++) {
            int b = bh / H, h = bh % H;
            for (int i = 0; i < T; i++) {
                const float* qi = Q + (size_t)(b * T + i) * C + h * hd;
                float mx = -1e30f;
                for (int j = 0; j <= i; j++) {
                    row[j] = dot(qi, K + (size_t)(b * T + j) * C + h * hd, hd) * scale;
                    mx = std::max(mx, row[j]);
                }
                float s = 0.f;
                for (int j = 0; j <= i; j++) { row[j] = fast_exp(row[j] - mx); s += row[j]; }
                float inv = 1.f / s;
                S[((size_t)bh * T + i) * 2] = mx;
                S[((size_t)bh * T + i) * 2 + 1] = inv;
                float* oi = O + (size_t)(b * T + i) * C + h * hd;
                for (int j = 0; j <= i; j++) axpy1(oi, V + (size_t)(b * T + j) * C + h * hd, row[j] * inv, hd);
            }
        }
    });
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [q, k, v, op, stat, B, T, H, C, hd, scale, work]() {
            float* S = stat->data();
            parallel_for(B * H, work * 2, [&](int b0, int b1) {
                std::vector<float> p(T), dp(T);
                for (int bh = b0; bh < b1; bh++) {
                    int b = bh / H, h = bh % H;
                    for (int i = 0; i < T; i++) {
                        size_t ri = (size_t)(b * T + i) * C + h * hd;
                        const float* qi = q->data.data() + ri;
                        const float* doi = op->grad.data() + ri;
                        float mx = S[((size_t)bh * T + i) * 2], inv = S[((size_t)bh * T + i) * 2 + 1];
                        float sdp = 0.f;
                        for (int j = 0; j <= i; j++) {
                            size_t rj = (size_t)(b * T + j) * C + h * hd;
                            p[j] = fast_exp(dot(qi, k->data.data() + rj, hd) * scale - mx) * inv;
                            dp[j] = dot(doi, v->data.data() + rj, hd);
                            sdp += p[j] * dp[j];
                        }
                        for (int j = 0; j <= i; j++) {
                            size_t rj = (size_t)(b * T + j) * C + h * hd;
                            float ds = p[j] * (dp[j] - sdp) * scale;
                            if (v->requires_grad) axpy1(v->grad.data() + rj, doi, p[j], hd);
                            if (q->requires_grad) axpy1(q->grad.data() + ri, k->data.data() + rj, ds, hd);
                            if (k->requires_grad) axpy1(k->grad.data() + rj, qi, ds, hd);
                        }
                    }
                }
            });
        };
    }
    return o;
}

}  // namespace mt
