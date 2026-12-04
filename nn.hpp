#pragma once
#include <random>
#include <cmath>
#include "tensor.hpp"

namespace mt {

inline Tensor cross_entropy(const Tensor& logits, const std::vector<int>& tgt) {
    int N = logits->shape[0], C = logits->shape[1];
    if ((int)tgt.size() != N) throw std::runtime_error("cross_entropy: target size");
    auto probs = std::make_shared<std::vector<float>>(logits->numel());
    auto o = out_like({1}, {logits});
    float loss = 0.f;
    for (int r = 0; r < N; r++) {
        const float* x = &logits->data[r * C];
        float* p = &(*probs)[r * C];
        float mx = *std::max_element(x, x + C), s = 0.f;
        for (int i = 0; i < C; i++) { p[i] = std::exp(x[i] - mx); s += p[i]; }
        for (int i = 0; i < C; i++) p[i] /= s;
        loss -= std::log(p[tgt[r]] + 1e-12f);
    }
    o->data[0] = loss / N;
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [logits, op, probs, tgt, N, C]() {
            float g = op->grad[0] / N;
            for (int r = 0; r < N; r++)
                for (int i = 0; i < C; i++)
                    logits->grad[r * C + i] += g * ((*probs)[r * C + i] - (i == tgt[r] ? 1.f : 0.f));
        };
    }
    return o;
}

inline Tensor embedding(const Tensor& w, const std::vector<int>& ids) {
    int D = w->shape[1], N = (int)ids.size();
    auto o = out_like({N, D}, {w});
    for (int i = 0; i < N; i++)
        std::copy(&w->data[ids[i] * D], &w->data[ids[i] * D] + D, &o->data[i * D]);
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [w, op, ids, D, N]() {
            for (int i = 0; i < N; i++)
                for (int j = 0; j < D; j++) w->grad[ids[i] * D + j] += op->grad[i * D + j];
        };
    }
    return o;
}

inline Tensor layernorm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps = 1e-5f) {
    int D = x->shape.back(), R = (int)(x->numel() / D);
    auto o = out_like(x->shape, {x, gamma, beta});
    auto xhat = std::make_shared<std::vector<float>>(x->numel());
    auto rstd = std::make_shared<std::vector<float>>(R);
    for (int r = 0; r < R; r++) {
        const float* xr = &x->data[r * D];
        float m = 0.f, v = 0.f;
        for (int i = 0; i < D; i++) m += xr[i];
        m /= D;
        for (int i = 0; i < D; i++) v += (xr[i] - m) * (xr[i] - m);
        v /= D;
        float rs = 1.f / std::sqrt(v + eps);
        (*rstd)[r] = rs;
        for (int i = 0; i < D; i++) {
            float xh = (xr[i] - m) * rs;
            (*xhat)[r * D + i] = xh;
            o->data[r * D + i] = xh * gamma->data[i] + beta->data[i];
        }
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, gamma, beta, op, xhat, rstd, D, R]() {
            for (int r = 0; r < R; r++) {
                const float* g = &op->grad[r * D];
                const float* xh = &(*xhat)[r * D];
                float s1 = 0.f, s2 = 0.f;
                for (int i = 0; i < D; i++) {
                    float dxh = g[i] * gamma->data[i];
                    s1 += dxh;
                    s2 += dxh * xh[i];
                    if (gamma->requires_grad) gamma->grad[i] += g[i] * xh[i];
                    if (beta->requires_grad) beta->grad[i] += g[i];
                }
                if (x->requires_grad)
                    for (int i = 0; i < D; i++) {
                        float dxh = g[i] * gamma->data[i];
                        x->grad[r * D + i] += (*rstd)[r] * (dxh - s1 / D - xh[i] * s2 / D);
                    }
            }
        };
    }
    return o;
}

inline Tensor randn_param(const std::vector<int>& shape, float scale, std::mt19937& rng) {
    auto t = make(shape, true);
    std::normal_distribution<float> nd(0.f, scale);
    for (auto& v : t->data) v = nd(rng);
    return t;
}

struct Module {
    virtual ~Module() = default;
    virtual std::vector<Tensor> parameters() { return {}; }
};

struct Linear : Module {
    Tensor W, b;
    Linear(int in, int out, std::mt19937& rng) {
        float s = 1.f / std::sqrt((float)in);
        W = make({in, out}, true);
        b = make({1, out}, true);
        std::uniform_real_distribution<float> u(-s, s);
        for (auto& v : W->data) v = u(rng);
        for (auto& v : b->data) v = u(rng);
    }
    Tensor operator()(const Tensor& x) { return add(matmul(x, W), b); }
    std::vector<Tensor> parameters() override { return {W, b}; }
};

struct Embedding : Module {
    Tensor W;
    Embedding(int V, int D, std::mt19937& rng) { W = randn_param({V, D}, 0.02f, rng); }
    Tensor operator()(const std::vector<int>& ids) { return embedding(W, ids); }
    std::vector<Tensor> parameters() override { return {W}; }
};

struct LayerNorm : Module {
    Tensor g, b;
    float eps;
    LayerNorm(int D, float e = 1e-5f) : eps(e) {
        g = make({1, D}, true);
        b = make({1, D}, true);
        std::fill(g->data.begin(), g->data.end(), 1.f);
    }
    Tensor operator()(const Tensor& x) { return layernorm(x, g, b, eps); }
    std::vector<Tensor> parameters() override { return {g, b}; }
};

struct Optimizer {
    std::vector<Tensor> params;
    explicit Optimizer(std::vector<Tensor> p) : params(std::move(p)) {}
    virtual ~Optimizer() = default;
    void zero_grad() { for (auto& p : params) std::fill(p->grad.begin(), p->grad.end(), 0.f); }
    virtual void step() = 0;
};

struct SGD : Optimizer {
    float lr, momentum;
    std::vector<std::vector<float>> vel;
    SGD(std::vector<Tensor> p, float lr_, float mom = 0.f) : Optimizer(std::move(p)), lr(lr_), momentum(mom) {
        for (auto& t : params) vel.emplace_back(t->numel(), 0.f);
    }
    void step() override {
        for (size_t k = 0; k < params.size(); k++) {
            auto& p = params[k];
            for (size_t i = 0; i < p->numel(); i++) {
                vel[k][i] = momentum * vel[k][i] + p->grad[i];
                p->data[i] -= lr * vel[k][i];
            }
        }
    }
};

struct Adam : Optimizer {
    float lr, b1, b2, eps, wd;
    int t = 0;
    std::vector<std::vector<float>> m, v;
    Adam(std::vector<Tensor> p, float lr_ = 1e-3f, float b1_ = 0.9f, float b2_ = 0.999f,
         float eps_ = 1e-8f, float wd_ = 0.f)
        : Optimizer(std::move(p)), lr(lr_), b1(b1_), b2(b2_), eps(eps_), wd(wd_) {
        for (auto& q : params) { m.emplace_back(q->numel(), 0.f); v.emplace_back(q->numel(), 0.f); }
    }
    void step() override {
        t++;
        float c1 = 1.f - std::pow(b1, (float)t), c2 = 1.f - std::pow(b2, (float)t);
        for (size_t k = 0; k < params.size(); k++) {
            auto& p = params[k];
            for (size_t i = 0; i < p->numel(); i++) {
                float g = p->grad[i];
                m[k][i] = b1 * m[k][i] + (1.f - b1) * g;
                v[k][i] = b2 * v[k][i] + (1.f - b2) * g * g;
                float mh = m[k][i] / c1, vh = v[k][i] / c2;
                p->data[i] -= lr * (mh / (std::sqrt(vh) + eps) + wd * p->data[i]);
            }
        }
    }
};

inline void clip_grad_norm(const std::vector<Tensor>& params, float max_norm) {
    double s = 0;
    for (auto& p : params) for (float g : p->grad) s += (double)g * g;
    float n = (float)std::sqrt(s);
    if (n > max_norm) {
        float k = max_norm / (n + 1e-6f);
        for (auto& p : params) for (auto& g : p->grad) g *= k;
    }
}

}  // namespace mt

