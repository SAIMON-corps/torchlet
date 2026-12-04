#pragma once
// Optimizers (all fp32, threaded over big tensors). Hyperparameters can be read and changed at
// any time by name: opt->set("lr", 1e-3f), opt->get("beta1", v).
#include <string>
#include <memory>
#include "nn.hpp"

namespace mt {
namespace opt {

struct Base {
    std::vector<Tensor> params;
    double lr = 1e-3, wd = 0.0;
    explicit Base(std::vector<Tensor> p) : params(std::move(p)) {}
    virtual ~Base() = default;
    virtual void step() = 0;
    void zero_grad() { for (auto& p : params) std::fill(p->grad.begin(), p->grad.end(), 0.f); }
    virtual bool set(const std::string& k, double v) {
        if (k == "lr") { lr = v; return true; }
        if (k == "weight_decay") { wd = v; return true; }
        return false;
    }
    virtual bool get(const std::string& k, double& v) const {
        if (k == "lr") { v = lr; return true; }
        if (k == "weight_decay") { v = wd; return true; }
        return false;
    }

   protected:
    template <class F>
    static void each(size_t n, F&& f) {
        parallel_for((int)n, (long)n * 8, [&](int b, int e) { f(b, e); }, 4096);
    }
};

// SGD with optional momentum / nesterov. weight_decay is classic L2 (added to the gradient).
struct SGD : Base {
    double momentum = 0.0, nesterov = 0.0;
    std::vector<std::vector<float>> buf;
    explicit SGD(std::vector<Tensor> p) : Base(std::move(p)) { lr = 0.01; for (auto& t : params) buf.emplace_back(t->numel(), 0.f); }
    void step() override {
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            float* b = buf[k].data();
            float mo = (float)momentum, l = (float)lr, d = (float)wd;
            bool nest = nesterov != 0.0;
            each(params[k]->numel(), [=](int i0, int i1) {
                for (int i = i0; i < i1; i++) {
                    float gi = g[i] + d * w[i];
                    if (mo != 0.f) {
                        b[i] = mo * b[i] + gi;
                        gi = nest ? gi + mo * b[i] : b[i];
                    }
                    w[i] -= l * gi;
                }
            });
        }
    }
    bool set(const std::string& k, double v) override {
        if (k == "momentum") { momentum = v; return true; }
        if (k == "nesterov") { nesterov = v; return true; }
        return Base::set(k, v);
    }
    bool get(const std::string& k, double& v) const override {
        if (k == "momentum") { v = momentum; return true; }
        if (k == "nesterov") { v = nesterov; return true; }
        return Base::get(k, v);
    }
};

// Adam (weight_decay = L2 added to the gradient, like torch.optim.Adam) and
// AdamW (decoupled weight decay, like torch.optim.AdamW)
struct Adam : Base {
    double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    bool decoupled;
    int t = 0;
    std::vector<std::vector<float>> m, v;
    explicit Adam(std::vector<Tensor> p, bool dec = false) : Base(std::move(p)), decoupled(dec) {
        if (dec) wd = 0.01;
        for (auto& q : params) { m.emplace_back(q->numel(), 0.f); v.emplace_back(q->numel(), 0.f); }
    }
    void step() override {
        t++;
        double c1 = 1.0 - std::pow(b1, (double)t), c2 = 1.0 - std::pow(b2, (double)t);  // double: 1 - 0.999^t cancels badly in float
        float step_lr = (float)(lr / c1), sc2 = (float)(1.0 / std::sqrt(c2));
        float B1 = (float)b1, O1 = (float)(1.0 - b1), B2 = (float)b2, O2 = (float)(1.0 - b2);
        float E = (float)eps, D = (float)wd, L = (float)lr;
        bool dec = decoupled;
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            float* mm = m[k].data();
            float* vv = v[k].data();
            each(params[k]->numel(), [=](int i0, int i1) {
                for (int i = i0; i < i1; i++) {
                    float gi = dec ? g[i] : g[i] + D * w[i];
                    mm[i] = B1 * mm[i] + O1 * gi;
                    vv[i] = B2 * vv[i] + O2 * gi * gi;
                    float denom = std::sqrt(vv[i]) * sc2 + E;
                    if (dec) w[i] -= L * D * w[i];
                    w[i] -= step_lr * mm[i] / denom;
                }
            });
        }
    }
    bool set(const std::string& k, double x) override {
        if (k == "beta1") { b1 = x; return true; }
        if (k == "beta2") { b2 = x; return true; }
        if (k == "eps") { eps = x; return true; }
        return Base::set(k, x);
    }
    bool get(const std::string& k, double& x) const override {
        if (k == "beta1") { x = b1; return true; }
        if (k == "beta2") { x = b2; return true; }
        if (k == "eps") { x = eps; return true; }
        if (k == "step") { x = (double)t; return true; }
        return Base::get(k, x);
    }
};

// Lion (sign of an interpolated momentum): fewer states than Adam, use ~3-10x smaller lr.
struct Lion : Base {
    double b1 = 0.9, b2 = 0.99;
    std::vector<std::vector<float>> m;
    explicit Lion(std::vector<Tensor> p) : Base(std::move(p)) { lr = 1e-4; for (auto& q : params) m.emplace_back(q->numel(), 0.f); }
    void step() override {
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            float* mm = m[k].data();
            float B1 = (float)b1, O1 = (float)(1.0 - b1), B2 = (float)b2, O2 = (float)(1.0 - b2), L = (float)lr, D = (float)wd;
            each(params[k]->numel(), [=](int i0, int i1) {
                for (int i = i0; i < i1; i++) {
                    float u = B1 * mm[i] + O1 * g[i];
                    float sg = u > 0.f ? 1.f : (u < 0.f ? -1.f : 0.f);
                    w[i] -= L * (sg + D * w[i]);
                    mm[i] = B2 * mm[i] + O2 * g[i];
                }
            });
        }
    }
    bool set(const std::string& k, double x) override {
        if (k == "beta1") { b1 = x; return true; }
        if (k == "beta2") { b2 = x; return true; }
        return Base::set(k, x);
    }
    bool get(const std::string& k, double& x) const override {
        if (k == "beta1") { x = b1; return true; }
        if (k == "beta2") { x = b2; return true; }
        return Base::get(k, x);
    }
};

// RMSprop (optional momentum)
struct RMSprop : Base {
    double alpha = 0.99, eps = 1e-8, momentum = 0.0;
    std::vector<std::vector<float>> sq, buf;
    explicit RMSprop(std::vector<Tensor> p) : Base(std::move(p)) {
        lr = 0.01;
        for (auto& q : params) { sq.emplace_back(q->numel(), 0.f); buf.emplace_back(q->numel(), 0.f); }
    }
    void step() override {
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            float* s = sq[k].data();
            float* b = buf[k].data();
            float A = (float)alpha, OA = (float)(1.0 - alpha), E = (float)eps, Mo = (float)momentum, L = (float)lr, D = (float)wd;
            each(params[k]->numel(), [=](int i0, int i1) {
                for (int i = i0; i < i1; i++) {
                    float gi = g[i] + D * w[i];
                    s[i] = A * s[i] + OA * gi * gi;
                    float upd = gi / (std::sqrt(s[i]) + E);
                    if (Mo != 0.f) { b[i] = Mo * b[i] + upd; upd = b[i]; }
                    w[i] -= L * upd;
                }
            });
        }
    }
    bool set(const std::string& k, double x) override {
        if (k == "alpha") { alpha = x; return true; }
        if (k == "eps") { eps = x; return true; }
        if (k == "momentum") { momentum = x; return true; }
        return Base::set(k, x);
    }
    bool get(const std::string& k, double& x) const override {
        if (k == "alpha") { x = alpha; return true; }
        if (k == "eps") { x = eps; return true; }
        if (k == "momentum") { x = momentum; return true; }
        return Base::get(k, x);
    }
};

// Adagrad
struct Adagrad : Base {
    double eps = 1e-10;
    std::vector<std::vector<float>> sum;
    explicit Adagrad(std::vector<Tensor> p) : Base(std::move(p)) { lr = 0.01; for (auto& q : params) sum.emplace_back(q->numel(), 0.f); }
    void step() override {
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            float* s = sum[k].data();
            float E = (float)eps, L = (float)lr, D = (float)wd;
            each(params[k]->numel(), [=](int i0, int i1) {
                for (int i = i0; i < i1; i++) {
                    float gi = g[i] + D * w[i];
                    s[i] += gi * gi;
                    w[i] -= L * gi / (std::sqrt(s[i]) + E);
                }
            });
        }
    }
    bool set(const std::string& k, double x) override {
        if (k == "eps") { eps = x; return true; }
        return Base::set(k, x);
    }
    bool get(const std::string& k, double& x) const override {
        if (k == "eps") { x = eps; return true; }
        return Base::get(k, x);
    }
};

// factory by name: "sgd", "adam", "adamw", "lion", "rmsprop", "adagrad" (PyTorch default hyperparameters)
inline std::unique_ptr<Base> create(const std::string& name, std::vector<Tensor> p) {
    if (name == "sgd") return std::make_unique<SGD>(std::move(p));
    if (name == "adam") return std::make_unique<Adam>(std::move(p), false);
    if (name == "adamw") return std::make_unique<Adam>(std::move(p), true);
    if (name == "lion") return std::make_unique<Lion>(std::move(p));
    if (name == "rmsprop") return std::make_unique<RMSprop>(std::move(p));
    if (name == "adagrad") return std::make_unique<Adagrad>(std::move(p));
    throw std::runtime_error("unknown optimizer: " + name);
}

}  // namespace opt
}  // namespace mt
