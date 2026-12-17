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
    // raw state buffers (moments, step counter), in a fixed order: used to save and resume training
    using Blobs = std::vector<std::pair<void*, size_t>>;
    virtual Blobs blobs() { return {}; }
    template <class T>
    static void add_blobs(Blobs& out, std::vector<std::vector<T>>& v) {
        for (auto& x : v) out.push_back({x.data(), x.size() * sizeof(T)});
    }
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
    Blobs blobs() override { Blobs o; add_blobs(o, buf); return o; }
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
    Blobs blobs() override { Blobs o; o.push_back({&t, sizeof(t)}); add_blobs(o, m); add_blobs(o, v); return o; }
    void step() override {
        t++;
        double c1 = 1.0 - std::pow(b1, (double)t), c2 = 1.0 - std::pow(b2, (double)t);  // double: 1 - 0.999^t cancels badly in float
        float step_lr = (float)(lr / c1), sc2 = (float)(1.0 / std::sqrt(c2));
        float B1 = (float)b1, O1 = (float)(1.0 - b1), B2 = (float)b2, O2 = (float)(1.0 - b2);
        AdamHP hp{B1, O1, B2, O2, sc2, (float)eps, (float)wd, (float)lr, step_lr, decoupled};
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            float* mm = m[k].data();
            float* vv = v[k].data();
            each(params[k]->numel(), [=](int i0, int i1) { adam_update(w + i0, g + i0, mm + i0, vv + i0, i1 - i0, hp); });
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
    Blobs blobs() override { Blobs o; add_blobs(o, m); return o; }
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
    Blobs blobs() override { Blobs o; add_blobs(o, sq); add_blobs(o, buf); return o; }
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
    Blobs blobs() override { Blobs o; add_blobs(o, sum); return o; }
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

// 8-bit Adam / AdamW: both moments are stored in 8 bits (one float scale per 256 weights), so the
// optimizer state takes about 2 bytes per weight instead of 8. m is int8; v is stored as sqrt(v) in
// uint8. Stochastic rounding keeps small updates from being lost. Weights and math stay fp32.
struct Adam8bit : Base {
    static constexpr int BLK = 256;
    double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    bool decoupled;
    int t = 0;
    std::vector<std::vector<int8_t>> m;
    std::vector<std::vector<uint8_t>> v;
    std::vector<std::vector<float>> ms, vs;  // per-block scales
    explicit Adam8bit(std::vector<Tensor> p, bool dec) : Base(std::move(p)), decoupled(dec) {
        if (dec) wd = 0.01;
        for (auto& q : params) {
            size_t n = q->numel(), nb = (n + BLK - 1) / BLK;
            m.emplace_back(n, (int8_t)0);
            v.emplace_back(n, (uint8_t)0);
            ms.emplace_back(nb, 0.f);
            vs.emplace_back(nb, 0.f);
        }
    }
    Blobs blobs() override {
        Blobs o;
        o.push_back({&t, sizeof(t)});
        add_blobs(o, m); add_blobs(o, v); add_blobs(o, ms); add_blobs(o, vs);
        return o;
    }
    static inline float rnd01(uint32_t& s) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return (float)(s >> 8) * (1.f / 16777216.f);
    }
    void step() override {
        t++;
        double c1 = 1.0 - std::pow(b1, (double)t), c2 = 1.0 - std::pow(b2, (double)t);
        float step_lr = (float)(lr / c1), sc2 = (float)(1.0 / std::sqrt(c2));
        float B1 = (float)b1, O1 = (float)(1.0 - b1), B2 = (float)b2, O2 = (float)(1.0 - b2);
        float E = (float)eps, D = (float)wd, L = (float)lr;
        bool dec = decoupled;
        for (size_t k = 0; k < params.size(); k++) {
            float* w = params[k]->data.data();
            const float* g = params[k]->grad.data();
            int8_t* mm = m[k].data();
            uint8_t* vv = v[k].data();
            float* mscale = ms[k].data();
            float* vscale = vs[k].data();
            int n = (int)params[k]->numel(), nb = (n + BLK - 1) / BLK, step = t;
            parallel_for(nb, (long)n * 16, [&](int b0, int b1_) {
                float mf[BLK], sv[BLK];
                for (int blk = b0; blk < b1_; blk++) {
                    int off = blk * BLK, len = std::min(BLK, n - off);
                    float gi_[BLK], nv_[BLK], sq_[BLK], inv_[BLK];
                    for (int j = 0; j < len; j++) {
                        int i = off + j;
                        float gi = dec ? g[i] : g[i] + D * w[i];
                        float root = (float)vv[i] * vscale[blk];
                        gi_[j] = gi;
                        mf[j] = B1 * (float)mm[i] * mscale[blk] + O1 * gi;
                        nv_[j] = B2 * root * root + O2 * gi * gi;
                    }
                    vsqrt_arr(sv, nv_, len);
                    for (int j = 0; j < len; j++) sq_[j] = sv[j] * sc2 + E;
                    vrecip_arr(inv_, sq_, len);
                    float mmax = 0.f, vmax = 0.f;
                    for (int j = 0; j < len; j++) {
                        int i = off + j;
                        if (dec) w[i] -= L * D * w[i];
                        w[i] -= step_lr * mf[j] * inv_[j];
                        mmax = std::max(mmax, std::fabs(mf[j]));
                        vmax = std::max(vmax, sv[j]);
                    }
                    float a = mmax / 127.f, c = vmax / 255.f;
                    float ia = a > 0.f ? 1.f / a : 0.f, ic = c > 0.f ? 1.f / c : 0.f;
                    uint32_t seed = (uint32_t)blk * 2654435761u ^ (uint32_t)step * 2246822519u ^ (uint32_t)k * 3266489917u;
                    if (!seed) seed = 1;
                    for (int j = 0; j < len; j++) {
                        int qm = (int)std::floor(mf[j] * ia + rnd01(seed));
                        int qv = (int)(sv[j] * ic + rnd01(seed));
                        mm[off + j] = (int8_t)std::max(-127, std::min(127, qm));
                        vv[off + j] = (uint8_t)std::min(255, qv);
                    }
                    mscale[blk] = a;
                    vscale[blk] = c;
                }
            }, 1);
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

// factory by name: "sgd", "adam", "adamw", "lion", "rmsprop", "adagrad" (PyTorch default hyperparameters)
inline std::unique_ptr<Base> create(const std::string& name, std::vector<Tensor> p) {
    if (name == "sgd") return std::make_unique<SGD>(std::move(p));
    if (name == "adam") return std::make_unique<Adam>(std::move(p), false);
    if (name == "adamw") return std::make_unique<Adam>(std::move(p), true);
    if (name == "adam8bit") return std::make_unique<Adam8bit>(std::move(p), false);
    if (name == "adamw8bit") return std::make_unique<Adam8bit>(std::move(p), true);
    if (name == "lion") return std::make_unique<Lion>(std::move(p));
    if (name == "rmsprop") return std::make_unique<RMSprop>(std::move(p));
    if (name == "adagrad") return std::make_unique<Adagrad>(std::move(p));
    throw std::runtime_error("unknown optimizer: " + name);
}

}  // namespace opt
}  // namespace mt
