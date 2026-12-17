#pragma once
// Mixture of Experts. Routing weights, the combine step, and a fused expert layer that runs
// different experts on different threads (each expert only sees the tokens routed to it).
#include "nn.hpp"
#include "ops2.hpp"

namespace mt {

// ids: N*k chosen experts (-1 = dropped). Returns (N, k) weights.
//   sigmoid = false: softmax over the chosen logits (Mixtral)
//   sigmoid = true : sigmoid score of each chosen expert, normalized to sum 1 (DeepSeek-V3)
// A dropped slot keeps its share in the denominator, so the other weights do not grow.
inline Tensor moe_weights(const Tensor& logits, const std::vector<int>& chosen, const std::vector<int>& kept,
                          int k, bool sigmoid_mode) {
    if (logits->shape.size() != 2) throw std::runtime_error("moe_weights: logits must be (N, E)");
    int N = logits->shape[0], E = logits->shape[1];
    if (k < 1 || (int)chosen.size() != N * k || (int)kept.size() != N * k) throw std::runtime_error("moe_weights: ids size");
    for (int i : chosen) if (i < 0 || i >= E) throw std::runtime_error("moe_weights: expert id out of range");
    auto o = out_like({N, k}, {logits});
    auto score = std::make_shared<std::vector<float>>((size_t)N * k);
    auto den = std::make_shared<std::vector<float>>(N);
    for (int n = 0; n < N; n++) {
        const float* x = &logits->data[(size_t)n * E];
        float* s = &(*score)[(size_t)n * k];
        const int* ids = &chosen[(size_t)n * k];
        float mx = -1e30f, sum = 0.f;
        if (!sigmoid_mode) for (int j = 0; j < k; j++) mx = std::max(mx, x[ids[j]]);
        for (int j = 0; j < k; j++) {
            s[j] = sigmoid_mode ? 1.f / (1.f + fast_exp(-x[ids[j]])) : fast_exp(x[ids[j]] - mx);
            sum += s[j];
        }
        (*den)[n] = sum = std::max(sum, 1e-20f);
        for (int j = 0; j < k; j++) o->data[(size_t)n * k + j] = kept[(size_t)n * k + j] ? s[j] / sum : 0.f;
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [logits, op, score, den, chosen, kept, k, N, E, sigmoid_mode]() {
            for (int n = 0; n < N; n++) {
                const float* s = &(*score)[(size_t)n * k];
                const float* g = &op->grad[(size_t)n * k];
                float sum = (*den)[n], acc = 0.f;
                for (int j = 0; j < k; j++) if (kept[(size_t)n * k + j]) acc += g[j] * s[j] / sum;
                for (int j = 0; j < k; j++) {
                    float ds = ((kept[(size_t)n * k + j] ? g[j] : 0.f) - acc) / sum;  // d out / d score
                    float dx = sigmoid_mode ? s[j] * (1.f - s[j]) : s[j];           // d score / d logit
                    logits->grad[(size_t)n * E + chosen[(size_t)n * k + j]] += ds * dx;
                }
            }
        };
    }
    return o;
}

// log(sum(exp(x))) over each row of (N, E) -> (N, 1); used by the router z-loss
inline Tensor logsumexp(const Tensor& x) {
    if (x->shape.size() != 2) throw std::runtime_error("logsumexp: need (N, E)");
    int N = x->shape[0], E = x->shape[1];
    auto o = out_like({N, 1}, {x});
    for (int n = 0; n < N; n++) {
        const float* r = &x->data[(size_t)n * E];
        float mx = *std::max_element(r, r + E), s = 0.f;
        for (int i = 0; i < E; i++) s += fast_exp(r[i] - mx);
        o->data[n] = mx + std::log(s);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, N, E]() {
            for (int n = 0; n < N; n++) {
                const float* r = &x->data[(size_t)n * E];
                for (int i = 0; i < E; i++) x->grad[(size_t)n * E + i] += op->grad[n] * fast_exp(r[i] - op->data[n]);
            }
        };
    }
    return o;
}

// where expert e's tokens come from: token index and which of the k weight slots
struct Route {
    std::vector<std::vector<int>> tok, slot;
    Route(const std::vector<int>& ids, int N, int k, int E) : tok(E), slot(E) {
        if ((int)ids.size() != N * k) throw std::runtime_error("moe: ids size");
        for (int n = 0; n < N; n++)
            for (int j = 0; j < k; j++) {
                int e = ids[(size_t)n * k + j];
                if (e < 0) continue;
                if (e >= E) throw std::runtime_error("moe: expert id out of range");
                tok[e].push_back(n);
                slot[e].push_back(j);
            }
    }
};

// out[tok] += weight[tok, slot] * ys[e][row]  for ordinary (module) experts
inline Tensor moe_combine(const std::vector<Tensor>& ys, const Tensor& w, const std::vector<int>& ids, int C) {
    int N = w->shape[0], k = w->shape[1], E = (int)ys.size();
    auto rt = std::make_shared<Route>(ids, N, k, E);
    bool rg = w->requires_grad;
    for (int e = 0; e < E; e++) {
        if (rt->tok[e].empty()) continue;
        if (!ys[e] || ys[e]->numel() != rt->tok[e].size() * C) throw std::runtime_error("moe_combine: bad expert output");
        rg = rg || ys[e]->requires_grad;
    }
    auto o = make({N, C}, false);
    for (int e = 0; e < E; e++)
        for (size_t r = 0; r < rt->tok[e].size(); r++) {
            int n = rt->tok[e][r];
            float wv = w->data[(size_t)n * k + rt->slot[e][r]];
            axpy1(&o->data[(size_t)n * C], &ys[e]->data[r * C], wv, C);
        }
    if (rg && grad_enabled()) {
        o->requires_grad = true;
        o->parents.push_back(w);
        for (int e = 0; e < E; e++) if (!rt->tok[e].empty()) o->parents.push_back(ys[e]);
        Impl* op = o.get();
        o->backward_fn = [ys, w, op, rt, C, k, E]() {
            for (int e = 0; e < E; e++)
                for (size_t r = 0; r < rt->tok[e].size(); r++) {
                    int n = rt->tok[e][r], j = rt->slot[e][r];
                    const float* g = &op->grad[(size_t)n * C];
                    if (w->requires_grad) w->grad[(size_t)n * k + j] += dot(g, &ys[e]->data[r * C], C);
                    if (ys[e]->requires_grad) axpy1(&ys[e]->grad[r * C], g, w->data[(size_t)n * k + j], C);
                }
        };
    }
    return o;
}

// One plain fp32 expert: SwiGLU (wg set) or GELU (wg empty); biases optional.
struct ExpertW { Tensor wg, bg, wu, bu, wd, bd; };

inline void add_row_bias(float* y, const Tensor& b, int rows, int cols) {
    if (!b) return;
    for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) y[(size_t)r * cols + c] += b->data[c];
}
inline void sum_rows_into(Tensor& b, const float* g, int rows, int cols) {
    if (!b || !b->requires_grad) return;
    for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) b->grad[c] += g[(size_t)r * cols + c];
}

// x (N, C) -> (N, C). Experts run in parallel; the result does not depend on the thread count.
inline Tensor moe_ffn(const Tensor& x, const Tensor& w, const std::vector<int>& ids, const std::vector<ExpertW>& ex) {
    if (x->shape.size() != 2 || w->shape.size() != 2 || w->shape[0] != x->shape[0]) throw std::runtime_error("moe_ffn: bad shapes");
    int N = x->shape[0], C = x->shape[1], k = w->shape[1], E = (int)ex.size();
    for (auto& p : ex) {
        if (!p.wu || !p.wd || p.wu->shape.size() != 2 || p.wu->shape[0] != C || p.wd->shape[1] != C ||
            p.wd->shape[0] != p.wu->shape[1] || (p.wg && p.wg->shape != p.wu->shape))
            throw std::runtime_error("moe_ffn: bad expert shapes");
    }
    struct Cache { std::vector<float> xs, gate, up, hid, out; };
    auto rt = std::make_shared<Route>(ids, N, k, E);
    auto cache = std::make_shared<std::vector<Cache>>(E);
    long work = 0;
    for (int e = 0; e < E; e++) work += (long)rt->tok[e].size() * C * ex[e].wu->shape[1] * 3 + (long)rt->tok[e].size() * ex[e].wu->shape[1] * EXP_COST;
    parallel_for(E, work, [&](int e0, int e1) {
        for (int e = e0; e < e1; e++) {
            int n = (int)rt->tok[e].size();
            if (!n) continue;
            const ExpertW& p = ex[e];
            Cache& c = (*cache)[e];
            int H = p.wu->shape[1];
            c.xs.resize((size_t)n * C);
            for (int r = 0; r < n; r++) std::memcpy(&c.xs[(size_t)r * C], &x->data[(size_t)rt->tok[e][r] * C], C * sizeof(float));
            c.up.assign((size_t)n * H, 0.f);
            gemm_nn(c.xs.data(), p.wu->data.data(), c.up.data(), n, C, H);
            add_row_bias(c.up.data(), p.bu, n, H);
            c.hid.resize((size_t)n * H);
            if (p.wg) {
                c.gate.assign((size_t)n * H, 0.f);
                gemm_nn(c.xs.data(), p.wg->data.data(), c.gate.data(), n, C, H);
                add_row_bias(c.gate.data(), p.bg, n, H);
                for (int i0 = 0; i0 < n * H; i0 += 256) {
                    int m = std::min(256, n * H - i0);
                    float s[256];
                    vsigmoid(s, &c.gate[i0], m);
                    for (int i = 0; i < m; i++) c.hid[i0 + i] = c.gate[i0 + i] * s[i] * c.up[i0 + i];
                }
            } else {
                const float kk = 0.7978845608f;
                for (int i0 = 0; i0 < n * H; i0 += 256) {
                    int m = std::min(256, n * H - i0);
                    float s[256];
                    const float* u = &c.up[i0];
                    for (int i = 0; i < m; i++) s[i] = -2.f * kk * (u[i] + 0.044715f * u[i] * u[i] * u[i]);
                    vexp(s, s, m);
                    for (int i = 0; i < m; i++) c.hid[i0 + i] = u[i] / (1.f + s[i]);
                }
            }
            c.out.assign((size_t)n * C, 0.f);
            gemm_nn(c.hid.data(), p.wd->data.data(), c.out.data(), n, H, C);
            add_row_bias(c.out.data(), p.bd, n, C);
        }
    }, 1);

    bool rg = x->requires_grad || w->requires_grad;
    std::vector<Tensor> parents{x, w};
    for (auto& p : ex)
        for (const Tensor* t : {&p.wg, &p.bg, &p.wu, &p.bu, &p.wd, &p.bd})
            if (*t) { parents.push_back(*t); rg = rg || (*t)->requires_grad; }
    auto o = make({N, C}, false);
    for (int e = 0; e < E; e++)
        for (size_t r = 0; r < rt->tok[e].size(); r++) {
            int n = rt->tok[e][r];
            axpy1(&o->data[(size_t)n * C], &(*cache)[e].out[r * C], w->data[(size_t)n * k + rt->slot[e][r]], C);
        }
    if (rg && grad_enabled()) {
        o->requires_grad = true;
        o->parents = parents;
        Impl* op = o.get();
        o->backward_fn = [x, w, op, rt, cache, ex, C, k, E, work]() {
            std::vector<std::vector<float>> dxs(E);
            parallel_for(E, work * 2, [&](int e0, int e1) {
                for (int e = e0; e < e1; e++) {
                    int n = (int)rt->tok[e].size();
                    if (!n) continue;
                    ExpertW p = ex[e];
                    Cache& c = (*cache)[e];
                    int H = p.wu->shape[1];
                    std::vector<float> dy((size_t)n * C), dh((size_t)n * H, 0.f), du((size_t)n * H), dg;
                    for (int r = 0; r < n; r++) {
                        int tk = rt->tok[e][r], j = rt->slot[e][r];
                        const float* g = &op->grad[(size_t)tk * C];
                        float wv = w->data[(size_t)tk * k + j];
                        for (int i = 0; i < C; i++) dy[(size_t)r * C + i] = g[i] * wv;
                        // each (token, slot) belongs to exactly one expert, so no write races
                        if (w->requires_grad) w->grad[(size_t)tk * k + j] += dot(g, &c.out[(size_t)r * C], C);
                    }
                    sum_rows_into(p.bd, dy.data(), n, C);
                    if (p.wd->requires_grad) gemm_tn(c.hid.data(), dy.data(), p.wd->grad.data(), n, H, C);
                    gemm_nt(dy.data(), p.wd->data.data(), dh.data(), n, H, C);
                    if (p.wg) {
                        dg.resize((size_t)n * H);
                        for (int i0 = 0; i0 < n * H; i0 += 256) {
                            int m = std::min(256, n * H - i0);
                            float s[256];
                            vsigmoid(s, &c.gate[i0], m);
                            for (int i = 0; i < m; i++) {
                                float gv = c.gate[i0 + i];
                                du[i0 + i] = dh[i0 + i] * gv * s[i];
                                dg[i0 + i] = dh[i0 + i] * c.up[i0 + i] * s[i] * (1.f + gv * (1.f - s[i]));
                            }
                        }
                    } else {
                        const float kk = 0.7978845608f;
                        for (int i0 = 0; i0 < n * H; i0 += 256) {
                            int m = std::min(256, n * H - i0);
                            float s[256];
                            const float* u = &c.up[i0];
                            for (int i = 0; i < m; i++) s[i] = -2.f * kk * (u[i] + 0.044715f * u[i] * u[i] * u[i]);
                            vexp(s, s, m);
                            for (int i = 0; i < m; i++) {
                                float sg = 1.f / (1.f + s[i]);
                                du[i0 + i] = dh[i0 + i] * (sg + 2.f * u[i] * sg * (1.f - sg) * kk * (1.f + 3.f * 0.044715f * u[i] * u[i]));
                            }
                        }
                    }
                    bool need_x = x->requires_grad;
                    if (need_x) dxs[e].assign((size_t)n * C, 0.f);
                    sum_rows_into(p.bu, du.data(), n, H);
                    if (p.wu->requires_grad) gemm_tn(c.xs.data(), du.data(), p.wu->grad.data(), n, C, H);
                    if (need_x) gemm_nt(du.data(), p.wu->data.data(), dxs[e].data(), n, C, H);
                    if (p.wg) {
                        sum_rows_into(p.bg, dg.data(), n, H);
                        if (p.wg->requires_grad) gemm_tn(c.xs.data(), dg.data(), p.wg->grad.data(), n, C, H);
                        if (need_x) gemm_nt(dg.data(), p.wg->data.data(), dxs[e].data(), n, C, H);
                    }
                }
            }, 1);
            if (x->requires_grad)  // several experts share a token: add them up one at a time
                for (int e = 0; e < E; e++)
                    for (size_t r = 0; r < dxs[e].size() / C; r++)
                        axpy1(&x->grad[(size_t)rt->tok[e][r] * C], &dxs[e][r * C], 1.f, C);
        };
    }
    return o;
}

}  // namespace mt
