#pragma once
#include <vector>
#include <memory>
#include <functional>
#include <unordered_set>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include "kernels.hpp"
#include "alloc.hpp"

namespace mt {

struct Impl;
using Tensor = std::shared_ptr<Impl>;

struct Impl {
    FVec data, grad;
    std::vector<int> shape;
    bool requires_grad = false;
    std::vector<Tensor> parents;
    std::function<void()> backward_fn;
    size_t numel() const { return data.size(); }
};

// no_grad support: while false, op results do not record a graph
inline bool& grad_enabled() { static thread_local bool v = true; return v; }

// leaf tensor; parameters (rg=true) get their gradient buffer up front
inline Tensor make(const std::vector<int>& shape, bool rg = false) {
    auto t = std::make_shared<Impl>();
    size_t n = 1;
    for (int s : shape) n *= (size_t)s;
    t->shape = shape;
    t->data.assign(n, 0.f);
    t->requires_grad = rg;
    if (rg) t->grad.assign(n, 0.f);
    return t;
}

// like make(), but the data buffer is left uninitialized (only for results that are fully overwritten)
inline Tensor make_raw(const std::vector<int>& shape, bool rg = false) {
    auto t = std::make_shared<Impl>();
    size_t n = 1;
    for (int s : shape) n *= (size_t)s;
    t->shape = shape;
    t->data.resize(n);
    t->requires_grad = rg;
    if (rg) t->grad.assign(n, 0.f);
    return t;
}

inline Tensor from_ptr(const float* d, const std::vector<int>& shape, bool rg = false) {
    auto t = make_raw(shape, rg);
    if (t->data.size()) std::memcpy(t->data.data(), d, t->data.size() * sizeof(float));
    return t;
}

inline Tensor from_vec(const std::vector<float>& v, const std::vector<int>& shape, bool rg = false) {
    size_t n = 1;
    for (int s : shape) n *= (size_t)s;
    if (v.size() != n) throw std::runtime_error("size mismatch");
    return from_ptr(v.data(), shape, rg);
}

// op result: its gradient buffer is allocated lazily during backward and freed right after use
inline Tensor out_like(const std::vector<int>& shape, std::initializer_list<Tensor> ps) {
    bool rg = false;
    for (auto& p : ps) rg = rg || p->requires_grad;
    auto o = make(shape, false);
    if (rg && grad_enabled()) {
        o->requires_grad = true;
        o->parents.assign(ps.begin(), ps.end());
    }
    return o;
}

// same as out_like, but the result buffer is NOT zeroed: use only when every element is written
inline Tensor out_like_raw(const std::vector<int>& shape, std::initializer_list<Tensor> ps) {
    bool rg = false;
    for (auto& p : ps) rg = rg || p->requires_grad;
    auto o = make_raw(shape, false);
    if (rg && grad_enabled()) {
        o->requires_grad = true;
        o->parents.assign(ps.begin(), ps.end());
    }
    return o;
}

inline void zero_grad(const Tensor& t) { std::fill(t->grad.begin(), t->grad.end(), 0.f); }

// ---------- broadcasting binary ops (no index maps; fast paths for the common cases) ----------
struct BInfo {
    enum Kind { Same, ScalarB, ScalarA, RowB, RowA, General } kind = General;
    std::vector<int> shape;
    size_t n = 0, inner = 0;
    std::vector<size_t> sa, sb;  // General: element strides, 0 on broadcast dims
};

inline BInfo binfo(const std::vector<int>& sa, const std::vector<int>& sb) {
    BInfo bi;
    size_t nd = std::max(sa.size(), sb.size());
    std::vector<int> pa(nd, 1), pb(nd, 1);
    std::copy(sa.begin(), sa.end(), pa.begin() + (nd - sa.size()));
    std::copy(sb.begin(), sb.end(), pb.begin() + (nd - sb.size()));
    bi.shape.resize(nd);
    for (size_t d = 0; d < nd; d++) {
        if (pa[d] != pb[d] && pa[d] != 1 && pb[d] != 1) throw std::runtime_error("broadcast: incompatible shapes");
        bi.shape[d] = std::max(pa[d], pb[d]);
    }
    bi.n = 1;
    for (int s : bi.shape) bi.n *= (size_t)s;
    size_t na = 1, nb = 1;
    for (int s : sa) na *= (size_t)s;
    for (int s : sb) nb *= (size_t)s;
    // trailing-dims match: operand (after padding) is 1 on leading dims, equal to the output on the rest
    auto row_like = [&](const std::vector<int>& p, size_t cnt) {
        size_t d = 0;
        while (d < nd && p[d] == 1 && bi.shape[d] != 1) d++;
        for (size_t e = d; e < nd; e++) if (p[e] != bi.shape[e]) return false;
        return cnt > 1;
    };
    if (sa == sb) bi.kind = BInfo::Same;
    else if (nb == 1 && na == bi.n) bi.kind = BInfo::ScalarB;
    else if (na == 1 && nb == bi.n) bi.kind = BInfo::ScalarA;
    else if (na == bi.n && row_like(pb, nb)) { bi.kind = BInfo::RowB; bi.inner = nb; }
    else if (nb == bi.n && row_like(pa, na)) { bi.kind = BInfo::RowA; bi.inner = na; }
    if (bi.kind == BInfo::General) {
        bi.sa.assign(nd, 0);
        bi.sb.assign(nd, 0);
        size_t xa = 1, xb = 1;
        for (int d = (int)nd - 1; d >= 0; d--) {
            bi.sa[d] = pa[d] == 1 ? 0 : xa;
            bi.sb[d] = pb[d] == 1 ? 0 : xb;
            xa *= (size_t)pa[d];
            xb *= (size_t)pb[d];
        }
    }
    return bi;
}

// body(i, ia, ib): output index and the two operand indices
template <class Body>
inline void bcast_loop(const BInfo& bi, Body&& body) {
    size_t n = bi.n;
    switch (bi.kind) {
        case BInfo::Same:
            parallel_for((int)n, (long)n * 4, [&](int b, int e) {
                for (int i = b; i < e; i++) body((size_t)i, (size_t)i, (size_t)i);
            }, 4096);
            break;
        case BInfo::ScalarB:
            for (size_t i = 0; i < n; i++) body(i, i, 0);
            break;
        case BInfo::ScalarA:
            for (size_t i = 0; i < n; i++) body(i, 0, i);
            break;
        case BInfo::RowB: {
            size_t rows = n / bi.inner;
            for (size_t r = 0; r < rows; r++)
                for (size_t c = 0; c < bi.inner; c++) body(r * bi.inner + c, r * bi.inner + c, c);
            break;
        }
        case BInfo::RowA: {
            size_t rows = n / bi.inner;
            for (size_t r = 0; r < rows; r++)
                for (size_t c = 0; c < bi.inner; c++) body(r * bi.inner + c, c, r * bi.inner + c);
            break;
        }
        default: {
            size_t nd = bi.shape.size(), ia = 0, ib = 0;
            std::vector<int> idx(nd, 0);
            for (size_t i = 0; i < n; i++) {
                body(i, ia, ib);
                for (int d = (int)nd - 1; d >= 0; d--) {
                    idx[d]++;
                    ia += bi.sa[d];
                    ib += bi.sb[d];
                    if (idx[d] < bi.shape[d]) break;
                    ia -= bi.sa[d] * (size_t)bi.shape[d];
                    ib -= bi.sb[d] * (size_t)bi.shape[d];
                    idx[d] = 0;
                }
            }
        }
    }
}

template <class F, class DA, class DB>
inline Tensor binary(const Tensor& a, const Tensor& b, F f, DA da, DB db) {
    auto bi = std::make_shared<BInfo>(binfo(a->shape, b->shape));
    auto o = out_like_raw(bi->shape, {a, b});
    {
        const float* ad = a->data.data();
        const float* bd = b->data.data();
        float* od = o->data.data();
        bcast_loop(*bi, [&](size_t i, size_t ia, size_t ib) { od[i] = f(ad[ia], bd[ib]); });
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, b, op, bi, da, db]() {
            const float* ad = a->data.data();
            const float* bd = b->data.data();
            const float* gd = op->grad.data();
            float* ag = a->requires_grad ? a->grad.data() : nullptr;
            float* bg = b->requires_grad ? b->grad.data() : nullptr;
            bcast_loop(*bi, [&](size_t i, size_t ia, size_t ib) {
                float x = ad[ia], y = bd[ib], g = gd[i];
                if (ag) ag[ia] += da(x, y, g);
                if (bg) bg[ib] += db(x, y, g);
            });
        };
    }
    return o;
}

inline Tensor add(const Tensor& a, const Tensor& b) {
    return binary(a, b, [](float x, float y) { return x + y; },
                  [](float, float, float g) { return g; }, [](float, float, float g) { return g; });
}
inline Tensor sub(const Tensor& a, const Tensor& b) {
    return binary(a, b, [](float x, float y) { return x - y; },
                  [](float, float, float g) { return g; }, [](float, float, float g) { return -g; });
}
inline Tensor mul(const Tensor& a, const Tensor& b) {
    return binary(a, b, [](float x, float y) { return x * y; },
                  [](float, float y, float g) { return g * y; }, [](float x, float, float g) { return g * x; });
}
inline Tensor div(const Tensor& a, const Tensor& b) {
    return binary(a, b, [](float x, float y) { return x / y; },
                  [](float, float y, float g) { return g / y; },
                  [](float x, float y, float g) { return -g * x / (y * y); });
}

// ---------- unary ops: f(x), df(x,y) where y=f(x); threaded for large tensors ----------
template <class F, class DF>
inline Tensor unary(const Tensor& a, F f, DF df) {
    auto o = out_like_raw(a->shape, {a});
    int n = (int)o->numel();
    {
        const float* x = a->data.data();
        float* y = o->data.data();
        parallel_for(n, (long)n * 4, [&](int b, int e) { for (int i = b; i < e; i++) y[i] = f(x[i]); }, 4096);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, df, n]() {
            const float* x = a->data.data();
            const float* y = op->data.data();
            const float* g = op->grad.data();
            float* ag = a->grad.data();
            parallel_for(n, (long)n * 4, [&](int b, int e) {
                for (int i = b; i < e; i++) ag[i] += g[i] * df(x[i], y[i]);
            }, 4096);
        };
    }
    return o;
}

// unary ops built on exp: forward(x, y, n) and backward(x, grad_out, grad_in, n) work on blocks of <= 256
template <class Fwd, class Bwd>
inline Tensor exp_unary(const Tensor& a, Fwd fwd, Bwd bwd) {
    auto o = out_like_raw(a->shape, {a});
    int n = (int)o->numel();
    {
        const float* x = a->data.data();
        float* y = o->data.data();
        parallel_for(n, (long)n * EXP_COST, [&](int b, int e) {
            for (int i = b; i < e; i += 256) fwd(x + i, y + i, std::min(256, e - i));
        }, 256);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, bwd, n]() {
            const float* x = a->data.data();
            const float* g = op->grad.data();
            float* ag = a->grad.data();
            parallel_for(n, (long)n * EXP_COST, [&](int b, int e) {
                for (int i = b; i < e; i += 256) bwd(x + i, g + i, ag + i, std::min(256, e - i));
            }, 256);
        };
    }
    return o;
}
inline void vsigmoid(float* s, const float* x, int n) {
    for (int i = 0; i < n; i++) s[i] = -x[i];
    vexp(s, s, n);
    for (int i = 0; i < n; i++) s[i] = 1.f / (1.f + s[i]);
}

inline Tensor neg(const Tensor& a)  { return unary(a, [](float x) { return -x; }, [](float, float) { return -1.f; }); }
inline Tensor exp(const Tensor& a)  { return unary(a, [](float x) { return std::exp(x); }, [](float, float y) { return y; }); }
inline Tensor log(const Tensor& a)  { return unary(a, [](float x) { return std::log(x); }, [](float x, float) { return 1.f / x; }); }
inline Tensor tanh(const Tensor& a) { return unary(a, [](float x) { return std::tanh(x); }, [](float, float y) { return 1.f - y * y; }); }
inline Tensor relu(const Tensor& a) { return unary(a, [](float x) { return x > 0.f ? x : 0.f; }, [](float x, float) { return x > 0.f ? 1.f : 0.f; }); }
inline Tensor sigmoid(const Tensor& a) {
    return exp_unary(a, [](const float* x, float* y, int n) { vsigmoid(y, x, n); },
        [](const float* x, const float* g, float* d, int n) {
            float s[256];
            vsigmoid(s, x, n);
            for (int i = 0; i < n; i++) d[i] += g[i] * s[i] * (1.f - s[i]);
        });
}

// ---------- reductions ----------
inline Tensor sum(const Tensor& a) {
    auto o = out_like({1}, {a});
    double s = 0.0;  // double accumulator: no precision loss on big tensors
    for (float v : a->data) s += v;
    o->data[0] = (float)s;
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op]() { for (size_t i = 0; i < a->numel(); i++) a->grad[i] += op->grad[0]; };
    }
    return o;
}

inline Tensor mean(const Tensor& a) {
    return mul(sum(a), from_vec({1.f / (float)a->numel()}, {1}));
}

inline Tensor sum_dim(const Tensor& a, int dim) {
    int nd = (int)a->shape.size();
    if (dim < 0) dim += nd;
    int outer = 1, n = a->shape[dim], inner = 1;
    for (int d = 0; d < dim; d++) outer *= a->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= a->shape[d];
    auto shp = a->shape;
    shp[dim] = 1;
    auto o = out_like(shp, {a});
    for (int i = 0; i < outer; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < inner; j++) o->data[i * inner + j] += a->data[(i * n + k) * inner + j];
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, outer, n, inner]() {
            for (int i = 0; i < outer; i++)
                for (int k = 0; k < n; k++)
                    for (int j = 0; j < inner; j++) a->grad[(i * n + k) * inner + j] += op->grad[i * inner + j];
        };
    }
    return o;
}

inline Tensor mean_dim(const Tensor& a, int dim) {
    int d = dim < 0 ? dim + (int)a->shape.size() : dim;
    return mul(sum_dim(a, dim), from_vec({1.f / (float)a->shape[d]}, {1}));
}

// softmax over the last dim
inline Tensor softmax(const Tensor& a) {
    int n = a->shape.back();
    int rows = (int)(a->numel() / n);
    auto o = out_like_raw(a->shape, {a});
    {
        const float* X = a->data.data();
        float* Y = o->data.data();
        parallel_for(rows, (long)rows * n * EXP_COST, [&](int r0, int r1) {
            for (int r = r0; r < r1; r++) {
                const float* x = X + (size_t)r * n;
                float* y = Y + (size_t)r * n;
                float mx = *std::max_element(x, x + n), s = 0.f;
                for (int i = 0; i < n; i++) y[i] = x[i] - mx;
                vexp(y, y, n);
                for (int i = 0; i < n; i++) s += y[i];
                float inv = 1.f / s;
                for (int i = 0; i < n; i++) y[i] *= inv;
            }
        }, 8);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, n, rows]() {
            for (int r = 0; r < rows; r++) {
                const float* y = &op->data[(size_t)r * n];
                const float* g = &op->grad[(size_t)r * n];
                float* ag = &a->grad[(size_t)r * n];
                float dt = 0.f;
                for (int i = 0; i < n; i++) dt += g[i] * y[i];
                for (int i = 0; i < n; i++) ag[i] += y[i] * (g[i] - dt);
            }
        };
    }
    return o;
}

// ---------- shape ops ----------
inline Tensor reshape(const Tensor& a, const std::vector<int>& shape) {
    auto o = out_like(shape, {a});
    if (o->numel() != a->numel()) throw std::runtime_error("reshape: numel mismatch");
    o->data = a->data;
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op]() { for (size_t i = 0; i < a->numel(); i++) a->grad[i] += op->grad[i]; };
    }
    return o;
}

inline Tensor transpose(const Tensor& a) {  // 2D
    if (a->shape.size() != 2) throw std::runtime_error("transpose: need 2D");
    int R = a->shape[0], C = a->shape[1];
    auto o = out_like({C, R}, {a});
    for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) o->data[j * R + i] = a->data[i * C + j];
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, R, C]() {
            for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) a->grad[i * C + j] += op->grad[j * R + i];
        };
    }
    return o;
}

// ---------- matmul: (M,K) x (K,N) ----------
inline Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a->shape.size() != 2 || b->shape.size() != 2 || a->shape[1] != b->shape[0])
        throw std::runtime_error("matmul: bad shapes");
    int M = a->shape[0], K = a->shape[1], N = b->shape[1];
    auto o = out_like({M, N}, {a, b});
    gemm_nn(a->data.data(), b->data.data(), o->data.data(), M, K, N);
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, b, op, M, K, N]() {
            if (a->requires_grad) gemm_nt(op->grad.data(), b->data.data(), a->grad.data(), M, K, N);
            if (b->requires_grad) gemm_tn(a->data.data(), op->grad.data(), b->grad.data(), M, K, N);
        };
    }
    return o;
}

// ---------- backward ----------
// Walks the graph in reverse order. Gradient buffers of intermediate tensors are allocated just
// before they are needed and freed as soon as they are used; each node's closure (which keeps
// its input activations alive) is released right after its backward step, so peak memory
// shrinks as backward proceeds.
inline void backward(const Tensor& root) {
    std::vector<Tensor> order;
    std::unordered_set<Impl*> seen;
    std::vector<std::pair<Tensor, size_t>> st;
    st.push_back({root, 0});
    seen.insert(root.get());
    while (!st.empty()) {
        Tensor n = st.back().first;
        size_t i = st.back().second;
        if (i < n->parents.size()) {
            st.back().second++;
            Tensor p = n->parents[i];
            if (seen.insert(p.get()).second) st.push_back({p, 0});
        } else {
            order.push_back(n);
            st.pop_back();
        }
    }
    if (root->grad.size() != root->numel()) root->grad.assign(root->numel(), 0.f);
    std::fill(root->grad.begin(), root->grad.end(), 1.f);
    Impl* r = root.get();
    for (size_t k = order.size(); k-- > 0;) {
        Impl* n = order[k].get();
        if (n->backward_fn) {
            for (auto& p : n->parents)
                if (p->requires_grad && p->grad.size() != p->numel()) p->grad.assign(p->numel(), 0.f);
            n->backward_fn();
            n->backward_fn = nullptr;
            n->parents.clear();
            if (n != r) FVec().swap(n->grad);
        }
        order[k].reset();
    }
}

}  // namespace mt
