#pragma once
// More tensor operations: element-wise math, comparisons, where, permute / expand, gather / scatter,
// max / min / sort, cumsum / prod, log_softmax, triangular masks. All of them support autograd where
// a gradient makes sense (comparisons, floor, round, sign give no gradient).
#include <numeric>
#include "tensor.hpp"

namespace mt {

struct NoGradGuard {
    bool old;
    NoGradGuard() : old(grad_enabled()) { grad_enabled() = false; }
    ~NoGradGuard() { grad_enabled() = old; }
};

// ---------------------------------------------------------------------------------------
// unary math with up to two parameters
// ---------------------------------------------------------------------------------------
enum UOp {
    U_SQRT, U_ABS, U_SIN, U_COS, U_SIGN, U_FLOOR, U_CEIL, U_ROUND, U_LOG1P, U_EXPM1, U_ERF, U_SOFTPLUS,
    U_LEAKY, U_ELU, U_CLAMP, U_POW, U_RSQRT, U_SQUARE, U_RECIP, U_MISH, U_TAN, U_ATAN, U_ISNAN, U_ISINF
};

// NaN / infinity tests on the bits: -ffast-math lets the compiler assume they never happen and fold x != x away
inline bool bits_isnan(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (u & 0x7fffffffu) > 0x7f800000u; }
inline bool bits_isinf(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (u & 0x7fffffffu) == 0x7f800000u; }

inline float softplus_f(float x) { return std::max(x, 0.f) + std::log1p(std::exp(-std::fabs(x))); }
inline float sigmoid_f(float x) { return x >= 0.f ? 1.f / (1.f + std::exp(-x)) : std::exp(x) / (1.f + std::exp(x)); }

inline Tensor unary_op(const Tensor& a, int op, float p1, float p2) {
    switch (op) {
        case U_ISNAN: return unary(a, [](float x) { return bits_isnan(x) ? 1.f : 0.f; }, [](float, float) { return 0.f; });
        case U_ISINF: return unary(a, [](float x) { return bits_isinf(x) ? 1.f : 0.f; }, [](float, float) { return 0.f; });
        case U_SQRT: return unary(a, [](float x) { return std::sqrt(x); }, [](float, float y) { return 0.5f / y; });
        case U_ABS: return unary(a, [](float x) { return std::fabs(x); }, [](float x, float) { return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f); });
        case U_SIN: return unary(a, [](float x) { return std::sin(x); }, [](float x, float) { return std::cos(x); });
        case U_COS: return unary(a, [](float x) { return std::cos(x); }, [](float x, float) { return -std::sin(x); });
        case U_TAN: return unary(a, [](float x) { return std::tan(x); }, [](float, float y) { return 1.f + y * y; });
        case U_ATAN: return unary(a, [](float x) { return std::atan(x); }, [](float x, float) { return 1.f / (1.f + x * x); });
        case U_SIGN: return unary(a, [](float x) { return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f); }, [](float, float) { return 0.f; });
        case U_FLOOR: return unary(a, [](float x) { return std::floor(x); }, [](float, float) { return 0.f; });
        case U_CEIL: return unary(a, [](float x) { return std::ceil(x); }, [](float, float) { return 0.f; });
        case U_ROUND: return unary(a, [](float x) { return std::nearbyint(x); }, [](float, float) { return 0.f; });
        case U_LOG1P: return unary(a, [](float x) { return std::log1p(x); }, [](float x, float) { return 1.f / (1.f + x); });
        case U_EXPM1: return unary(a, [](float x) { return std::expm1(x); }, [](float, float y) { return y + 1.f; });
        case U_ERF: return unary(a, [](float x) { return std::erf(x); },
                                 [](float x, float) { return 1.1283791671f * std::exp(-x * x); });
        case U_SOFTPLUS: return unary(a, [](float x) { return softplus_f(x); }, [](float x, float) { return sigmoid_f(x); });
        case U_LEAKY: return unary(a, [p1](float x) { return x > 0.f ? x : p1 * x; }, [p1](float x, float) { return x > 0.f ? 1.f : p1; });
        case U_ELU: return unary(a, [p1](float x) { return x > 0.f ? x : p1 * std::expm1(x); },
                                 [p1](float x, float y) { return x > 0.f ? 1.f : y + p1; });
        case U_CLAMP: return unary(a, [p1, p2](float x) { return std::min(std::max(x, p1), p2); },
                                   [p1, p2](float x, float) { return (x >= p1 && x <= p2) ? 1.f : 0.f; });
        case U_POW: return unary(a, [p1](float x) { return std::pow(x, p1); },
                                 [p1](float x, float) { return p1 == 0.f ? 0.f : p1 * std::pow(x, p1 - 1.f); });
        case U_RSQRT: return unary(a, [](float x) { return 1.f / std::sqrt(x); }, [](float, float y) { return -0.5f * y * y * y; });
        case U_SQUARE: return unary(a, [](float x) { return x * x; }, [](float x, float) { return 2.f * x; });
        case U_RECIP: return unary(a, [](float x) { return 1.f / x; }, [](float, float y) { return -y * y; });
        case U_MISH: return unary(a, [](float x) { return x * std::tanh(softplus_f(x)); },
                                  [](float x, float) {
                                      float t = std::tanh(softplus_f(x));
                                      return t + x * (1.f - t * t) * sigmoid_f(x);
                                  });
    }
    throw std::runtime_error("unknown unary op");
}

// ---------------------------------------------------------------------------------------
// binary ops with broadcasting: maximum, minimum, pow, comparisons (0/1 results, no gradient)
// ---------------------------------------------------------------------------------------
enum BOp { B_MAX, B_MIN, B_POW, B_LT, B_LE, B_GT, B_GE, B_EQ, B_NE, B_ATAN2 };

inline Tensor binary_op(const Tensor& a, const Tensor& b, int op) {
    switch (op) {
        case B_MAX:
            return binary(a, b, [](float x, float y) { return std::max(x, y); },
                          [](float x, float y, float g) { return x > y ? g : (x == y ? 0.5f * g : 0.f); },
                          [](float x, float y, float g) { return y > x ? g : (x == y ? 0.5f * g : 0.f); });
        case B_MIN:
            return binary(a, b, [](float x, float y) { return std::min(x, y); },
                          [](float x, float y, float g) { return x < y ? g : (x == y ? 0.5f * g : 0.f); },
                          [](float x, float y, float g) { return y < x ? g : (x == y ? 0.5f * g : 0.f); });
        case B_POW:
            return binary(a, b, [](float x, float y) { return std::pow(x, y); },
                          [](float x, float y, float g) { return y == 0.f ? 0.f : g * y * std::pow(x, y - 1.f); },
                          [](float x, float y, float g) { return (x == 0.f && y >= 0.f) ? 0.f : g * std::pow(x, y) * std::log(x); });
        case B_ATAN2:
            return binary(a, b, [](float y, float x) { return std::atan2(y, x); },
                          [](float y, float x, float g) { return g * x / (x * x + y * y); },
                          [](float y, float x, float g) { return -g * y / (x * x + y * y); });
    }
    NoGradGuard ng;
    auto none = [](float, float, float) { return 0.f; };
    switch (op) {
        case B_LT: return binary(a, b, [](float x, float y) { return x < y ? 1.f : 0.f; }, none, none);
        case B_LE: return binary(a, b, [](float x, float y) { return x <= y ? 1.f : 0.f; }, none, none);
        case B_GT: return binary(a, b, [](float x, float y) { return x > y ? 1.f : 0.f; }, none, none);
        case B_GE: return binary(a, b, [](float x, float y) { return x >= y ? 1.f : 0.f; }, none, none);
        case B_EQ: return binary(a, b, [](float x, float y) { return x == y ? 1.f : 0.f; }, none, none);
        case B_NE: return binary(a, b, [](float x, float y) { return x != y ? 1.f : 0.f; }, none, none);
    }
    throw std::runtime_error("unknown binary op");
}

// ---------------------------------------------------------------------------------------
// strided traversal helpers
// ---------------------------------------------------------------------------------------
// element strides of a tensor of shape s when broadcast to `out` (0 where it is expanded)
inline std::vector<size_t> bstrides(const std::vector<int>& s, const std::vector<int>& out) {
    size_t nd = out.size();
    std::vector<size_t> st(nd, 0);
    size_t acc = 1;
    for (int d = (int)nd - 1; d >= 0; d--) {
        int sd = d - (int)(nd - s.size());
        int sz = sd >= 0 ? s[sd] : 1;
        if (sz != 1 && sz != out[d]) throw std::runtime_error("cannot broadcast to this shape");
        st[d] = sz == 1 ? 0 : acc;
        acc *= (size_t)sz;
    }
    return st;
}

// visit every element of `shape` in row-major order, giving the offsets under up to three stride sets
template <class Body>
inline void walk3(const std::vector<int>& shape, const std::vector<size_t>* s0, const std::vector<size_t>* s1,
                  const std::vector<size_t>* s2, Body&& body) {
    size_t nd = shape.size(), n = 1;
    for (int s : shape) n *= (size_t)s;
    if (!n) return;
    std::vector<int> idx(nd, 0);
    size_t o0 = 0, o1 = 0, o2 = 0;
    for (size_t i = 0; i < n; i++) {
        body(i, o0, o1, o2);
        for (int d = (int)nd - 1; d >= 0; d--) {
            idx[d]++;
            if (s0) o0 += (*s0)[d];
            if (s1) o1 += (*s1)[d];
            if (s2) o2 += (*s2)[d];
            if (idx[d] < shape[d]) break;
            if (s0) o0 -= (*s0)[d] * (size_t)shape[d];
            if (s1) o1 -= (*s1)[d] * (size_t)shape[d];
            if (s2) o2 -= (*s2)[d] * (size_t)shape[d];
            idx[d] = 0;
        }
    }
}

// out[i] = x[offset(i)] with the given element strides per output dim (stride 0 repeats: expand; permuted
// strides: permute). Backward adds the gradient back to every source element it was read from.
inline Tensor strided_gather(const Tensor& x, const std::vector<int>& out_shape, const std::vector<size_t>& strides) {
    if (out_shape.size() != strides.size()) throw std::runtime_error("strided_gather: rank mismatch");
    auto o = out_like_raw(out_shape, {x});
    auto st = std::make_shared<std::vector<size_t>>(strides);
    auto sh = std::make_shared<std::vector<int>>(out_shape);
    {
        const float* X = x->data.data();
        float* Y = o->data.data();
        walk3(out_shape, st.get(), nullptr, nullptr, [&](size_t i, size_t ox, size_t, size_t) { Y[i] = X[ox]; });
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, st, sh]() {
            const float* G = op->grad.data();
            float* XG = x->grad.data();
            walk3(*sh, st.get(), nullptr, nullptr, [&](size_t i, size_t ox, size_t, size_t) { XG[ox] += G[i]; });
        };
    }
    return o;
}

inline Tensor permute(const Tensor& x, const std::vector<int>& dims) {
    size_t nd = x->shape.size();
    if (dims.size() != nd) throw std::runtime_error("permute: need one entry per dimension");
    std::vector<size_t> xs(nd, 1);
    for (int d = (int)nd - 2; d >= 0; d--) xs[d] = xs[d + 1] * (size_t)x->shape[d + 1];
    std::vector<int> shape(nd), seen(nd, 0);
    std::vector<size_t> st(nd);
    for (size_t i = 0; i < nd; i++) {
        int d = dims[i] < 0 ? dims[i] + (int)nd : dims[i];
        if (d < 0 || d >= (int)nd || seen[d]) throw std::runtime_error("permute: bad dimension list");
        seen[d] = 1;
        shape[i] = x->shape[d];
        st[i] = xs[d];
    }
    return strided_gather(x, shape, st);
}

inline Tensor expand(const Tensor& x, const std::vector<int>& shape) {
    if (shape.size() < x->shape.size()) throw std::runtime_error("expand: fewer dimensions than the tensor has");
    std::vector<int> target = shape;
    size_t off = shape.size() - x->shape.size();
    for (size_t d = 0; d < shape.size(); d++)
        if (target[d] == -1) {
            if (d < off) throw std::runtime_error("expand: -1 needs an existing dimension");
            target[d] = x->shape[d - off];
        }
    return strided_gather(x, target, bstrides(x->shape, target));
}

// ---------------------------------------------------------------------------------------
// where(cond, a, b) with broadcasting; cond is 0 / non-zero floats
// ---------------------------------------------------------------------------------------
inline Tensor where(const Tensor& cond, const Tensor& a, const Tensor& b) {
    auto shp = binfo(binfo(cond->shape, a->shape).shape, b->shape).shape;
    auto sc = std::make_shared<std::vector<size_t>>(bstrides(cond->shape, shp));
    auto sa = std::make_shared<std::vector<size_t>>(bstrides(a->shape, shp));
    auto sb = std::make_shared<std::vector<size_t>>(bstrides(b->shape, shp));
    auto o = out_like_raw(shp, {a, b});
    {
        const float *C = cond->data.data(), *A = a->data.data(), *B = b->data.data();
        float* Y = o->data.data();
        walk3(shp, sc.get(), sa.get(), sb.get(), [&](size_t i, size_t oc, size_t oa, size_t ob) { Y[i] = C[oc] != 0.f ? A[oa] : B[ob]; });
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        auto shape_p = std::make_shared<std::vector<int>>(shp);
        o->backward_fn = [cond, a, b, op, sc, sa, sb, shape_p]() {
            const float* C = cond->data.data();
            const float* G = op->grad.data();
            float* AG = a->requires_grad ? a->grad.data() : nullptr;
            float* BG = b->requires_grad ? b->grad.data() : nullptr;
            walk3(*shape_p, sc.get(), sa.get(), sb.get(), [&](size_t i, size_t oc, size_t oa, size_t ob) {
                if (C[oc] != 0.f) { if (AG) AG[oa] += G[i]; }
                else if (BG) BG[ob] += G[i];
            });
        };
    }
    return o;
}

// 1 where the (row, col) entry is kept: upper = j - i >= diag, lower = j - i <= diag
inline Tensor tri_mask(int n, int m, int diag, bool upper) {
    auto t = make_raw({n, m}, false);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++) t->data[(size_t)i * m + j] = (upper ? (j - i >= diag) : (j - i <= diag)) ? 1.f : 0.f;
    return t;
}

// ---------------------------------------------------------------------------------------
// gather / scatter along a dimension (index values are stored as floats holding integers)
// ---------------------------------------------------------------------------------------
struct IdxMap {
    std::vector<int> xoff, soff;  // x offset and (optional) src offset for every index element
};

inline std::shared_ptr<IdxMap> index_map(const std::vector<int>& ishape, const float* idx, const std::vector<int>& xshape,
                                         int dim, const std::vector<int>* sshape) {
    size_t nd = xshape.size();
    if (ishape.size() != nd) throw std::runtime_error("gather/scatter: index needs the same number of dimensions");
    if (dim < 0) dim += (int)nd;
    if (dim < 0 || dim >= (int)nd) throw std::runtime_error("gather/scatter: bad dim");
    for (size_t d = 0; d < nd; d++)
        if ((int)d != dim && ishape[d] > xshape[d]) throw std::runtime_error("gather/scatter: index is larger than the tensor");
    if (sshape) {
        if (sshape->size() != nd) throw std::runtime_error("scatter: src needs the same number of dimensions");
        for (size_t d = 0; d < nd; d++)
            if (ishape[d] > (*sshape)[d]) throw std::runtime_error("scatter: src is smaller than index");
    }
    std::vector<size_t> xs(nd, 1), ss(nd, 1);
    for (int d = (int)nd - 2; d >= 0; d--) {
        xs[d] = xs[d + 1] * (size_t)xshape[d + 1];
        if (sshape) ss[d] = ss[d + 1] * (size_t)(*sshape)[d + 1];
    }
    size_t n = 1;
    for (int s : ishape) n *= (size_t)s;
    auto m = std::make_shared<IdxMap>();
    m->xoff.resize(n);
    if (sshape) m->soff.resize(n);
    std::vector<int> pos(nd, 0);
    for (size_t i = 0; i < n; i++) {
        long k = std::lrintf(idx[i]);
        if (k < 0) k += xshape[dim];
        if (k < 0 || k >= xshape[dim]) throw std::runtime_error("gather/scatter: index out of range");
        size_t ox = 0, os = 0;
        for (size_t d = 0; d < nd; d++) {
            ox += (d == (size_t)dim ? (size_t)k : (size_t)pos[d]) * xs[d];
            if (sshape) os += (size_t)pos[d] * ss[d];
        }
        m->xoff[i] = (int)ox;
        if (sshape) m->soff[i] = (int)os;
        for (int d = (int)nd - 1; d >= 0; d--) {
            if (++pos[d] < ishape[d]) break;
            pos[d] = 0;
        }
    }
    return m;
}

inline Tensor gather(const Tensor& x, int dim, const Tensor& index) {
    auto m = index_map(index->shape, index->data.data(), x->shape, dim, nullptr);
    auto o = out_like_raw(index->shape, {x});
    const float* X = x->data.data();
    float* Y = o->data.data();
    for (size_t i = 0; i < m->xoff.size(); i++) Y[i] = X[m->xoff[i]];
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, m]() {
            for (size_t i = 0; i < m->xoff.size(); i++) x->grad[m->xoff[i]] += op->grad[i];
        };
    }
    return o;
}

// out = x with src values written (add = false) or added (add = true) at the index positions
inline Tensor scatter(const Tensor& x, int dim, const Tensor& index, const Tensor& src, bool add) {
    auto m = index_map(index->shape, index->data.data(), x->shape, dim, &src->shape);
    auto o = out_like_raw(x->shape, {x, src});
    std::memcpy(o->data.data(), x->data.data(), x->numel() * sizeof(float));
    float* Y = o->data.data();
    const float* S = src->data.data();
    for (size_t i = 0; i < m->xoff.size(); i++) {
        if (add) Y[m->xoff[i]] += S[m->soff[i]];
        else Y[m->xoff[i]] = S[m->soff[i]];
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, src, op, m, add]() {
            const float* G = op->grad.data();
            if (x->requires_grad) {
                if (add) for (size_t i = 0; i < x->numel(); i++) x->grad[i] += G[i];
                else {
                    std::vector<char> hit(x->numel(), 0);
                    for (size_t i = 0; i < m->xoff.size(); i++) hit[m->xoff[i]] = 1;
                    for (size_t i = 0; i < x->numel(); i++) if (!hit[i]) x->grad[i] += G[i];
                }
            }
            if (src->requires_grad)
                for (size_t i = 0; i < m->xoff.size(); i++) src->grad[m->soff[i]] += G[m->xoff[i]];
        };
    }
    return o;
}

// ---------------------------------------------------------------------------------------
// reductions along a dim: max / min (with indices), argsort, cumsum, prod, log_softmax
// ---------------------------------------------------------------------------------------
inline void dim_split(const std::vector<int>& shape, int& dim, int& outer, int& n, int& inner) {
    int nd = (int)shape.size();
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) throw std::runtime_error("bad dim");
    outer = 1; inner = 1; n = shape[dim];
    for (int d = 0; d < dim; d++) outer *= shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= shape[d];
}

// values keep the reduced dim with size 1; arg gets outer*inner indices (first occurrence wins)
inline Tensor reduce_extreme(const Tensor& x, int dim, bool is_max, int* arg) {
    int outer, n, inner;
    dim_split(x->shape, dim, outer, n, inner);
    if (n < 1) throw std::runtime_error("max/min over an empty dimension");
    auto shp = x->shape;
    shp[dim] = 1;
    auto o = out_like_raw(shp, {x});
    auto am = std::make_shared<std::vector<int>>((size_t)outer * inner);
    const float* X = x->data.data();
    for (int i = 0; i < outer; i++)
        for (int j = 0; j < inner; j++) {
            int best = 0;
            float bv = X[(size_t)i * n * inner + j];
            for (int k = 1; k < n; k++) {
                float v = X[((size_t)i * n + k) * inner + j];
                if (is_max ? v > bv : v < bv) { bv = v; best = k; }
            }
            o->data[(size_t)i * inner + j] = bv;
            (*am)[(size_t)i * inner + j] = best;
            if (arg) arg[(size_t)i * inner + j] = best;
        }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, am, outer, n, inner]() {
            for (int i = 0; i < outer; i++)
                for (int j = 0; j < inner; j++)
                    x->grad[((size_t)i * n + (*am)[(size_t)i * inner + j]) * inner + j] += op->grad[(size_t)i * inner + j];
        };
    }
    return o;
}

// out has numel entries: the position of each element in sorted order along dim, as indices along dim
inline void argsort_dim(const Tensor& x, int dim, bool desc, int* out) {
    int outer, n, inner;
    dim_split(x->shape, dim, outer, n, inner);
    std::vector<int> order(n);
    for (int i = 0; i < outer; i++)
        for (int j = 0; j < inner; j++) {
            const float* base = x->data.data() + (size_t)i * n * inner + j;
            std::iota(order.begin(), order.end(), 0);
            if (desc) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return base[(size_t)a * inner] > base[(size_t)b * inner]; });
            else std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return base[(size_t)a * inner] < base[(size_t)b * inner]; });
            for (int k = 0; k < n; k++) out[((size_t)i * n + k) * inner + j] = order[k];
        }
}

inline Tensor cumsum(const Tensor& x, int dim) {
    int outer, n, inner;
    dim_split(x->shape, dim, outer, n, inner);
    auto o = out_like_raw(x->shape, {x});
    const float* X = x->data.data();
    float* Y = o->data.data();
    for (int i = 0; i < outer; i++)
        for (int j = 0; j < inner; j++) {
            double s = 0;
            for (int k = 0; k < n; k++) {
                size_t p = ((size_t)i * n + k) * inner + j;
                s += X[p];
                Y[p] = (float)s;
            }
        }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, outer, n, inner]() {
            for (int i = 0; i < outer; i++)
                for (int j = 0; j < inner; j++) {
                    double s = 0;
                    for (int k = n - 1; k >= 0; k--) {
                        size_t p = ((size_t)i * n + k) * inner + j;
                        s += op->grad[p];
                        x->grad[p] += (float)s;
                    }
                }
        };
    }
    return o;
}

// product along dim (keeps the dim with size 1); exact gradient even when entries are zero
inline Tensor prod_dim(const Tensor& x, int dim) {
    int outer, n, inner;
    dim_split(x->shape, dim, outer, n, inner);
    auto shp = x->shape;
    shp[dim] = 1;
    auto o = out_like_raw(shp, {x});
    const float* X = x->data.data();
    for (int i = 0; i < outer; i++)
        for (int j = 0; j < inner; j++) {
            double p = 1;
            for (int k = 0; k < n; k++) p *= X[((size_t)i * n + k) * inner + j];
            o->data[(size_t)i * inner + j] = (float)p;
        }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [x, op, outer, n, inner]() {
            std::vector<double> suf(n + 1);
            for (int i = 0; i < outer; i++)
                for (int j = 0; j < inner; j++) {
                    suf[n] = 1;
                    for (int k = n - 1; k >= 0; k--) suf[k] = suf[k + 1] * x->data[((size_t)i * n + k) * inner + j];
                    double pre = 1;
                    float g = op->grad[(size_t)i * inner + j];
                    for (int k = 0; k < n; k++) {
                        size_t p = ((size_t)i * n + k) * inner + j;
                        x->grad[p] += (float)(g * pre * suf[k + 1]);
                        pre *= x->data[p];
                    }
                }
        };
    }
    return o;
}

// log(softmax(x)) over the last dim, computed without ever forming a tiny probability
inline Tensor log_softmax(const Tensor& a) {
    int n = a->shape.back();
    int rows = (int)(a->numel() / n);
    auto o = out_like_raw(a->shape, {a});
    {
        const float* X = a->data.data();
        float* Y = o->data.data();
        parallel_for(rows, (long)rows * n * EXP_COST, [&](int r0, int r1) {
            MT_NO_REASSOC  // -ffast-math would turn (x - mx) - ls into x - (mx + ls) and lose digits for large logits
            std::vector<float> tmp(n);
            for (int r = r0; r < r1; r++) {
                const float* x = X + (size_t)r * n;
                float* y = Y + (size_t)r * n;
                float mx = *std::max_element(x, x + n), s = 0.f;
                for (int i = 0; i < n; i++) tmp[i] = x[i] - mx;
                for (int i = 0; i < n; i++) y[i] = tmp[i];
                vexp(tmp.data(), tmp.data(), n);
                for (int i = 0; i < n; i++) s += tmp[i];
                float ls = std::log(s);
                for (int i = 0; i < n; i++) y[i] -= ls;
            }
        }, 4);
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, n, rows]() {
            parallel_for(rows, (long)rows * n * EXP_COST, [&](int r0, int r1) {
                std::vector<float> tmp(n);
                for (int r = r0; r < r1; r++) {
                    const float* y = &op->data[(size_t)r * n];
                    const float* g = &op->grad[(size_t)r * n];
                    float* ag = &a->grad[(size_t)r * n];
                    float sg = 0.f;
                    for (int i = 0; i < n; i++) sg += g[i];
                    vexp(tmp.data(), y, n);
                    for (int i = 0; i < n; i++) ag[i] += g[i] - tmp[i] * sg;
                }
            }, 4);
        };
    }
    return o;
}

}  // namespace mt
