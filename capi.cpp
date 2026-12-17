// C API over torchlet for ctypes.
// Build with: sh build.sh   (see build.sh for the flags)
#include <string>
#include <sstream>
#include "layers.hpp"
#include "ops2.hpp"
#include "flash.hpp"
#include "optim.hpp"
#include "extra.hpp"
#include "quant.hpp"
#include "moe.hpp"
#include "ops3.hpp"
using namespace mt;

typedef Tensor* H;
static thread_local std::string g_err;
static std::mt19937 g_rng(0);

#define TRY(expr) try { return expr; } catch (std::exception& e) { g_err = e.what(); return nullptr; }
#define TRYI(stmt) try { stmt; return 0; } catch (std::exception& e) { g_err = e.what(); return -1; }

static H wrap(Tensor t) { return new Tensor(std::move(t)); }
static std::vector<int> shp(const int* s, int nd) { return std::vector<int>(s, s + nd); }
static size_t numel_of(const std::vector<int>& s) { size_t n = 1; for (int x : s) n *= (size_t)x; return n; }

struct Opt { std::unique_ptr<opt::Base> o; };

extern "C" {

const char* mt_last_error() { return g_err.c_str(); }
void mt_manual_seed(unsigned s) { g_rng.seed(s); global_rng().seed(s); }
// random-number state (initial weights, noise, dropout) as text, so a resumed run continues the same stream
long mt_rng_state(char* out, long cap) {
    std::ostringstream a; a << g_rng << ' ' << global_rng();
    std::string t = a.str();
    if (out && (long)t.size() <= cap) std::memcpy(out, t.data(), t.size());
    return (long)t.size();
}
int mt_rng_set_state(const char* in, long n) {
    try {
        std::istringstream a(std::string(in, (size_t)n));
        std::mt19937 x, y;
        if (!(a >> x >> y)) { g_err = "bad rng state"; return -1; }
        g_rng = x; global_rng() = y;
        return 0;
    } catch (std::exception& e) { g_err = e.what(); return -1; }
}
void mt_set_num_threads(int n) { set_num_threads(n); }
int mt_get_num_threads() { return num_threads(); }
void mt_set_spin_us(int us) { spin_us().store(us < 0 ? 0 : us); }
int mt_get_spin_us() { return spin_us().load(); }
void mt_set_gemm_variant(int v) { gemm_variant() = v == 1 ? 1 : 0; }
int mt_get_gemm_variant() { return gemm_variant(); }
void mt_set_cache_mb(int mb) { set_cache_limit_mb(mb); }
void mt_release_cache() { release_cache(); }
long mt_cache_bytes() { return (long)BufCache::get().cached_bytes(); }
int mt_hardware_threads() { return (int)std::thread::hardware_concurrency(); }
const char* mt_version() { return "torchlet 0.7"; }

H mt_from_data(const float* d, const int* s, int nd, int rg) {
    TRY(wrap(from_ptr(d, shp(s, nd), rg != 0)))
}
H mt_zeros(const int* s, int nd, int rg) { TRY(wrap(make(shp(s, nd), rg != 0))) }
H mt_full(const int* s, int nd, float v, int rg) {
    try {
        auto t = make(shp(s, nd), rg != 0);
        std::fill(t->data.begin(), t->data.end(), v);
        return wrap(t);
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
H mt_randn(const int* s, int nd, float scale, int rg) {
    try {
        auto t = make(shp(s, nd), rg != 0);
        std::normal_distribution<float> nd_(0.f, scale);
        for (auto& v : t->data) v = nd_(g_rng);
        return wrap(t);
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
H mt_uniform(const int* s, int nd, float lo, float hi, int rg) {
    try {
        auto t = make(shp(s, nd), rg != 0);
        std::uniform_real_distribution<float> u(lo, hi);
        for (auto& v : t->data) v = u(g_rng);
        return wrap(t);
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
void mt_free(H h) { delete h; }
int mt_ndim(H h) { return (int)(*h)->shape.size(); }
void mt_shape(H h, int* out) { for (size_t i = 0; i < (*h)->shape.size(); i++) out[i] = (*h)->shape[i]; }
long mt_numel(H h) { return (long)(*h)->numel(); }
float* mt_data(H h) { return (*h)->data.data(); }
float* mt_grad(H h) { return (*h)->grad.empty() ? nullptr : (*h)->grad.data(); }
int mt_requires_grad(H h) { return (*h)->requires_grad ? 1 : 0; }
int mt_set_requires_grad(H h, int rg) {
    auto& t = *h;
    t->requires_grad = rg != 0;
    if (rg && t->grad.empty()) t->grad.assign(t->numel(), 0.f);
    return 0;
}
int mt_copy_in(H h, const float* src) { std::copy(src, src + (*h)->numel(), (*h)->data.begin()); return 0; }
int mt_zero_grad(H h) { std::fill((*h)->grad.begin(), (*h)->grad.end(), 0.f); return 0; }
H mt_detach(H h) { TRY(wrap(from_ptr((*h)->data.data(), (*h)->shape, false))) }

H mt_add(H a, H b) { TRY(wrap(add(*a, *b))) }
H mt_sub(H a, H b) { TRY(wrap(sub(*a, *b))) }
H mt_mul(H a, H b) { TRY(wrap(mul(*a, *b))) }
H mt_div(H a, H b) { TRY(wrap(div(*a, *b))) }
H mt_matmul(H a, H b) { TRY(wrap(matmul_nd(*a, *b))) }
H mt_neg(H a) { TRY(wrap(neg(*a))) }
H mt_exp(H a) { TRY(wrap(exp(*a))) }
H mt_log(H a) { TRY(wrap(log(*a))) }
H mt_tanh(H a) { TRY(wrap(tanh(*a))) }
H mt_relu(H a) { TRY(wrap(relu(*a))) }
H mt_sigmoid(H a) { TRY(wrap(sigmoid(*a))) }
H mt_sum(H a) { TRY(wrap(sum(*a))) }
H mt_mean(H a) { TRY(wrap(mean(*a))) }
H mt_dropout(H x, float p, int training) { TRY(wrap(dropout(*x, p, training != 0))) }
H mt_conv1d(H x, H w, H b, int stride, int pad) { TRY(wrap(conv1d(*x, *w, *b, stride, pad))) }
H mt_sum_dim(H a, int d) { TRY(wrap(sum_dim(*a, d))) }
H mt_mean_dim(H a, int d) { TRY(wrap(mean_dim(*a, d))) }
H mt_gelu(H a) { TRY(wrap(gelu(*a))) }
H mt_attention(H q, H k, H v, int B, int T, int H_) { TRY(wrap(flash_causal(*q, *k, *v, B, T, H_))) }
H mt_flash_attention(H q, H k, H v, int B, int H_, int Tq, int Tk, int causal, const int* lens, int nlens) {
    TRY(wrap(flash_attention(*q, *k, *v, B, H_, Tq, Tk, causal != 0, std::vector<int>(lens, lens + nlens))))
}
H mt_rmsnorm(H x, H g, float eps) { TRY(wrap(rmsnorm(*x, *g, eps))) }
H mt_silu(H a) { TRY(wrap(silu(*a))) }
H mt_swiglu(H a, H b) { TRY(wrap(swiglu(*a, *b))) }
H mt_matmul_nt(H x, H w) { TRY(wrap(matmul_nt(*x, *w))) }
H mt_rope(H x, int B, int T, int H_, int pos0, float base) { TRY(wrap(rope(*x, B, T, H_, pos0, base))) }

H mt_softmax(H a) { TRY(wrap(softmax(*a))) }
H mt_reshape(H a, const int* s, int nd) { TRY(wrap(reshape(*a, shp(s, nd)))) }
H mt_transpose_dims(H a, int d0, int d1) { TRY(wrap(transpose_dims(*a, d0, d1))) }
H mt_transpose(H a) { TRY(wrap(transpose(*a))) }
H mt_cross_entropy(H a, const int* t, int n, int ignore) { TRY(wrap(cross_entropy_ignore(*a, std::vector<int>(t, t + n), ignore))) }
H mt_embedding(H w, const int* ids, int n) {
    try {
        int V = (*w)->shape[0];
        for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= V) throw std::runtime_error("embedding: id out of range");
        return wrap(embedding(*w, std::vector<int>(ids, ids + n)));
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
H mt_layernorm(H x, H g, H b, float eps) { TRY(wrap(layernorm(*x, *g, *b, eps))) }
int mt_backward(H a) { TRYI(backward(*a)) }

static std::vector<Tensor> plist(H* ps, int n) {
    std::vector<Tensor> v;
    for (int i = 0; i < n; i++) v.push_back(*ps[i]);
    return v;
}

// optimizers: sgd, adam, adamw, lion, rmsprop, adagrad. Hyperparameters via mt_opt_set / mt_opt_get.
Opt* mt_opt_create(const char* name, H* ps, int n) {
    try { return new Opt{opt::create(name, plist(ps, n))}; }
    catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
int mt_opt_set(Opt* o, const char* key, double v) { return o->o->set(key, v) ? 0 : -1; }
int mt_opt_get(Opt* o, const char* key, double* v) { return o->o->get(key, *v) ? 0 : -1; }
void mt_opt_step(Opt* o) { o->o->step(); }
void mt_opt_zero_grad(Opt* o) { o->o->zero_grad(); }
void mt_opt_free(Opt* o) { delete o; }

// scales gradients so their global norm is at most max_norm; returns the norm before clipping
float mt_clip_grad_norm(H* ps, int n, float mx) {
    double s = 0;
    for (int i = 0; i < n; i++) for (float g : (*ps[i])->grad) s += (double)g * g;
    float norm = (float)std::sqrt(s);
    if (norm > mx) {
        float k = mx / (norm + 1e-6f);
        for (int i = 0; i < n; i++) for (auto& g : (*ps[i])->grad) g *= k;
    }
    return norm;
}

// v0.7 ops
void mt_set_grad_enabled(int on) { grad_enabled() = on != 0; }
int mt_get_grad_enabled() { return grad_enabled() ? 1 : 0; }
H mt_cat(H* xs, int n, int dim) { TRY(wrap(cat(plist(xs, n), dim))) }
H mt_index_select(H a, int dim, const int* ids, int n) { TRY(wrap(index_select(*a, dim, std::vector<int>(ids, ids + n)))) }
H mt_topk(H a, int k, int dim, int largest, int* out_idx) {
    try {
        std::vector<int> idx;
        auto o = topk(*a, k, dim, largest != 0, idx);
        std::copy(idx.begin(), idx.end(), out_idx);
        return wrap(o);
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
int mt_argmax(H a, int dim, int* out) {
    try {
        std::vector<int> r;
        argmax(*a, dim, r);
        std::copy(r.begin(), r.end(), out);
        return 0;
    } catch (std::exception& e) { g_err = e.what(); return -1; }
}

// sampling for generation: one token per row of a (B, V) logits tensor. u[b] is a uniform(0,1) number
// drawn by Python (so seeds stay reproducible). temperature <= 0 is greedy (first maximum wins).
int mt_sample(H a, float temperature, int top_k, float top_p, const float* u, int* out) {
    try {
        Impl& t = **a;
        if (t.shape.size() != 2) throw std::runtime_error("sample: logits must be (B, V)");
        int B = t.shape[0], V = t.shape[1];
        std::vector<float> w((size_t)V), tmp;
        std::vector<int> order;
        for (int b = 0; b < B; ++b) {
            const float* l = t.data.data() + (size_t)b * V;
            if (temperature <= 0.f) {
                int best = 0;
                for (int i = 1; i < V; ++i) if (l[i] > l[best]) best = i;
                out[b] = best;
                continue;
            }
            float inv = 1.f / temperature, mx = -3.4e38f;
            for (int i = 0; i < V; ++i) { w[i] = l[i] * inv; mx = std::max(mx, w[i]); }
            if (top_k > 0 && top_k < V) {
                tmp.assign(w.begin(), w.end());
                std::nth_element(tmp.begin(), tmp.begin() + (top_k - 1), tmp.end(), std::greater<float>());
                float cut = tmp[top_k - 1];
                for (int i = 0; i < V; ++i) if (w[i] < cut) w[i] = -3.4e38f;
            }
            double total = 0;
            for (int i = 0; i < V; ++i) { w[i] = w[i] <= -3.0e38f ? 0.f : std::exp(w[i] - mx); total += w[i]; }
            if (top_p > 0.f && top_p < 1.f) {
                order.clear();
                for (int i = 0; i < V; ++i) if (w[i] > 0.f) order.push_back(i);
                std::sort(order.begin(), order.end(), [&](int x, int y) { return w[x] > w[y] || (w[x] == w[y] && x < y); });
                double acc = 0; size_t keep = order.size();
                for (size_t j = 0; j < order.size(); ++j) { acc += w[order[j]] / total; if (acc >= top_p) { keep = j + 1; break; } }
                for (size_t j = keep; j < order.size(); ++j) w[order[j]] = 0.f;
                total = 0;
                for (int i = 0; i < V; ++i) total += w[i];
            }
            double r = (double)u[b] * total, acc = 0;
            int pick = -1;
            for (int i = 0; i < V; ++i) { if (w[i] <= 0.f) continue; acc += w[i]; pick = i; if (acc > r) break; }
            out[b] = pick < 0 ? 0 : pick;
        }
        return 0;
    } catch (std::exception& e) { g_err = e.what(); return -1; }
}
H mt_conv2d(H x, H w, H b, int stride, int pad) { TRY(wrap(conv2d(*x, *w, *b, stride, pad))) }
H mt_pool2d(H x, int k, int stride, int pad, int is_max) { TRY(wrap(pool2d(*x, k, stride, pad, is_max != 0))) }
H mt_batchnorm(H x, H g, H b, H rm, H rv, int training, float momentum, float eps) {
    TRY(wrap(batchnorm(*x, *g, *b, *rm, *rv, training != 0, momentum, eps)))
}

// optimizer state (moments + step counter) as one byte blob
long mt_opt_state_size(Opt* o) {
    long n = 0;
    for (auto& b : o->o->blobs()) n += (long)b.second;
    return n;
}
void mt_opt_state_get(Opt* o, char* out) {
    for (auto& b : o->o->blobs()) { if (b.second) std::memcpy(out, b.first, b.second); out += b.second; }
}
int mt_opt_state_set(Opt* o, const char* in, long n) {
    if (n != mt_opt_state_size(o)) { g_err = "optimizer state size mismatch"; return -1; }
    for (auto& b : o->o->blobs()) { if (b.second) std::memcpy(b.first, in, b.second); in += b.second; }
    return 0;
}

// Mixture of Experts
H mt_moe_weights(H logits, const int* chosen, const int* kept, int k, int sigmoid_mode) {
    try {
        size_t n = (size_t)(*logits)->shape.at(0) * k;
        return wrap(moe_weights(*logits, std::vector<int>(chosen, chosen + n), std::vector<int>(kept, kept + n), k, sigmoid_mode != 0));
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
H mt_logsumexp(H x) { TRY(wrap(logsumexp(*x))) }
H mt_moe_combine(H* ys, int E, H w, const int* ids, int C) {
    try {
        std::vector<Tensor> v;
        for (int e = 0; e < E; e++) v.push_back(ys[e] ? *ys[e] : Tensor());
        size_t n = (size_t)(*w)->shape.at(0) * (*w)->shape.at(1);
        return wrap(moe_combine(v, *w, std::vector<int>(ids, ids + n), C));
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
H mt_moe_ffn(H x, H w, const int* ids, H* p, int E) {
    try {
        auto get = [&](int i) { return p[i] ? *p[i] : Tensor(); };
        std::vector<ExpertW> ex(E);
        for (int e = 0; e < E; e++) ex[e] = {get(6 * e), get(6 * e + 1), get(6 * e + 2), get(6 * e + 3), get(6 * e + 4), get(6 * e + 5)};
        size_t n = (size_t)(*w)->shape.at(0) * (*w)->shape.at(1);
        return wrap(moe_ffn(*x, *w, std::vector<int>(ids, ids + n), ex));
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}

// quantized matrices (N outputs, K inputs)
typedef std::shared_ptr<QMat>* Q;
Q mt_q_create(H w, int kind, int group, int transpose_in) {
    try {
        const Tensor& t = *w;
        if (t->shape.size() != 2) throw std::runtime_error("quantize: need a 2D weight");
        int R = t->shape[0], C = t->shape[1];
        auto q = std::make_shared<QMat>();
        if (transpose_in) {
            std::vector<float> tr((size_t)R * C);
            for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) tr[(size_t)j * R + i] = t->data[(size_t)i * C + j];
            q->setup(C, R, kind, group);
            q->encode(tr.data());
        } else {
            q->setup(R, C, kind, group);
            q->encode(t->data.data());
        }
        return new std::shared_ptr<QMat>(q);
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}
void mt_q_free(Q q) { delete q; }
long mt_q_bytes(Q q) { return (long)(*q)->bytes(); }
void mt_q_export(Q q, char* out) {
    QMat& m = **q;
    std::memcpy(out, m.codes.data(), m.codes.size()); out += m.codes.size();
    if (!m.scale.empty()) std::memcpy(out, m.scale.data(), m.scale.size() * 4);
    out += m.scale.size() * 4;
    if (!m.off.empty()) std::memcpy(out, m.off.data(), m.off.size() * 4);
}
int mt_q_import(Q q, const char* in, long n) {
    QMat& m = **q;
    if (n != (long)m.bytes()) { g_err = "quantized weight size mismatch (different shape or format)"; return -1; }
    std::memcpy(m.codes.data(), in, m.codes.size()); in += m.codes.size();
    if (!m.scale.empty()) std::memcpy(m.scale.data(), in, m.scale.size() * 4);
    in += m.scale.size() * 4;
    if (!m.off.empty()) std::memcpy(m.off.data(), in, m.off.size() * 4);
    return 0;
}
H mt_q_linear(H x, Q q) { TRY(wrap(qlinear(*x, *q))) }
H mt_q_embed(Q q, const int* ids, int n) { TRY(wrap(qembed(*q, std::vector<int>(ids, ids + n)))) }
H mt_q_dense(Q q) {
    try {
        QMat& m = **q;
        auto o = make_raw({m.N, m.K}, false);
        for (int i = 0; i < m.N; i++) m.decode_row(i, o->data.data() + (size_t)i * m.K);
        return wrap(o);
    } catch (std::exception& e) { g_err = e.what(); return nullptr; }
}

// KV cache for generation
KVCache* mt_kv_new(int B, int maxT, int C) { try { return new KVCache(B, maxT, C); } catch (std::exception& e) { g_err = e.what(); return nullptr; } }
void mt_kv_free(KVCache* c) { delete c; }
void mt_kv_reset(KVCache* c) { c->len = 0; }
int mt_kv_len(KVCache* c) { return c->len; }
long mt_kv_bytes(KVCache* c) { return (long)c->bytes(); }
int mt_kv_append(KVCache* c, H k, H v, int n) { TRYI(kv_append(*c, *k, *v, n)) }
H mt_attention_cached(H q, KVCache* c, int H_, int n, const int* starts, int ns) {
    TRY(wrap(attention_cached(*q, *c, H_, n, std::vector<int>(starts, starts + ns))))
}


// ---- more tensor ops (ops3.hpp) ----
H mt_unary(H x, int op, float p1, float p2) { TRY(wrap(unary_op(*x, op, p1, p2))) }
H mt_binary(H a, H b, int op) { TRY(wrap(binary_op(*a, *b, op))) }
H mt_where(H c, H a, H b) { TRY(wrap(where(*c, *a, *b))) }
H mt_permute(H x, const int* dims, int n) { TRY(wrap(permute(*x, shp(dims, n)))) }
H mt_expand(H x, const int* s, int n) { TRY(wrap(expand(*x, shp(s, n)))) }
H mt_tri_mask(int n, int m, int diag, int upper) { TRY(wrap(tri_mask(n, m, diag, upper != 0))) }
H mt_gather(H x, int dim, H idx) { TRY(wrap(gather(*x, dim, *idx))) }
H mt_scatter(H x, int dim, H idx, H src, int add) { TRY(wrap(scatter(*x, dim, *idx, *src, add != 0))) }
H mt_extreme(H x, int dim, int is_max, int* arg) { TRY(wrap(reduce_extreme(*x, dim, is_max != 0, arg))) }
int mt_argsort(H x, int dim, int desc, int* out) { TRYI(argsort_dim(*x, dim, desc != 0, out)) }
H mt_cumsum(H x, int dim) { TRY(wrap(cumsum(*x, dim))) }
H mt_prod_dim(H x, int dim) { TRY(wrap(prod_dim(*x, dim))) }
H mt_log_softmax(H x) { TRY(wrap(log_softmax(*x))) }

}  // extern "C"
