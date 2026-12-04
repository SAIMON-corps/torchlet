// C API over torchlet for ctypes.
// Build with: sh build.sh   (see build.sh for the flags)
#include <string>
#include "layers.hpp"
#include "ops2.hpp"
#include "flash.hpp"
#include "optim.hpp"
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
void mt_set_num_threads(int n) { set_num_threads(n); }
int mt_get_num_threads() { return num_threads(); }
void mt_set_gemm_variant(int v) { gemm_variant() = v == 1 ? 1 : 0; }
int mt_get_gemm_variant() { return gemm_variant(); }
void mt_set_cache_mb(int mb) { set_cache_limit_mb(mb); }
void mt_release_cache() { release_cache(); }
long mt_cache_bytes() { return (long)BufCache::get().cached_bytes(); }
int mt_hardware_threads() { return (int)std::thread::hardware_concurrency(); }
const char* mt_version() { return "torchlet 0.6"; }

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

// KV cache for generation
KVCache* mt_kv_new(int B, int maxT, int C) { try { return new KVCache(B, maxT, C); } catch (std::exception& e) { g_err = e.what(); return nullptr; } }
void mt_kv_free(KVCache* c) { delete c; }
void mt_kv_reset(KVCache* c) { c->len = 0; }
int mt_kv_len(KVCache* c) { return c->len; }
int mt_kv_append(KVCache* c, H k, H v, int n) { TRYI(kv_append(*c, *k, *v, n)) }
H mt_attention_cached(H q, KVCache* c, int H_, int n) { TRY(wrap(attention_cached(*q, *c, H_, n))) }

}  // extern "C"
