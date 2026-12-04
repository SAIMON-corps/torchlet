#include <cstdio>
#include <cstdlib>
#include <array>
#include <functional>
#include "layers.hpp"
#include "batched.hpp"
using namespace mt;

static bool ok_all = true;
static void check(const char* name, bool ok) { printf("%-46s %s\n", name, ok ? "PASS" : "FAIL"); ok_all &= ok; }

static float maxerr_grad(std::function<float()> f, std::vector<Tensor> xs, float eps = 1e-2f) {
    float me = 0;
    for (auto& X : xs)
        for (size_t i = 0; i < X->numel(); i++) {
            float o = X->data[i];
            X->data[i] = o + eps; float fp = f();
            X->data[i] = o - eps; float fm = f();
            X->data[i] = o;
            me = std::max(me, std::fabs((fp - fm) / (2 * eps) - X->grad[i]));
        }
    return me;
}

int main() {
    srand(11);
    auto rnd = [](int n) { std::vector<float> v(n); for (auto& q : v) q = (rand() % 2000 - 1000) / 1000.f; return v; };

    // 1. fast_exp accuracy vs double
    double worst = 0;
    for (double x = -87.0; x < 88.0; x += 0.0137) {
        float y = fast_exp((float)x);
        double ref = std::exp((double)(float)x);
        worst = std::max(worst, std::fabs(y - ref) / ref);
    }
    printf("fast_exp worst relative error: %.3g (float eps = 1.19e-07)\n", worst);
    check("fast_exp accurate to ~1 ulp", worst < 3e-7);
    check("fast_exp(-200)==0, no overflow at +200", fast_exp(-200.f) == 0.f && std::isfinite(fast_exp(200.f)));

    // 2. every broadcast kind: forward values + gradients
    struct Case { const char* name; std::vector<int> sa, sb; };
    std::vector<Case> cases = {
        {"same shape", {3, 4}, {3, 4}}, {"scalar B", {3, 4}, {1}}, {"scalar A", {1}, {3, 4}},
        {"row B (1,4)", {3, 4}, {1, 4}}, {"row A (4)", {4}, {3, 4}}, {"column B (3,1)", {3, 4}, {3, 1}},
        {"outer (3,1)+(1,4)", {3, 1}, {1, 4}}, {"3D row B", {2, 3, 4}, {4}}, {"3D middle (2,1,4)", {2, 3, 4}, {2, 1, 4}}};
    for (auto& c : cases) {
        size_t na = 1, nb = 1;
        for (int s : c.sa) na *= s;
        for (int s : c.sb) nb *= s;
        auto a = from_vec(rnd((int)na), c.sa, true), b = from_vec(rnd((int)nb), c.sb, true);
        auto cc = [&]() { return sum(mul(div(add(a, b), add(mul(b, b), from_vec({2.f}, {1}))), sub(a, b)))->data[0]; };
        // reference forward via explicit index math
        auto o = add(a, b);
        size_t nd = std::max(c.sa.size(), c.sb.size());
        std::vector<int> pa(nd, 1), pb(nd, 1), os(nd);
        std::copy(c.sa.begin(), c.sa.end(), pa.begin() + (nd - c.sa.size()));
        std::copy(c.sb.begin(), c.sb.end(), pb.begin() + (nd - c.sb.size()));
        size_t n = 1;
        for (size_t d = 0; d < nd; d++) { os[d] = std::max(pa[d], pb[d]); n *= os[d]; }
        bool fwd = o->numel() == n;
        for (size_t i = 0; i < n && fwd; i++) {
            size_t rem = i, ia = 0, ib = 0, sa_ = 1, sb_ = 1;
            for (int d = (int)nd - 1; d >= 0; d--) {
                size_t id = rem % os[d]; rem /= os[d];
                ia += (pa[d] == 1 ? 0 : id) * sa_; sa_ *= pa[d];
                ib += (pb[d] == 1 ? 0 : id) * sb_; sb_ *= pb[d];
            }
            fwd = std::fabs(o->data[i] - (a->data[ia] + b->data[ib])) < 1e-6f;
        }
        auto loss = sum(mul(div(add(a, b), add(mul(b, b), from_vec({2.f}, {1}))), sub(a, b)));
        backward(loss);
        float me = maxerr_grad(cc, {a, b});
        char nm[80]; snprintf(nm, sizeof nm, "broadcast %-22s fwd+grad(%.5f)", c.name, me);
        check(nm, fwd && me < 2e-2f);
    }

    // 3. big elementwise ops are threaded and still exact
    for (int T : {1, 4}) {
        set_num_threads(T);
        int n = 300000;
        auto a = from_vec(rnd(n), {n}, true), b = from_vec(rnd(n), {n}, true);
        auto o = add(mul(a, b), relu(a));
        bool ok = true;
        for (int i = 0; i < n && ok; i += 997) ok = std::fabs(o->data[i] - (a->data[i] * b->data[i] + std::max(0.f, a->data[i]))) < 1e-6f;
        backward(sum(o));
        for (int i = 0; i < n && ok; i += 997) ok = std::fabs(a->grad[i] - (b->data[i] + (a->data[i] > 0 ? 1.f : 0.f))) < 1e-5f;
        char nm[64]; snprintf(nm, sizeof nm, "elementwise 300k elems, %d thread(s)", T);
        check(nm, ok);
    }

    // 4. gemm against naive across odd sizes, all three products, both kernels, 1 and 4 threads
    for (int var : {0, 1}) for (int T : {1, 4}) {
        gemm_variant() = var;
        set_num_threads(T);
        bool ok = true;
        for (auto sz : std::vector<std::array<int, 3>>{{1, 1, 1}, {3, 5, 7}, {4, 8, 8}, {37, 53, 29}, {130, 131, 133}, {5, 300, 2}, {2, 7, 600}, {200, 150, 260}}) {
            int M = sz[0], K = sz[1], N = sz[2];
            auto A = rnd(M * K), Bm = rnd(K * N), G = rnd(M * N);
            std::vector<float> C(M * N, 0.f), dA(M * K, 0.f), dB(K * N, 0.f), Cr(M * N, 0.f), dAr(M * K, 0.f), dBr(K * N, 0.f);
            gemm_nn(A.data(), Bm.data(), C.data(), M, K, N);
            gemm_nt(G.data(), Bm.data(), dA.data(), M, K, N);
            gemm_tn(A.data(), G.data(), dB.data(), M, K, N);
            for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) for (int k = 0; k < K; k++) {
                Cr[i*N+j] += A[i*K+k] * Bm[k*N+j];
                dAr[i*K+k] += G[i*N+j] * Bm[k*N+j];
                dBr[k*N+j] += A[i*K+k] * G[i*N+j];
            }
            float e = 0;
            for (int i = 0; i < M*N; i++) e = std::max(e, std::fabs(C[i] - Cr[i]));
            for (int i = 0; i < M*K; i++) e = std::max(e, std::fabs(dA[i] - dAr[i]));
            for (int i = 0; i < K*N; i++) e = std::max(e, std::fabs(dB[i] - dBr[i]));
            ok = ok && e < 2e-3f * std::sqrt((float)std::max(K, std::max(M, N)));
        }
        char nm[64]; snprintf(nm, sizeof nm, "gemm vs naive, kernel %d, %d thread(s)", var, T);
        check(nm, ok);
    }

    gemm_variant() = 0;
    // 5. attention (recompute backward) + gelu + softmax gradient checks
    {
        int B = 2, T = 6, H = 2, C = 8;
        auto q = from_vec(rnd(B*T*C), {B*T, C}, true), k = from_vec(rnd(B*T*C), {B*T, C}, true), v = from_vec(rnd(B*T*C), {B*T, C}, true);
        auto c = from_vec(rnd(B*T*C), {B*T, C});
        auto f = [&]() { return sum(mul(gelu(causal_attention(q, k, v, B, T, H)), c))->data[0]; };
        backward(sum(mul(gelu(causal_attention(q, k, v, B, T, H)), c)));
        float me = maxerr_grad(f, {q, k, v});
        char nm[80]; snprintf(nm, sizeof nm, "attention+gelu gradients (%.5f)", me);
        check(nm, me < 2e-2f);

        auto x = from_vec(rnd(12), {3, 4}, true), w = from_vec(rnd(12), {3, 4});
        auto g2 = [&]() { return sum(mul(softmax(x), w))->data[0]; };
        backward(sum(mul(softmax(x), w)));
        me = maxerr_grad(g2, {x});
        snprintf(nm, sizeof nm, "softmax gradient (%.5f)", me);
        check(nm, me < 2e-2f);
    }

    // 6. memory: intermediate gradient buffers are gone after backward; leaf grads kept
    {
        auto w = from_vec(rnd(16), {4, 4}, true);
        auto x = from_vec(rnd(16), {4, 4});
        auto h = matmul(x, w);
        auto y = relu(h);
        auto loss = sum(y);
        check("lazy grad: no grad allocated during forward", h->grad.empty() && y->grad.empty());
        backward(loss);
        check("intermediate grads freed after backward", h->grad.empty() && y->grad.empty() && !h->backward_fn);
        check("leaf param grad kept", w->grad.size() == 16);
    }
    printf("%s\n", ok_all ? "ALL PASS" : "SOME FAILED");
    return ok_all ? 0 : 1;
}
