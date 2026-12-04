#include <cstdio>
#include <cstdlib>
#include "layers.hpp"
using namespace mt;
static bool ok_all = true;
static void check(const char* name, bool ok) { printf("%-52s %s\n", name, ok ? "PASS" : "FAIL"); ok_all &= ok; }
int main() {
    srand(11);
    auto rnd = [](int n) { std::vector<float> v(n); for (auto& q : v) q = (rand() % 2000 - 1000) / 1000.f; return v; };
    // buffer cache: recycled (garbage-filled) buffers must never leak into results
    {
        int n = 70000;  // 280 KB: goes through the cache
        bool ok = true;
        for (int rep = 0; rep < 3 && ok; rep++) {
            {   // fill the cache with garbage-filled buffers of exactly the sizes the ops will ask for
                std::vector<Tensor> junk;
                for (int i = 0; i < 6; i++) { auto t = make({n}); for (auto& v : t->data) v = 12345.f + i; junk.push_back(t); }
            }
            auto a = from_vec(rnd(n), {n}, true), b = from_vec(rnd(n), {n}, true);
            auto o = add(mul(a, b), relu(a));
            for (int i = 0; i < n && ok; i += 13) ok = std::fabs(o->data[i] - (a->data[i] * b->data[i] + std::max(0.f, a->data[i]))) < 1e-6f;
            auto sm = softmax(reshape(a, {70, 1000}));
            for (int r = 0; r < 70 && ok; r++) { double s2 = 0; for (int j = 0; j < 1000; j++) s2 += sm->data[r * 1000 + j]; ok = std::fabs(s2 - 1.0) < 1e-4; }
            backward(sum(o));
            for (int i = 0; i < n && ok; i += 13) ok = std::fabs(a->grad[i] - (b->data[i] + (a->data[i] > 0 ? 1.f : 0.f))) < 1e-5f;
            auto m = matmul(from_vec(rnd(300 * 300), {300, 300}), from_vec(rnd(300 * 300), {300, 300}));  // accumulates: needs zeroed output
            ok = ok && std::isfinite(m->data[0]) && std::fabs(m->data[0]) < 100.f;
        }
        check("buffer cache: recycled buffers give exact results", ok);
        set_cache_limit_mb(1);
        check("buffer cache: limit enforced", BufCache::get().cached_bytes() <= ((size_t)1 << 20));
        release_cache();
        check("buffer cache: release empties it", BufCache::get().cached_bytes() == 0);
        set_cache_limit_mb(16);
    }
    printf("%s\n", ok_all ? "ALL PASS" : "SOME FAILED");
    return ok_all ? 0 : 1;
}
