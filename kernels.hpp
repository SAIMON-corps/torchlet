#pragma once
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <functional>
#include <memory>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "simd.hpp"

namespace mt {

// ---------------------------------------------------------------------------------------
// Persistent thread pool: workers are created once and sleep between jobs, so a parallel
// call costs a wake-up (tens of microseconds) instead of spawning threads every time.
// ---------------------------------------------------------------------------------------
// How long an idle thread keeps polling before it sleeps. Waking a sleeping thread on a phone costs
// about as much as a small matmul; polling costs a little battery. 0 = sleep at once.
inline std::atomic<int>& spin_us() { static std::atomic<int> v{200}; return v; }

template <class Pred>
inline bool spin_until(Pred&& ready, int us) {
    if (us <= 0) return ready();
    auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    for (;;) {
        for (int i = 0; i < 32; i++) {
            if (ready()) return true;
            std::this_thread::yield();
        }
        if (std::chrono::steady_clock::now() >= end) return ready();
    }
}

class Pool {
    struct Job {
        std::function<void(int)> fn;
        int total = 0;
        std::atomic<int> next{0}, done{0};
        std::mutex m;
        std::condition_variable cv;
    };
    std::vector<std::thread> workers_;
    std::mutex m_, run_m_;
    std::condition_variable cv_;
    std::shared_ptr<Job> cur_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<bool> stop_{false};
    int nthreads_ = 1;

    static bool& in_pool() { static thread_local bool v = false; return v; }

    static void work(Job& j) {
        for (;;) {
            int c = j.next.fetch_add(1);
            if (c >= j.total) return;
            j.fn(c);
            if (j.done.fetch_add(1) + 1 == j.total) {
                std::lock_guard<std::mutex> lk(j.m);
                j.cv.notify_all();
            }
        }
    }
    void loop() {
        in_pool() = true;
        uint64_t seen = 0;
        for (;;) {
            std::shared_ptr<Job> job;
            spin_until([&] { return stop_.load() || epoch_.load() != seen; }, spin_budget());
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_.load();
                job = cur_;
            }
            if (job) work(*job);
        }
    }
    int spin_budget() const {  // never spin with more threads than cores
        unsigned hc = std::thread::hardware_concurrency();
        return (unsigned)nthreads_ <= hc ? spin_us().load(std::memory_order_relaxed) : 0;
    }
    void start(int n) {
        nthreads_ = std::max(1, n);
        stop_ = false;
        for (int i = 1; i < nthreads_; i++) workers_.emplace_back([this] { loop(); });
    }
    void shutdown() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
        workers_.clear();
    }

   public:
    Pool() {
        unsigned hc = std::thread::hardware_concurrency();
        start((int)std::max(1u, std::min(4u, hc)));
    }
    ~Pool() { shutdown(); }
    int size() const { return nthreads_; }
    void set_threads(int n) {
        std::lock_guard<std::mutex> rl(run_m_);
        shutdown();
        start(n);
    }
    // run fn(0..chunks-1); the calling thread works too
    void run(int chunks, std::function<void(int)> fn) {
        if (chunks <= 0) return;
        if (nthreads_ <= 1 || chunks == 1 || in_pool()) {
            for (int c = 0; c < chunks; c++) fn(c);
            return;
        }
        std::lock_guard<std::mutex> rl(run_m_);
        auto job = std::make_shared<Job>();
        job->fn = std::move(fn);
        job->total = chunks;
        {
            std::lock_guard<std::mutex> lk(m_);
            cur_ = job;
            epoch_++;
        }
        cv_.notify_all();
        bool& flag = in_pool();
        bool old = flag;
        flag = true;  // nested parallel calls from inside a chunk run serially
        work(*job);
        flag = old;
        if (spin_until([&] { return job->done.load() == job->total; }, spin_budget())) return;
        std::unique_lock<std::mutex> lk(job->m);
        job->cv.wait(lk, [&] { return job->done.load() == job->total; });
    }
};

inline Pool& pool() { static Pool p; return p; }
inline void set_num_threads(int n) { pool().set_threads(std::max(1, n)); }
inline int num_threads() { return pool().size(); }

// split [0,n) into chunks (multiples of `grain`); small jobs run inline on the caller
template <class F>
inline void parallel_for(int n, long work, F&& f, int grain = 1) {
    int T = pool().size();
    if (T <= 1 || n < 2 * grain || work < (1L << 19)) { f(0, n); return; }
    int maxch = (n + grain - 1) / grain;
    int chunks = std::min(maxch, T * 3);
    int per = ((n + chunks - 1) / chunks + grain - 1) / grain * grain;
    chunks = (n + per - 1) / per;
    pool().run(chunks, [&f, per, n](int c) {
        int b = c * per;
        f(b, std::min(n, b + per));
    });
}

// ---------------------------------------------------------------------------------------
// exp with full float accuracy (Cephes polynomial, ~1 ulp). Plain arithmetic, so compilers
// vectorize loops that call it (NEON on phones), unlike libm's expf.
// ---------------------------------------------------------------------------------------
#if defined(__clang__)
#define MT_NO_REASSOC _Pragma("clang fp reassociate(off)")
#define MT_FN_ATTR
#elif defined(__GNUC__)
#define MT_NO_REASSOC
#define MT_FN_ATTR __attribute__((optimize("no-associative-math")))
#else
#define MT_NO_REASSOC
#define MT_FN_ATTR
#endif
// -ffast-math would otherwise merge the two-part ln2 constants and lose ~4e-6 accuracy
MT_FN_ATTR inline float fast_exp(float x) {
    MT_NO_REASSOC
    float xc = std::min(std::max(x, -87.3f), 88.3f);
    float n = (float)((int)(xc * 1.44269504088896341f + 128.5f) - 128);  // round-to-nearest without floorf (vectorizes on armv7)
    float r = xc - n * 0.693359375f;
    r -= n * -2.12194440e-4f;
    float p = 1.9875691500E-4f;
    p = p * r + 1.3981999507E-3f;
    p = p * r + 8.3334519073E-3f;
    p = p * r + 4.1665795894E-2f;
    p = p * r + 1.6666665459E-1f;
    p = p * r + 5.0000001201E-1f;
    p = p * r * r + r + 1.0f;
    uint32_t bits = (uint32_t)((int32_t)n + 127) << 23;
    float s;
    std::memcpy(&s, &bits, sizeof(s));
    float y = p * s;
    return x < -87.3f ? 0.f : y;
}

// y[i] = exp(x[i]); y may be the same array as x
inline void vexp(float* y, const float* x, int n) {
    for (int i = vexp_simd(y, x, n); i < n; i++) y[i] = fast_exp(x[i]);
}

// relative cost of one exp-based element, used to decide when threads pay off
constexpr long EXP_COST = 32;

// ---------------------------------------------------------------------------------------
// GEMM: C(M,N) += A(M,K) * B(K,N) with arbitrary strides, so one kernel serves forward and
// both backward products. Goto-style: pack A into 4-row panels and B into 8-column strips
// (contiguous, cache-sized blocks), then a 4x8 register-tile micro-kernel keeps the whole
// output tile in registers across the K loop (no C load/store per step).
// ---------------------------------------------------------------------------------------
inline void gemm_range(const float* A, long ars, long acs, const float* B, long brs, long bcs,
                       float* C, long ldc, int i0, int i1, int j0, int j1, int K) {
    constexpr int MR = 4, NR = 8, KC = 128, MC = 64, NC = 256;
    thread_local std::vector<float> ap, bp;
    if (ap.size() < (size_t)MC * KC) ap.resize((size_t)MC * KC);
    if (bp.size() < (size_t)KC * NC) bp.resize((size_t)KC * NC);
    float tile[MR * NR];
    for (int jc = j0; jc < j1; jc += NC) {
        int nb = std::min(NC, j1 - jc);
        int nstrips = (nb + NR - 1) / NR;
        for (int kc = 0; kc < K; kc += KC) {
            int kb = std::min(KC, K - kc);
            for (int s = 0; s < nstrips; s++) {  // pack B strips
                float* dst = bp.data() + (size_t)s * kb * NR;
                int cols = std::min(NR, nb - s * NR);
                for (int k = 0; k < kb; k++) {
                    const float* src = B + (long)(kc + k) * brs + (long)(jc + s * NR) * bcs;
                    int jj = 0;
                    for (; jj < cols; jj++) dst[k * NR + jj] = src[(long)jj * bcs];
                    for (; jj < NR; jj++) dst[k * NR + jj] = 0.f;
                }
            }
            for (int ic = i0; ic < i1; ic += MC) {
                int mb = std::min(MC, i1 - ic);
                int npanels = (mb + MR - 1) / MR;
                for (int p = 0; p < npanels; p++) {  // pack A panels
                    float* dst = ap.data() + (size_t)p * kb * MR;
                    int rows = std::min(MR, mb - p * MR);
                    for (int k = 0; k < kb; k++) {
                        const float* src = A + (long)(ic + p * MR) * ars + (long)(kc + k) * acs;
                        int ii = 0;
                        for (; ii < rows; ii++) dst[k * MR + ii] = src[(long)ii * ars];
                        for (; ii < MR; ii++) dst[k * MR + ii] = 0.f;
                    }
                }
                for (int s = 0; s < nstrips; s++) {
                    int cols = std::min(NR, nb - s * NR);
                    const float* bs = bp.data() + (size_t)s * kb * NR;
                    for (int p = 0; p < npanels; p++) {
                        int rows = std::min(MR, mb - p * MR);
                        ukernel(kb, ap.data() + (size_t)p * kb * MR, bs, tile);
                        float* c = C + (long)(ic + p * MR) * ldc + (jc + s * NR);
                        if (rows == MR && cols == NR) {
                            for (int ii = 0; ii < MR; ii++)
                                for (int jj = 0; jj < NR; jj++) c[(long)ii * ldc + jj] += tile[ii * NR + jj];
                        } else {
                            for (int ii = 0; ii < rows; ii++)
                                for (int jj = 0; jj < cols; jj++) c[(long)ii * ldc + jj] += tile[ii * NR + jj];
                        }
                    }
                }
            }
        }
    }
}

inline void gemm_general(const float* A, long ars, long acs, const float* B, long brs, long bcs,
                         float* C, long ldc, int M, int N, int K) {
    long work = (long)M * N * K;
    if (M >= N)
        parallel_for(M, work, [&](int b, int e) { gemm_range(A, ars, acs, B, brs, bcs, C, ldc, b, e, 0, N, K); }, 16);
    else
        parallel_for(N, work, [&](int b, int e) { gemm_range(A, ars, acs, B, brs, bcs, C, ldc, 0, M, b, e, K); }, 32);
}

// ---- variant 1: row-blocked axpy kernels (no packing; better for tiny matrices on some CPUs) ----
inline void gemm_nn_axpy(const float* A, const float* B, float* C, int M, int K, int N) {
    parallel_for(M, (long)M * K * N, [=](int r0, int r1) {
        const int KC = 128, NC = 512;
        for (int jc = 0; jc < N; jc += NC) {
            int nb = std::min(NC, N - jc);
            for (int kc = 0; kc < K; kc += KC) {
                int kb = std::min(KC, K - kc);
                int i = r0;
                for (; i + 4 <= r1; i += 4) {
                    float *c0 = C + (long)i * N + jc, *c1 = c0 + N, *c2 = c1 + N, *c3 = c2 + N;
                    const float *a0 = A + (long)i * K + kc, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
                    for (int k = 0; k < kb; k++)
                        axpy4(c0, c1, c2, c3, B + (long)(kc + k) * N + jc, a0[k], a1[k], a2[k], a3[k], nb);
                }
                for (; i < r1; i++) {
                    float* c = C + (long)i * N + jc;
                    const float* a = A + (long)i * K + kc;
                    for (int k = 0; k < kb; k++) axpy1(c, B + (long)(kc + k) * N + jc, a[k], nb);
                }
            }
        }
    }, 4);
}
inline void gemm_nt_axpy(const float* G, const float* B, float* dA, int M, int K, int N) {
    parallel_for(M, (long)M * K * N, [=](int r0, int r1) {
        for (int i = r0; i < r1; i++)
            for (int k = 0; k < K; k++) dA[(long)i * K + k] += dot(G + (long)i * N, B + (long)k * N, N);
    });
}
inline void gemm_tn_axpy(const float* A, const float* G, float* dB, int M, int K, int N) {
    parallel_for(K, (long)M * K * N, [=](int k0, int k1) {
        int k = k0;
        for (; k + 4 <= k1; k += 4)
            for (int i = 0; i < M; i++) {
                const float* a = A + (long)i * K + k;
                axpy4(dB + (long)k * N, dB + (long)(k + 1) * N, dB + (long)(k + 2) * N, dB + (long)(k + 3) * N,
                      G + (long)i * N, a[0], a[1], a[2], a[3], N);
            }
        for (; k < k1; k++)
            for (int i = 0; i < M; i++) axpy1(dB + (long)k * N, G + (long)i * N, A[(long)i * K + k], N);
    }, 4);
}

// 0 = packed 4x8 micro-kernel (default), 1 = row-blocked axpy. tune.py picks the faster one per device.
inline int& gemm_variant() { static int v = 0; return v; }

// Few rows (decoding one token at a time): packing the weights costs as much as multiplying with them,
// so stream the weight rows directly. Same sums, in the same order per output, as the packed kernel's
// plain accumulation, split over columns so threads never share an output.
constexpr int SMALL_M = 4;
inline void gemm_nn_small(const float* A, const float* B, float* C, int M, int K, int N) {
    parallel_for(N, (long)M * K * N, [&](int j0, int j1) {
        for (int j = j0; j < j1; j += 256) {
            int nb = std::min(256, j1 - j);
            for (int m = 0; m < M; m++) {
                float* c = C + (long)m * N + j;
                const float* a = A + (long)m * K;
                for (int k = 0; k < K; k++) axpy1(c, B + (long)k * N + j, a[k], nb);
            }
        }
    }, 64);
}
inline void gemm_nt_small(const float* G, const float* B, float* dA, int M, int K, int N) {
    parallel_for(K, (long)M * K * N, [&](int k0, int k1) {
        for (int k = k0; k < k1; k++)
            for (int m = 0; m < M; m++) dA[(long)m * K + k] += dot(G + (long)m * N, B + (long)k * N, N);
    }, 16);
}

// C(M,N) += A(M,K) * B(K,N)
inline void gemm_nn(const float* A, const float* B, float* C, int M, int K, int N) {
    if (M <= SMALL_M && N >= 16) gemm_nn_small(A, B, C, M, K, N);
    else if (gemm_variant() == 1) gemm_nn_axpy(A, B, C, M, K, N);
    else gemm_general(A, K, 1, B, N, 1, C, N, M, N, K);
}
// dA(M,K) += G(M,N) * B(K,N)^T
inline void gemm_nt(const float* G, const float* B, float* dA, int M, int K, int N) {
    if (M <= SMALL_M && N >= 16) gemm_nt_small(G, B, dA, M, K, N);
    else if (gemm_variant() == 1) gemm_nt_axpy(G, B, dA, M, K, N);
    else gemm_general(G, N, 1, B, 1, N, dA, K, M, K, N);
}
// dB(K,N) += A(M,K)^T * G(M,N)
inline void gemm_tn(const float* A, const float* G, float* dB, int M, int K, int N) {
    if (gemm_variant() == 1) gemm_tn_axpy(A, G, dB, M, K, N);
    else gemm_general(A, 1, K, G, N, 1, dB, N, K, N, M);
}

}  // namespace mt
