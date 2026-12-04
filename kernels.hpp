#pragma once
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <memory>
#include <cmath>
#include <cstring>
#include <cstdint>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace mt {

// ---------------------------------------------------------------------------------------
// Persistent thread pool: workers are created once and sleep between jobs, so a parallel
// call costs a wake-up (tens of microseconds) instead of spawning threads every time.
// ---------------------------------------------------------------------------------------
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
    uint64_t epoch_ = 0;
    bool stop_ = false;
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
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                job = cur_;
            }
            if (job) work(*job);
        }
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

// ---------------------------------------------------------------------------------------
// small vector kernels
// ---------------------------------------------------------------------------------------
inline void axpy1(float* c, const float* b, float a, int n) {
    int j = 0;
#if defined(__ARM_NEON)
    float32x4_t v = vdupq_n_f32(a);
    for (; j + 4 <= n; j += 4) vst1q_f32(c + j, vmlaq_f32(vld1q_f32(c + j), vld1q_f32(b + j), v));
#endif
    for (; j < n; j++) c[j] += a * b[j];
}

inline void axpy4(float* c0, float* c1, float* c2, float* c3, const float* b,
                  float a0, float a1, float a2, float a3, int n) {
    int j = 0;
#if defined(__ARM_NEON)
    float32x4_t v0 = vdupq_n_f32(a0), v1 = vdupq_n_f32(a1), v2 = vdupq_n_f32(a2), v3 = vdupq_n_f32(a3);
    for (; j + 4 <= n; j += 4) {
        float32x4_t bv = vld1q_f32(b + j);
        vst1q_f32(c0 + j, vmlaq_f32(vld1q_f32(c0 + j), bv, v0));
        vst1q_f32(c1 + j, vmlaq_f32(vld1q_f32(c1 + j), bv, v1));
        vst1q_f32(c2 + j, vmlaq_f32(vld1q_f32(c2 + j), bv, v2));
        vst1q_f32(c3 + j, vmlaq_f32(vld1q_f32(c3 + j), bv, v3));
    }
#endif
    for (; j < n; j++) {
        float bv = b[j];
        c0[j] += a0 * bv; c1[j] += a1 * bv; c2[j] += a2 * bv; c3[j] += a3 * bv;
    }
}

inline float dot(const float* a, const float* b, int n) {
    int j = 0;
    float s = 0.f;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    for (; j + 8 <= n; j += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + j), vld1q_f32(b + j));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    }
    float t[4];
    vst1q_f32(t, vaddq_f32(acc0, acc1));
    s = t[0] + t[1] + t[2] + t[3];
#else
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (; j + 4 <= n; j += 4) { s0 += a[j] * b[j]; s1 += a[j+1] * b[j+1]; s2 += a[j+2] * b[j+2]; s3 += a[j+3] * b[j+3]; }
    s = (s0 + s1) + (s2 + s3);
#endif
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}

// ---------------------------------------------------------------------------------------
// GEMM: C(M,N) += A(M,K) * B(K,N) with arbitrary strides, so one kernel serves forward and
// both backward products. Goto-style: pack A into 4-row panels and B into 8-column strips
// (contiguous, cache-sized blocks), then a 4x8 register-tile micro-kernel keeps the whole
// output tile in registers across the K loop (no C load/store per step).
// ---------------------------------------------------------------------------------------
inline void ukernel(int kb, const float* a, const float* b, float* c) {
#if defined(__ARM_NEON)
    float32x4_t c00 = vdupq_n_f32(0.f), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00;
    for (int k = 0; k < kb; k++) {
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
        c00 = vmlaq_n_f32(c00, b0, a[0]); c01 = vmlaq_n_f32(c01, b1, a[0]);
        c10 = vmlaq_n_f32(c10, b0, a[1]); c11 = vmlaq_n_f32(c11, b1, a[1]);
        c20 = vmlaq_n_f32(c20, b0, a[2]); c21 = vmlaq_n_f32(c21, b1, a[2]);
        c30 = vmlaq_n_f32(c30, b0, a[3]); c31 = vmlaq_n_f32(c31, b1, a[3]);
        a += 4;
        b += 8;
    }
    vst1q_f32(c, c00);      vst1q_f32(c + 4, c01);
    vst1q_f32(c + 8, c10);  vst1q_f32(c + 12, c11);
    vst1q_f32(c + 16, c20); vst1q_f32(c + 20, c21);
    vst1q_f32(c + 24, c30); vst1q_f32(c + 28, c31);
#else
    float acc[32] = {0.f};
    for (int k = 0; k < kb; k++) {
        for (int i = 0; i < 4; i++) {
            float ai = a[i];
            for (int j = 0; j < 8; j++) acc[i * 8 + j] += ai * b[j];
        }
        a += 4;
        b += 8;
    }
    std::memcpy(c, acc, sizeof(acc));
#endif
}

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

// C(M,N) += A(M,K) * B(K,N)
inline void gemm_nn(const float* A, const float* B, float* C, int M, int K, int N) {
    if (gemm_variant() == 1) gemm_nn_axpy(A, B, C, M, K, N);
    else gemm_general(A, K, 1, B, N, 1, C, N, M, N, K);
}
// dA(M,K) += G(M,N) * B(K,N)^T
inline void gemm_nt(const float* G, const float* B, float* dA, int M, int K, int N) {
    if (gemm_variant() == 1) gemm_nt_axpy(G, B, dA, M, K, N);
    else gemm_general(G, N, 1, B, 1, N, dA, K, M, K, N);
}
// dB(K,N) += A(M,K)^T * G(M,N)
inline void gemm_tn(const float* A, const float* G, float* dB, int M, int K, int N) {
    if (gemm_variant() == 1) gemm_tn_axpy(A, G, dB, M, K, N);
    else gemm_general(A, 1, K, G, N, 1, dB, N, K, N, M);
}

}  // namespace mt
