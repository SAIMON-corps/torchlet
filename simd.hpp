#pragma once
// Hot vector kernels. Fused multiply-add (vfmaq) is used when the CPU has it: on Cortex-A53/A55 it
// avoids the stalls of the older multiply-accumulate (vmlaq), and it rounds once, so it is also
// slightly more accurate.
#include <cmath>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace mt {

#if defined(__ARM_NEON)
#if defined(__ARM_FEATURE_FMA)
#define MT_MLA(acc, x, y) vfmaq_f32(acc, x, y)
#else
#define MT_MLA(acc, x, y) vmlaq_f32(acc, x, y)
#endif
#endif

inline void axpy1(float* c, const float* b, float a, int n) {
    int j = 0;
#if defined(__ARM_NEON)
    float32x4_t v = vdupq_n_f32(a);
    for (; j + 16 <= n; j += 16) {
        vst1q_f32(c + j, MT_MLA(vld1q_f32(c + j), vld1q_f32(b + j), v));
        vst1q_f32(c + j + 4, MT_MLA(vld1q_f32(c + j + 4), vld1q_f32(b + j + 4), v));
        vst1q_f32(c + j + 8, MT_MLA(vld1q_f32(c + j + 8), vld1q_f32(b + j + 8), v));
        vst1q_f32(c + j + 12, MT_MLA(vld1q_f32(c + j + 12), vld1q_f32(b + j + 12), v));
    }
    for (; j + 4 <= n; j += 4) vst1q_f32(c + j, MT_MLA(vld1q_f32(c + j), vld1q_f32(b + j), v));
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
        vst1q_f32(c0 + j, MT_MLA(vld1q_f32(c0 + j), bv, v0));
        vst1q_f32(c1 + j, MT_MLA(vld1q_f32(c1 + j), bv, v1));
        vst1q_f32(c2 + j, MT_MLA(vld1q_f32(c2 + j), bv, v2));
        vst1q_f32(c3 + j, MT_MLA(vld1q_f32(c3 + j), bv, v3));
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
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (; j + 16 <= n; j += 16) {
        acc0 = MT_MLA(acc0, vld1q_f32(a + j), vld1q_f32(b + j));
        acc1 = MT_MLA(acc1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
        acc2 = MT_MLA(acc2, vld1q_f32(a + j + 8), vld1q_f32(b + j + 8));
        acc3 = MT_MLA(acc3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }
    for (; j + 4 <= n; j += 4) acc0 = MT_MLA(acc0, vld1q_f32(a + j), vld1q_f32(b + j));
    float t[4];
    vst1q_f32(t, vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    s = (t[0] + t[1]) + (t[2] + t[3]);
#else
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (; j + 4 <= n; j += 4) { s0 += a[j] * b[j]; s1 += a[j+1] * b[j+1]; s2 += a[j+2] * b[j+2]; s3 += a[j+3] * b[j+3]; }
    s = (s0 + s1) + (s2 + s3);
#endif
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}



// out[i] = dot(a, b + i * stride, n) for i in 0..3, with exactly the same arithmetic order as dot() (so the
// result for one key never depends on which other keys it was grouped with), but sharing the loads of a.
inline void dot4(const float* a, const float* b, long stride, int n, float* out) {
#if defined(__ARM_NEON)
    const float *b0 = b, *b1 = b + stride, *b2 = b + 2 * stride, *b3 = b + 3 * stride;
    float32x4_t z = vdupq_n_f32(0.f);
    float32x4_t p0 = z, p1 = z, p2 = z, p3 = z, q0 = z, q1 = z, q2 = z, q3 = z;  // [key][accumulator]: p*=acc0 q*=acc1...
    float32x4_t r0 = z, r1 = z, r2 = z, r3 = z, s0 = z, s1 = z, s2 = z, s3 = z;
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        float32x4_t a0 = vld1q_f32(a + j), a1 = vld1q_f32(a + j + 4), a2 = vld1q_f32(a + j + 8), a3 = vld1q_f32(a + j + 12);
        p0 = MT_MLA(p0, a0, vld1q_f32(b0 + j)); q0 = MT_MLA(q0, a1, vld1q_f32(b0 + j + 4)); r0 = MT_MLA(r0, a2, vld1q_f32(b0 + j + 8)); s0 = MT_MLA(s0, a3, vld1q_f32(b0 + j + 12));
        p1 = MT_MLA(p1, a0, vld1q_f32(b1 + j)); q1 = MT_MLA(q1, a1, vld1q_f32(b1 + j + 4)); r1 = MT_MLA(r1, a2, vld1q_f32(b1 + j + 8)); s1 = MT_MLA(s1, a3, vld1q_f32(b1 + j + 12));
        p2 = MT_MLA(p2, a0, vld1q_f32(b2 + j)); q2 = MT_MLA(q2, a1, vld1q_f32(b2 + j + 4)); r2 = MT_MLA(r2, a2, vld1q_f32(b2 + j + 8)); s2 = MT_MLA(s2, a3, vld1q_f32(b2 + j + 12));
        p3 = MT_MLA(p3, a0, vld1q_f32(b3 + j)); q3 = MT_MLA(q3, a1, vld1q_f32(b3 + j + 4)); r3 = MT_MLA(r3, a2, vld1q_f32(b3 + j + 8)); s3 = MT_MLA(s3, a3, vld1q_f32(b3 + j + 12));
    }
    for (; j + 4 <= n; j += 4) {
        float32x4_t a0 = vld1q_f32(a + j);
        p0 = MT_MLA(p0, a0, vld1q_f32(b0 + j)); p1 = MT_MLA(p1, a0, vld1q_f32(b1 + j));
        p2 = MT_MLA(p2, a0, vld1q_f32(b2 + j)); p3 = MT_MLA(p3, a0, vld1q_f32(b3 + j));
    }
    // same reduction tree as dot(): ((acc0+acc1)+(acc2+acc3)), then (t0+t1)+(t2+t3)
    float32x4_t t0 = vaddq_f32(vaddq_f32(p0, q0), vaddq_f32(r0, s0)), t1 = vaddq_f32(vaddq_f32(p1, q1), vaddq_f32(r1, s1)),
                t2 = vaddq_f32(vaddq_f32(p2, q2), vaddq_f32(r2, s2)), t3 = vaddq_f32(vaddq_f32(p3, q3), vaddq_f32(r3, s3));
    float32x2_t u0 = vpadd_f32(vget_low_f32(t0), vget_high_f32(t0)), u1 = vpadd_f32(vget_low_f32(t1), vget_high_f32(t1)),
                u2 = vpadd_f32(vget_low_f32(t2), vget_high_f32(t2)), u3 = vpadd_f32(vget_low_f32(t3), vget_high_f32(t3));
    float32x2_t v01 = vpadd_f32(u0, u1), v23 = vpadd_f32(u2, u3);
    out[0] = vget_lane_f32(v01, 0); out[1] = vget_lane_f32(v01, 1);
    out[2] = vget_lane_f32(v23, 0); out[3] = vget_lane_f32(v23, 1);
    for (; j < n; j++) {
        out[0] += a[j] * b0[j]; out[1] += a[j] * b1[j]; out[2] += a[j] * b2[j]; out[3] += a[j] * b3[j];
    }
#else
    for (int i = 0; i < 4; i++) out[i] = dot(a, b + i * stride, n);
#endif
}

// sum of x[j] * (c[j] - 128) for int8 codes stored as c = value + 128 (flipping the top bit gives the signed value)
inline float dot_u8s(const float* x, const uint8_t* c, int n) {
    int j = 0;
    float s = 0.f;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    const uint8x16_t flip = vdupq_n_u8(0x80);
    for (; j + 16 <= n; j += 16) {
        int8x16_t v = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + j), flip));
        int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_s8(vget_high_s8(v));
        a0 = MT_MLA(a0, vld1q_f32(x + j), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
        a1 = MT_MLA(a1, vld1q_f32(x + j + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
        a2 = MT_MLA(a2, vld1q_f32(x + j + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
        a3 = MT_MLA(a3, vld1q_f32(x + j + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
    }
    float t[4];
    vst1q_f32(t, vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    s = (t[0] + t[1]) + (t[2] + t[3]);
#endif
    for (; j < n; j++) s += x[j] * (float)((int)c[j] - 128);
    return s;
}

// sum of x[j] * nibble(j) for 4-bit codes packed two per byte (even j in the low half), j counted from an even start
inline float dot_u4(const float* x, const uint8_t* p, int n) {
    int j = 0;
    float s = 0.f;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0;
    const uint8x8_t mask = vdup_n_u8(15);
    for (; j + 16 <= n; j += 16) {
        uint8x8_t b = vld1_u8(p + (j >> 1));
        uint16x8_t lo = vmovl_u8(vand_u8(b, mask)), hi = vmovl_u8(vshr_n_u8(b, 4));
        float32x4x2_t x0 = vld2q_f32(x + j), x1 = vld2q_f32(x + j + 8);
        a0 = MT_MLA(a0, x0.val[0], vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
        a1 = MT_MLA(a1, x0.val[1], vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
        a0 = MT_MLA(a0, x1.val[0], vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))));
        a1 = MT_MLA(a1, x1.val[1], vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))));
    }
    float t[4];
    vst1q_f32(t, vaddq_f32(a0, a1));
    s = (t[0] + t[1]) + (t[2] + t[3]);
#endif
    for (; j + 2 <= n; j += 2) {
        unsigned b = p[j >> 1];
        s += x[j] * (float)(b & 15) + x[j + 1] * (float)(b >> 4);
    }
    if (j < n) s += x[j] * (float)(p[j >> 1] & 15);
    return s;
}

// exp() for 4 numbers at a time, same polynomial as fast_exp. 32-bit ARM compilers will not vectorize
// floating point loops that need exact ordering, so this is written by hand. Returns how many of the
// n values were done (a multiple of 4); the caller finishes the rest.
inline int vexp_simd(float* y, const float* x, int n) {
#if defined(__clang__)
#pragma clang fp reassociate(off)  // keep the two-part ln2 subtraction exact under -ffast-math
#endif
    int i = 0;
#if defined(__ARM_NEON)
    const float32x4_t lo = vdupq_n_f32(-87.3f), hi = vdupq_n_f32(88.3f), one = vdupq_n_f32(1.f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t in = vld1q_f32(x + i);
        float32x4_t xc = vminq_f32(vmaxq_f32(in, lo), hi);
        int32x4_t ni = vsubq_s32(vcvtq_s32_f32(MT_MLA(vdupq_n_f32(128.5f), xc, vdupq_n_f32(1.44269504088896341f))),
                                 vdupq_n_s32(128));
        float32x4_t nf = vcvtq_f32_s32(ni);
        float32x4_t r = MT_MLA(xc, nf, vdupq_n_f32(-0.693359375f));
        r = MT_MLA(r, nf, vdupq_n_f32(2.12194440e-4f));
        float32x4_t p = vdupq_n_f32(1.9875691500E-4f);
        p = MT_MLA(vdupq_n_f32(1.3981999507E-3f), p, r);
        p = MT_MLA(vdupq_n_f32(8.3334519073E-3f), p, r);
        p = MT_MLA(vdupq_n_f32(4.1665795894E-2f), p, r);
        p = MT_MLA(vdupq_n_f32(1.6666665459E-1f), p, r);
        p = MT_MLA(vdupq_n_f32(5.0000001201E-1f), p, r);
        p = MT_MLA(vaddq_f32(r, one), p, vmulq_f32(r, r));
        float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
        uint32x4_t tiny = vcltq_f32(in, lo);  // exp() underflows to 0
        vst1q_f32(y + i, vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(p, s)), tiny)));
    }
#else
    (void)y; (void)x;
#endif
    return i;
}


// ---- sqrt and 1/x for many numbers. AArch32 NEON has no vector sqrt or divide, so compilers fall back to
// one slow scalar instruction per number. The hardware estimate plus two Newton steps is accurate to
// about 1 ulp (full float precision) and runs 4 at a time.
#if defined(__ARM_NEON)
inline float32x4_t vrecip4(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return vmulq_f32(r, vrecpsq_f32(x, r));
}
inline float32x4_t vsqrt4(float32x4_t x) {  // x >= 0; sqrt(0) = 0
    float32x4_t r = vrsqrteq_f32(x);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
    uint32x4_t pos = vcgtq_f32(x, vdupq_n_f32(0.f));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(x, r)), pos));
}
#endif
inline void vsqrt_arr(float* y, const float* x, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vsqrt4(vld1q_f32(x + i)));
#endif
    for (; i < n; i++) y[i] = std::sqrt(x[i]);
}
inline void vrecip_arr(float* y, const float* x, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vrecip4(vld1q_f32(x + i)));
#endif
    for (; i < n; i++) y[i] = 1.f / x[i];
}

// Adam / AdamW update for n weights (all in fp32)
struct AdamHP { float B1, O1, B2, O2, sc2, E, D, L, step_lr; bool dec; };
inline void adam_update(float* w, const float* g, float* m, float* v, int n, const AdamHP& h) {
    int i = 0;
#if defined(__ARM_NEON)
    const float32x4_t B1 = vdupq_n_f32(h.B1), O1 = vdupq_n_f32(h.O1), B2 = vdupq_n_f32(h.B2), O2 = vdupq_n_f32(h.O2),
                      SC2 = vdupq_n_f32(h.sc2), E = vdupq_n_f32(h.E), D = vdupq_n_f32(h.D), LD = vdupq_n_f32(h.L * h.D),
                      SL = vdupq_n_f32(h.step_lr);
    for (; i + 4 <= n; i += 4) {
        float32x4_t wi = vld1q_f32(w + i), gi = vld1q_f32(g + i);
        if (!h.dec) gi = MT_MLA(gi, D, wi);
        float32x4_t mi = MT_MLA(vmulq_f32(B1, vld1q_f32(m + i)), O1, gi);
        float32x4_t vi = MT_MLA(vmulq_f32(B2, vld1q_f32(v + i)), O2, vmulq_f32(gi, gi));
        vst1q_f32(m + i, mi);
        vst1q_f32(v + i, vi);
        float32x4_t denom = MT_MLA(E, vsqrt4(vi), SC2);
        if (h.dec) wi = vsubq_f32(wi, vmulq_f32(LD, wi));
        vst1q_f32(w + i, vsubq_f32(wi, vmulq_f32(vmulq_f32(SL, mi), vrecip4(denom))));
    }
#endif
    for (; i < n; i++) {
        float gi = h.dec ? g[i] : g[i] + h.D * w[i];
        m[i] = h.B1 * m[i] + h.O1 * gi;
        v[i] = h.B2 * v[i] + h.O2 * gi * gi;
        float denom = std::sqrt(v[i]) * h.sc2 + h.E;
        if (h.dec) w[i] -= h.L * h.D * w[i];
        w[i] -= h.step_lr * m[i] / denom;
    }
}

// 4x8 GEMM micro-kernel: c[4][8] = sum over k of a[k][0..3] (column) * b[k][0..7] (row)
inline void ukernel(int kb, const float* a, const float* b, float* c) {
#if defined(__ARM_NEON)
    float32x4_t c00 = vdupq_n_f32(0.f), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00;
    for (int k = 0; k < kb; k++) {
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), av = vld1q_f32(a);
        __builtin_prefetch(b + 64);
        float32x2_t lo = vget_low_f32(av), hi = vget_high_f32(av);
        float32x4_t a0 = vdupq_lane_f32(lo, 0), a1 = vdupq_lane_f32(lo, 1), a2 = vdupq_lane_f32(hi, 0), a3 = vdupq_lane_f32(hi, 1);
        c00 = MT_MLA(c00, b0, a0); c01 = MT_MLA(c01, b1, a0);
        c10 = MT_MLA(c10, b0, a1); c11 = MT_MLA(c11, b1, a1);
        c20 = MT_MLA(c20, b0, a2); c21 = MT_MLA(c21, b1, a2);
        c30 = MT_MLA(c30, b0, a3); c31 = MT_MLA(c31, b1, a3);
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
    __builtin_memcpy(c, acc, sizeof(acc));
#endif
}

}  // namespace mt
