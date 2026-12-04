#pragma once
#include "attention.hpp"

namespace mt {

// (B,M,K) x (B,K,N) -> (B,M,N)
inline Tensor bmm(const Tensor& a, const Tensor& b) {
    if (a->shape.size() != 3 || b->shape.size() != 3 || a->shape[0] != b->shape[0] || a->shape[2] != b->shape[1])
        throw std::runtime_error("bmm: bad shapes");
    int Bt = a->shape[0], M = a->shape[1], K = a->shape[2], N = b->shape[2];
    auto o = out_like({Bt, M, N}, {a, b});
    for (int i = 0; i < Bt; i++)
        gemm_nn(a->data.data() + (size_t)i * M * K, b->data.data() + (size_t)i * K * N,
                o->data.data() + (size_t)i * M * N, M, K, N);
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, b, op, Bt, M, K, N]() {
            for (int i = 0; i < Bt; i++) {
                const float* G = op->grad.data() + (size_t)i * M * N;
                if (a->requires_grad)
                    gemm_nt(G, b->data.data() + (size_t)i * K * N, a->grad.data() + (size_t)i * M * K, M, K, N);
                if (b->requires_grad)
                    gemm_tn(a->data.data() + (size_t)i * M * K, G, b->grad.data() + (size_t)i * K * N, M, K, N);
            }
        };
    }
    return o;
}

// swap any two dims of an N-d tensor
inline Tensor transpose_dims(const Tensor& a, int d0, int d1) {
    int nd = (int)a->shape.size();
    if (d0 < 0) d0 += nd;
    if (d1 < 0) d1 += nd;
    if (d0 < 0 || d1 < 0 || d0 >= nd || d1 >= nd) throw std::runtime_error("transpose_dims: bad dims");
    std::vector<int> p(nd), os(nd);
    for (int d = 0; d < nd; d++) p[d] = d;
    std::swap(p[d0], p[d1]);
    for (int d = 0; d < nd; d++) os[d] = a->shape[p[d]];
    std::vector<size_t> in_stride(nd);
    size_t s = 1;
    for (int d = nd - 1; d >= 0; d--) { in_stride[d] = s; s *= (size_t)a->shape[d]; }
    auto o = out_like(os, {a});
    size_t n = o->numel();
    auto map = std::make_shared<std::vector<int>>(n);
    std::vector<int> idx(nd, 0);
    for (size_t i = 0; i < n; i++) {
        size_t off = 0;
        for (int d = 0; d < nd; d++) off += (size_t)idx[d] * in_stride[p[d]];
        (*map)[i] = (int)off;
        o->data[i] = a->data[off];
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < os[d]) break;
            idx[d] = 0;
        }
    }
    if (o->requires_grad) {
        Impl* op = o.get();
        o->backward_fn = [a, op, map, n]() { for (size_t i = 0; i < n; i++) a->grad[(*map)[i]] += op->grad[i]; };
    }
    return o;
}

// 2D@2D, ND@2D (leading dims folded), 3D@3D (batched)
inline Tensor matmul_nd(const Tensor& a, const Tensor& b) {
    if (a->shape.size() == 2 && b->shape.size() == 2) return matmul(a, b);
    if (a->shape.size() >= 3 && b->shape.size() == 2) {
        int K = a->shape.back();
        if (K != b->shape[0]) throw std::runtime_error("matmul: inner dims differ");
        int rows = (int)(a->numel() / K);
        auto out_shape = a->shape;
        out_shape.back() = b->shape[1];
        return reshape(matmul(reshape(a, {rows, K}), b), out_shape);
    }
    if (a->shape.size() == 3 && b->shape.size() == 3) return bmm(a, b);
    throw std::runtime_error("matmul: unsupported ranks");
}

}  // namespace mt
