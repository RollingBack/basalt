// src/models/voxcpm2/kernels.cuh - CUDA kernels for the VoxCPM2 speech runtime.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::voxcpm2 {

constexpr float kPi = 3.14159265358979323846f;

inline int last_pow2(int n) {
    int p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

// PyTorch Reduce.cuh config for a contiguous last-dimension F32 mean with vectorized input (dim % 4 == 0, dim >= 128).
__host__ __device__ inline int rms_block_width(int dim, int rows) {
    const int vec_dim = dim / 4;
    const int d0 = vec_dim < 512 ? last_pow2(vec_dim) : 512;
    const int d1 = rows < 512 ? last_pow2(rows) : 512;
    int bw = d0 < 32 ? d0 : 32;
    const int bh = d1 < 512 / bw ? d1 : 512 / bw;
    bw = d0 < 512 / bh ? d0 : 512 / bh;
    return bw;
}

#define CK(x)                                                                                                   \
    do {                                                                                                        \
        const cudaError_t e_ = (x);                                                                             \
        if (e_ != cudaSuccess) {                                                                                \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                                              \
            return false;                                                                                       \
        }                                                                                                       \
    } while (0)

#define CB(x)                                                                                                   \
    do {                                                                                                        \
        const cublasStatus_t s_ = (x);                                                                          \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                      \
            err = std::string(#x) + ": cublas status " + std::to_string((int) s_);                              \
            return false;                                                                                       \
        }                                                                                                       \
    } while (0)

// Per-thread inference stream, set by Runtime::Impl::stream(). DevicePool
// syncs it before recycling a block so a still-in-flight kernel on that
// stream cannot race another thread reusing the block.
inline cudaStream_t& tls_stream_slot() {
    static thread_local cudaStream_t s = nullptr;
    return s;
}

struct DevicePool {
    std::mutex mu;
    std::map<size_t, std::vector<void*>> free_blocks;
    static DevicePool& get() {
        static DevicePool* pool = new DevicePool();
        return *pool;
    }
    void* acquire(size_t n, size_t& got) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = free_blocks.lower_bound(n);
        if (it != free_blocks.end()) {
            void* p = it->second.back();
            got = it->first;
            it->second.pop_back();
            if (it->second.empty()) free_blocks.erase(it);
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) return nullptr;
        got = n;
        return p;
    }
    void release(void* p, size_t n) {
        if (!p) return;
        if (tls_stream_slot()) cudaStreamSynchronize(tls_stream_slot());
        std::lock_guard<std::mutex> lk(mu);
        free_blocks[n].push_back(p);
    }
};

struct Buf {
    void* p = nullptr;
    size_t bytes = 0;
    Buf() = default;
    ~Buf() { if (p) DevicePool::get().release(p, bytes); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    bool ensure(size_t n, std::string& err) {
        if (n <= bytes) return true;
        if (p) { DevicePool::get().release(p, bytes); p = nullptr; bytes = 0; }
        if (n == 0) return true;
        size_t got = 0;
        p = DevicePool::get().acquire(n, got);
        if (!p) { err = "voxcpm2: cudaMalloc failed"; return false; }
        bytes = got;
        return true;
    }
    float* f() const { return reinterpret_cast<float*>(p); }
    int32_t* i32() const { return reinterpret_cast<int32_t*>(p); }
    uint16_t* u16() const { return reinterpret_cast<uint16_t*>(p); }
    uint8_t* u8() const { return reinterpret_cast<uint8_t*>(p); }
    void swap(Buf& o) { std::swap(p, o.p); std::swap(bytes, o.bytes); }
};

__device__ __forceinline__ float bf16_round_f(float v) {
    uint32_t bits = __float_as_uint(v);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    return __uint_as_float(bits);
}

__global__ void k_f32_to_bf16(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = (uint16_t) (__float_as_uint(bf16_round_f(src[i])) >> 16);
}

__global__ void k_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = __uint_as_float(((uint32_t) src[i]) << 16);
}

__global__ void k_copy_f32(const float* src, float* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_set_zero_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = 0.f;
}

__global__ void k_bf16_round_inplace_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = bf16_round_f(x[i]);
}

__global__ void k_add_bias_f32(float* y, const float* b, int rows, int cols) {
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x)
        y[(size_t) r * cols + c] += b[c];
}

__global__ void k_add_bias_rounded_f32(float* y, const float* b, int rows, int cols) {
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x)
        y[(size_t) r * cols + c] += bf16_round_f(b[c]);
}

__device__ __forceinline__ float bf16_add_rn(float a, float b) { return bf16_round_f(__fadd_rn(a, b)); }
__device__ __forceinline__ float bf16_mul_rn(float a, float b) { return bf16_round_f(__fmul_rn(a, b)); }
__device__ __forceinline__ float bf16_sub_rn(float a, float b) { return bf16_round_f(__fsub_rn(a, b)); }

// Matches PyTorch's vectorized F32 mean reduction tree (Reduce.cuh) for a contiguous dim.
__device__ __forceinline__ float rms_mean_sq_exact(const float* x, int dim, int bw) {
    float lane[512];
    for (int l = 0; l < bw; ++l) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int idx = l; idx * 4 + 3 < dim; idx += bw) {
            const float v0 = x[idx * 4], v1 = x[idx * 4 + 1], v2 = x[idx * 4 + 2], v3 = x[idx * 4 + 3];
            a0 = __fadd_rn(a0, __fmul_rn(v0, v0));
            a1 = __fadd_rn(a1, __fmul_rn(v1, v1));
            a2 = __fadd_rn(a2, __fmul_rn(v2, v2));
            a3 = __fadd_rn(a3, __fmul_rn(v3, v3));
        }
        float s = (a0 + a1) + a2;
        lane[l] = s + a3;
    }
    if (bw > 32) {
        for (int off = bw / 2; off >= 32; off >>= 1)
            for (int l = 0; l < off && l + off < bw; ++l) lane[l] += lane[l + off];
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; ++l) lane[l] += lane[l + off];
    return __fmul_rn(lane[0], (float) (1.0 / (double) dim));
}

// MiniCPMRMSNorm: (x * rsqrt(mean(x^2)+eps)) rounded to BF16, then * weight (the product stays F32; consumers
// round again on the way back into the residual stream, exactly like torch re-rounds each bf16 op).
__global__ void k_rmsnorm_rows_f32(const float* x, const float* w, float* y, int rows, int dim, float eps,
                                   int round_bf16, int bw) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) r * dim;
    float* yr = y + (size_t) r * dim;
    __shared__ float inv_s;
    if (tid == 0) inv_s = rsqrtf(__fadd_rn(rms_mean_sq_exact(xr, dim, bw), eps));
    __syncthreads();
    const float inv = inv_s;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i] * inv;
        if (round_bf16) {
            v = bf16_round_f(v);
            v = bf16_round_f(v * w[i]);  // torch: bf16(x*rsqrt), then bf16(.*weight)
        } else {
            v = v * w[i];
        }
        yr[i] = v;
    }
}

__global__ void k_silu_f32(float* x, size_t n, int round_bf16) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i] / (1.f + expf(-x[i]));
        x[i] = round_bf16 ? bf16_round_f(v) : v;
    }
}

__global__ void k_swiglu_f32(float* gate, const float* up, size_t n, int round_bf16) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float g = gate[i] / (1.f + expf(-gate[i]));
        gate[i] = round_bf16 ? bf16_round_f(__fmul_rn(bf16_round_f(g), up[i])) : g * up[i];
    }
}

// residual = bf16(residual + sublayer): torch adds two BF16 values in F32 and rounds.
__global__ void k_add_round_f32(float* a, const float* b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        a[i] = bf16_round_f(__fadd_rn(a[i], b[i]));
}

// MiniCPM NeoX RoPE over F32 buffers holding BF16 values: q/k upcast, F32 rotary with the FP32 cos/sin table,
// results rounded back to BF16. rotate_half pairs d with d+half (half = hd/2). rows = B*S, positions table rows
// pos0, pos0+1, ... (prefill rows = 0..S-1, decode steps rows = 1 at the step position).
__global__ void k_rope_neox_f32(float* q, float* k, const float* cos_tab, const float* sin_tab, int rows, int seq,
                                int nh, int nkv, int hd, int pos0) {
    const int half = hd / 2;
    const int nblk = rows * (nh + nkv);
    for (int blk = blockIdx.x; blk < nblk; blk += gridDim.x) {
        const bool is_q = blk < rows * nh;
        const int r = is_q ? blk / nh : (blk - rows * nh) / nkv;
        const int head = is_q ? blk % nh : (blk - rows * nh) % nkv;
        float* x = (is_q ? q : k) + (size_t) r * (is_q ? nh * hd : nkv * hd) + (size_t) head * hd;
        const int pos = pos0 + (seq > 0 ? r % seq : r);
        const float* c = cos_tab + (size_t) pos * hd;
        const float* s = sin_tab + (size_t) pos * hd;
        for (int d = threadIdx.x; d < half; d += blockDim.x) {
            const float x1 = x[d], x2 = x[d + half];
            // Reference casts q/k to f32 and multiplies by the F32 cos/sin caches with no intermediate
            // rounding (apply_rotary_pos_emb in model.py), then rounds once to bf16 at the end.
            x[d] = bf16_round_f(__fadd_rn(__fmul_rn(x1, c[d]), __fmul_rn(-x2, s[d])));
            x[d + half] = bf16_round_f(__fadd_rn(__fmul_rn(x2, c[d + half]), __fmul_rn(x1, s[d + half])));
        }
    }
}

// Store post-RoPE BF16 K/V (rows x n_kv*hd) into the layer cache at start_pos.
__global__ void k_store_kv_f32(const float* k, const float* v, float* kc, float* vc, int rows, int start_pos,
                               int kv_dim) {
    const int r = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_dim; j += blockDim.x * gridDim.x) {
        kc[(size_t) (start_pos + r) * kv_dim + j] = k[(size_t) r * kv_dim + j];
        vc[(size_t) (start_pos + r) * kv_dim + j] = v[(size_t) r * kv_dim + j];
    }
}

// Small-S attention (feature encoder S=5, DiT S=11): direct GQA dot/softmax/combine, optional causal mask.
__global__ void k_attn_gqa_f32(const float* q, const float* k, const float* v, float* out, int B, int S,
                               int n_heads, int n_kv, int head_dim, int causal) {
    extern __shared__ float sc[];
    const int bh = blockIdx.x;
    const int b = bh / n_heads;
    const int head = bh % n_heads;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int kv_head = head / (n_heads / n_kv);
    const int qdim = n_heads * head_dim;
    const int kv_dim = n_kv * head_dim;
    const float scale = 1.0f / sqrtf((float) head_dim);
    const float* qr = q + (size_t) (b * S + s) * qdim + (size_t) head * head_dim;
    const int nkeys = causal ? s + 1 : S;
    for (int kk = tid; kk < nkeys; kk += blockDim.x) {
        const float* kr = k + (size_t) (b * S + kk) * kv_dim + (size_t) kv_head * head_dim;
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        sc[kk] = dot * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int kk = 0; kk < nkeys; ++kk) mx = fmaxf(mx, sc[kk]);
        float sum = 0.f;
        for (int kk = 0; kk < nkeys; ++kk) { sc[kk] = expf(sc[kk] - mx); sum += sc[kk]; }
        const float inv = 1.f / sum;
        for (int kk = 0; kk < nkeys; ++kk) sc[kk] *= inv;
    }
    __syncthreads();
    float* orow = out + (size_t) (b * S + s) * qdim + (size_t) head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.f;
        for (int kk = 0; kk < nkeys; ++kk)
            sum += sc[kk] * v[(size_t) (b * S + kk) * kv_dim + (size_t) kv_head * head_dim + d];
        orow[d] = sum;
    }
}

// PyTorch SDPA math backend for prefill (F32 buffers holding BF16 values): scale split across q and k^T,
// cuBLAS batched GEMMs, causal mask, PyTorch's warp-softmax reduction order.
__global__ void k_attn_pack_q_f32(const float* q, float* out, int B, int S, int NH, int HD, int qdim, float scale) {
    const size_t total = (size_t) B * NH * S * HD;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int d = (int) (i % (size_t) HD);
        size_t t = i / (size_t) HD;
        const int s = (int) (t % (size_t) S);
        t /= (size_t) S;
        const int h = (int) (t % (size_t) NH);
        const int b = (int) (t / (size_t) NH);
        out[i] = q[((size_t) (b * S + s)) * qdim + (size_t) h * HD + d] * scale;
    }
}

__global__ void k_attn_pack_kt_f32(const float* k, float* out, int B, int S, int NH, int NKV, int HD, int kvdim,
                                   float scale) {
    const size_t total = (size_t) B * NH * HD * S;
    const int rep = NH / NKV;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int s = (int) (i % (size_t) S);
        size_t t = i / (size_t) S;
        const int d = (int) (t % (size_t) HD);
        t /= (size_t) HD;
        const int h = (int) (t % (size_t) NH);
        const int b = (int) (t / (size_t) NH);
        out[i] = k[((size_t) (b * S + s)) * kvdim + (size_t) (h / rep) * HD + d] * scale;
    }
}

__global__ void k_attn_pack_v_f32(const float* v, float* out, int B, int S, int NH, int NKV, int HD, int kvdim) {
    const size_t total = (size_t) B * NH * S * HD;
    const int rep = NH / NKV;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int d = (int) (i % (size_t) HD);
        size_t t = i / (size_t) HD;
        const int s = (int) (t % (size_t) S);
        t /= (size_t) S;
        const int h = (int) (t % (size_t) NH);
        const int b = (int) (t / (size_t) NH);
        out[i] = v[((size_t) (b * S + s)) * kvdim + (size_t) (h / rep) * HD + d];
    }
}

__global__ void k_attn_scatter_out_f32(const float* src, float* out, int B, int S, int NH, int HD, int qdim) {
    const size_t total = (size_t) B * NH * S * HD;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int d = (int) (i % (size_t) HD);
        size_t t = i / (size_t) HD;
        const int s = (int) (t % (size_t) S);
        t /= (size_t) S;
        const int h = (int) (t % (size_t) NH);
        const int b = (int) (t / (size_t) NH);
        out[((size_t) (b * S + s)) * qdim + (size_t) h * HD + d] = src[i];
    }
}

__global__ void k_attn_causal_mask_f32(float* sc, int BNH, int S) {
    const size_t total = (size_t) BNH * S * S;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % (size_t) S);
        const int q = (int) ((i / (size_t) S) % (size_t) S);
        if (k > q) sc[i] = -INFINITY;
        else sc[i] += 0.0f;
    }
}

// Reproduces PyTorch's softmax_warp_forward<float, log2_elements, ..., 32> arithmetic and reduction tree.
__global__ void k_attn_softmax_rows_f32(const float* src, float* dst, long rows, int N) {
    const long r = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = src + r * (long) N;
    float* y = dst + r * (long) N;
    int next = 1;
    while (next < N) next <<= 1;
    const int ws = next < 32 ? next : 32;
    const int iters = next / ws;
    float mx = -INFINITY;
    for (int i = 0; i < N; ++i) mx = x[i] > mx ? x[i] : mx;
    float lane[32];
    for (int l = 0; l < ws; ++l) {
        float s = 0.f;
        for (int it = 0; it < iters; ++it) {
            const int idx = it * ws + l;
            const float v = idx < N ? x[idx] : -INFINITY;
            s += expf(v - mx);
        }
        lane[l] = s;
    }
    for (int off = ws / 2; off > 0; off /= 2) {
        float tmp[32];
        for (int l = 0; l < ws; ++l) tmp[l] = lane[l] + lane[l ^ off];
        for (int l = 0; l < ws; ++l) lane[l] = tmp[l];
    }
    const float sum = lane[0];
    for (int l = 0; l < ws; ++l) {
        for (int it = 0; it < iters; ++it) {
            const int idx = it * ws + l;
            if (idx >= N) continue;
            y[idx] = expf(x[idx] - mx) / sum;
        }
    }
}

// Decode-attention softmax over the FULL cache-width row: PyTorch launches cunn_SoftMaxForwardReg
// (block 1024, 8 regs/thread at offsets t + i*1024) for dim_size 8192, whose sum tree is
// per-warp shfl-down over e[32p+l] then a tree over the 32 warp partials. One thread per row
// reproduces that grouping exactly (positions >= klen were masked to -inf, exp -> +0.0).
__global__ void k_attn_softmax_decode_rows_f32(const float* src, float* dst, long rows, int klen, int C) {
    const long r = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = src + r * (long) klen;
    float* y = dst + r * (long) C;
    float mx = -INFINITY;
    for (int i = 0; i < klen; ++i) mx = x[i] > mx ? x[i] : mx;
    // Torch's Reg kernel: thread t sums elements t, t+1024, ... (exact zeros past klen), warp p covers
    // elements 32p..32p+31, shfl-down tree per warp, then a tree over the C/1024*32 warp partials.
    const int NW = C / 32;   // 32 warps for C=8192
    float w[32];
    for (int p = 0; p < NW && p < 32; ++p) {
        float v[32];
        for (int l = 0; l < 32; ++l) {
            const int i = p * 32 + l;
            v[l] = i < klen ? expf(x[i] - mx) : 0.0f;
        }
        for (int off = 16; off > 0; off /= 2)
            for (int l = 0; l < off; ++l) v[l] += v[l + off];
        w[p] = v[0];
    }
    for (int p = (NW < 32 ? NW : 32); p < 32; ++p) w[p] = 0.0f;
    for (int off = 16; off > 0; off /= 2)
        for (int l = 0; l < off; ++l) w[l] += w[l + off];
    const float sum = w[0];
    for (int i = 0; i < klen; ++i) y[i] = expf(x[i] - mx) / sum;
    for (int i = klen; i < C; ++i) y[i] = 0.0f;   // masked rows: exp(-inf-mx)/sum = +0
}

// Single-row decode Q/K/V pack for the BF16 SDPA math emulation (values rounded to BF16).
// Layout [head][key][d] so cuBLAS dispatches the same gemvNSP path as PyTorch's q @ k^T.
__global__ void k_attn_pack_q_bf16_f32(const float* q, float* out, int nh, int hd, float scale) {
    const int total = nh * hd;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        const int d = i % hd, h = i / hd;
        out[i] = __fmul_rn(bf16_round_f(q[h * hd + d]), scale);
    }
}

__global__ void k_attn_pack_k_cache_bf16_f32(const float* kc, float* out, int nh, int nkv, int klen,
                                             int k0, int hd, int kvdim, float scale) {
    const size_t total = (size_t) nh * klen * hd;
    const int rep = nh / nkv;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) blockDim.x * gridDim.x) {
        const int d = (int) (i % (size_t) hd);
        const size_t t = i / (size_t) hd;
        const int s = (int) (t % (size_t) klen);
        const int h = (int) (t / (size_t) klen);
        const float kv = kc[(size_t) (k0 + s) * kvdim + (size_t) (h / rep) * hd + d];
        out[i] = __fmul_rn(bf16_round_f(kv), scale);
    }
}

__global__ void k_attn_pack_v_cache_bf16_f32(const float* vc, float* out, int nh, int nkv, int klen,
                                             int k0, int hd, int kvdim) {
    const size_t total = (size_t) nh * klen * hd;
    const int rep = nh / nkv;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) blockDim.x * gridDim.x) {
        const int d = (int) (i % (size_t) hd);
        const size_t t = i / (size_t) hd;
        const int s = (int) (t % (size_t) klen);
        const int h = (int) (t / (size_t) klen);
        const float vv = vc[(size_t) (k0 + s) * kvdim + (size_t) (h / rep) * hd + d];
        out[i] = bf16_round_f(vv);
    }
}

// Same, laid out over the full cache length (rows >= klen forced to +0.0f) so the PV bmm runs the
// reference's k=cache_len shape; the zeros contribute exactly nothing to torch's sum too.
__global__ void k_attn_pack_v_cache_full_bf16_f32(const float* vc, float* out, int nh, int nkv, int klen,
                                                  int k0, int hd, int kvdim, int cache_len) {
    const size_t total = (size_t) nh * cache_len * hd;
    const int rep = nh / nkv;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) blockDim.x * gridDim.x) {
        const int d = (int) (i % (size_t) hd);
        const size_t t = i / (size_t) hd;
        const int s = (int) (t % (size_t) cache_len);
        const int h = (int) (t / (size_t) cache_len);
        if (s >= klen) { out[i] = 0.0f; continue; }
        const float vv = vc[(size_t) (k0 + s) * kvdim + (size_t) (h / rep) * hd + d];
        out[i] = bf16_round_f(vv);
    }
}

// Embedding gather from the BF16 table (values land in F32 buffers).
__global__ void k_gather_embed_bf16(const uint16_t* table, const int32_t* ids, float* out, int n, int dim) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int id = ids[r];
    const uint16_t* src = table + (size_t) id * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[(size_t) r * dim + d] = __uint_as_float(((uint32_t) src[d]) << 16);
}

__global__ void k_gather_embed_one_bf16(const uint16_t* table, int id, float* out, int dim) {
    const uint16_t* src = table + (size_t) id * dim;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        out[d] = __uint_as_float(((uint32_t) src[d]) << 16);
}

// combined_embed = text_mask*text_embed + audio_mask*feat_embed with complementary 0/1 masks: row select.
__global__ void k_mask_select_rows_f32(const float* a, const float* b, const float* mask, float* out, int rows,
                                       int dim) {
    const int r = blockIdx.x;
    const bool use_a = mask[r] != 0.f;
    const float* src = use_a ? a + (size_t) r * dim : b + (size_t) r * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[(size_t) r * dim + d] = src[d];
}

// Copy n rows of len floats from src (row stride s_stride, offset s_off) into dst (row stride d_stride, d_off).
__global__ void k_pack_rows_f32(float* dst, const float* src, int d_stride, int d_row0, int d_off, int s_stride,
                                int s_row0, int s_off, int n, int len) {
    const int r = blockIdx.y;
    if (r >= n) return;
    const float* sp = src + (size_t) (s_row0 + r) * s_stride + s_off;
    float* dp = dst + (size_t) (d_row0 + r) * d_stride + d_off;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < len; c += blockDim.x * gridDim.x) dp[c] = sp[c];
}

// Scalar broadcast row fill (the DiT t-token is one row shared across the batch).
__global__ void k_fill_row_f32(float* dst, const float* src, int len) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < len; c += blockDim.x * gridDim.x) dst[c] = src[c];
}

// Scalar quantization: tanh, each BF16-rounded, then x*9 / round / 9 (scale 9), the eval-mode FSQ path.
__global__ void k_fsq_quant_f32(const float* x, float* y, size_t n, float scale) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float t = bf16_round_f(tanhf(x[i]));
        const float m = bf16_round_f(__fmul_rn(t, scale));
        const float r = bf16_round_f(rintf(m));  // torch.round is half-to-even
        y[i] = bf16_round_f(__fdiv_rn(r, scale));
    }
}

// SinusoidalPosEmb(dim=1024, scale=1000) in BF16 per op: arange(512)*(-ln(10000)/511) is precomputed on the host
// into embk (BF16-rounded), here out[row][i]=bf16sin(1000*t*embk), out[row][512+i]=bf16cos(...).
__global__ void k_sinpos_emb_f32(const float* t, const float* embk, float* out, int half) {
    const int row = blockIdx.y;
    const float a0 = bf16_round_f(__fmul_rn(1000.f, t[row]));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < half; i += blockDim.x * gridDim.x) {
        const float a = bf16_round_f(__fmul_rn(a0, embk[i]));
        out[(size_t) row * (2 * half) + i] = bf16_round_f(sinf(a));
        out[(size_t) row * (2 * half) + half + i] = bf16_round_f(cosf(a));
    }
}

// CFG zero-star: st = bf16(bf16(dot(p,n)) / bf16(bf16(dot(n,n)) + 1e-8)) over one flat batch row, then
// dphi = bf16(bf16(n*st) + bf16(cfg * bf16(p - bf16(n*st)))). One block per batch row (b small).
__global__ void k_cfm_combine_f32(const float* pos, const float* neg, float* dphi, int n, float cfg) {
    __shared__ float red[256];
    const int b = blockIdx.x;
    const float* p = pos + (size_t) b * n;
    const float* ng = neg + (size_t) b * n;
    float* out = dphi + (size_t) b * n;
    const int tid = threadIdx.x;
    float dp = 0.f, sq = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        // torch: positive_flat * negative_flat is a BF16 tensor -> products round to BF16 before the F32 sum.
        dp = __fadd_rn(dp, bf16_mul_rn(p[i], ng[i]));
        sq = __fadd_rn(sq, bf16_mul_rn(ng[i], ng[i]));
    }
    red[tid] = dp;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = __fadd_rn(red[tid], red[tid + off]);
        __syncthreads();
    }
    float dot = red[0];
    __syncthreads();
    red[tid] = sq;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = __fadd_rn(red[tid], red[tid + off]);
        __syncthreads();
    }
    float st;
    if (tid == 0) {
        const float num = bf16_round_f(dot);
        const float den = bf16_round_f(__fadd_rn(bf16_round_f(red[0]), 1e-8f));
        st = bf16_round_f(__fdiv_rn(num, den));
        red[255] = st;
    }
    __syncthreads();
    st = red[255];
    for (int i = tid; i < n; i += blockDim.x) {
        const float a = bf16_mul_rn(ng[i], st);
        const float c = bf16_sub_rn(p[i], a);
        const float g = bf16_mul_rn(cfg, c);
        out[i] = bf16_add_rn(a, g);
    }
}

// Euler step in the BF16 chain: x = bf16(x - bf16(dt * dphi)).
__global__ void k_euler_step_f32(float* x, const float* dphi, float dt, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = bf16_sub_rn(x[i], bf16_mul_rn(dt, dphi[i]));
}

// MiniCPMLongRoPE table, built exactly like the reference: freqs[t][j] = (t * (1/short[j])) * inv_freq[j],
// inv_freq[j] = 1 / powf(theta, j/half) (torch.arange(0, dim, 2) / dim with dim = head_dim = 2*half),
// emb = cat(freqs, freqs), cos/sin in F32, x1.0 scaling (identity here).
__global__ void k_rope_table(const float* short_f, float* cos_tab, float* sin_tab, int rows, int half, float theta) {
    const int r = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < half; j += blockDim.x * gridDim.x) {
        const float e = __fdiv_rn((float) j, (float) half);
        const float inv = __fdiv_rn(1.0f, powf(theta, e));
        const float f = __fmul_rn(__fmul_rn((float) r, __fdiv_rn(1.0f, short_f[j])), inv);
        const float c = bf16_round_f(cosf(f)), s = bf16_round_f(sinf(f));  // model.to(bf16) casts the caches too
        cos_tab[(size_t) r * (2 * half) + j] = c;
        cos_tab[(size_t) r * (2 * half) + half + j] = c;
        sin_tab[(size_t) r * (2 * half) + j] = s;
        sin_tab[(size_t) r * (2 * half) + half + j] = s;
    }
}

// SinusoidalPosEmb kernel row: embk[i] = bf16(expf(bf16(i) * neg_emb)), the arange(512,dtype=bf16) * -ln(10000)/511
// chain of the reference (the bf16 arange is rounded, so i >= 256 is not exact).
__global__ void k_sinposemb_table(float* embk, int half, float neg_emb) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < half; i += blockDim.x * gridDim.x) {
        // torch: exp(arange_bf16 * -emb) keeps the bf16 tensor dtype, so the PRODUCT rounds to BF16
        // before expf; the table value rounds again.
        const float prod = bf16_round_f(__fmul_rn(bf16_round_f((float) i), neg_emb));
        embk[i] = bf16_round_f(expf(prod));
    }
}

// ---- AudioVAE (F32) ----

// snake(x, a) = x + sin(a*x)^2 / (a + 1e-9), alpha per channel (1, C, 1).
__global__ void k_snake_f32(const float* x, const float* alpha, float* y, int C, int T) {
    const int c = blockIdx.y;
    const float a = alpha[c];
    const float rec = __frcp_rn(__fadd_rn(a, 1e-9f));
    const float* xr = x + (size_t) c * T;
    float* yr = y + (size_t) c * T;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += blockDim.x * gridDim.x) {
        const float v = xr[t];
        const float s = sinf(a * v);
        yr[t] = __fadd_rn(v, __fmul_rn(rec, __fmul_rn(s, s)));
    }
}

__global__ void k_tanh_f32(const float* x, float* y, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        y[i] = tanhf(x[i]);
}

// SR-condition scale/bias row (bucket c): y[c][t] = x[c][t]*scale[c] + bias[c], torch F32 op order.
__global__ void k_sr_cond_f32(const float* x, const float* scale, const float* bias, float* y, int C, int T) {
    const int c = blockIdx.y;
    const float* xr = x + (size_t) c * T;
    float* yr = y + (size_t) c * T;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += blockDim.x * gridDim.x)
        yr[t] = __fadd_rn(__fmul_rn(xr[t], scale[c]), bias[c]);
}

// Causal Conv1d: F.pad((left_pad, 0)) then conv with padding=0. x [Cin, T], w [Cout, Cin/groups, K] (torch
// layout, row-major), y [Cout, Tout]. Dilation d, stride s, groups g (Cin_per_g = Cin/g, Cout_per_g = Cout/g).
__global__ void k_cconv_f32(const float* x, const float* w, const float* b, float* y, int Cin, int Cout, int T,
                            int Tout, int K, int left_pad, int stride, int dilation, int groups) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Cout * Tout;
         idx += blockDim.x * gridDim.x) {
    const int co = idx / Tout;
    const int to = idx % Tout;
    const int cpg = Cout / groups, ipg = Cin / groups;
    const int g = co / cpg;
    const int ci_in = g * ipg;
    const int wi = co % cpg;
    const int t0 = to * stride - left_pad;
    float acc = 0.f;
    for (int ci = 0; ci < ipg; ++ci) {
        const float* xr = x + (size_t) (ci_in + ci) * T;
        const float* wr = w + ((size_t) co * ipg + ci) * K;
        for (int kk = 0; kk < K; ++kk) {
            const int t = t0 + kk * dilation;
            if (t < 0 || t >= T) continue;
            acc = __fadd_rn(acc, __fmul_rn(xr[t], wr[kk]));
        }
    }
    if (b) acc = __fadd_rn(acc, b[co]);
    y[(size_t) co * Tout + to] = acc;
    }
}

// Causal ConvTranspose1d with the base convT at padding=0/output_padding=0 and the right side trimmed by
// `trim` (= 2*causal_pad - output_pad), so each block multiplies the length by exactly stride when trim=stride.
// x [Cin, L], w [Cin, Cout/groups, K] (torch convT layout), y [Cout, keep].
__global__ void k_ctranspose_f32(const float* x, const float* w, const float* b, float* y, int Cin, int Cout, int L,
                                 int keep, int K, int stride, int groups, int trim) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Cout * keep; idx += blockDim.x * gridDim.x) {
    const int co = idx / keep;
    const int to = idx % keep;
    const int cpg = Cout / groups, ipg = Cin / groups;
    const int g = co / cpg;
    const int wi = co % cpg;
    float acc = 0.f;
    for (int ci = 0; ci < ipg; ++ci) {
        const int cin = g * ipg + ci;
        const float* xr = x + (size_t) cin * L;
        const float* wr = w + ((size_t) cin * cpg + wi) * K;
        for (int kk = 0; kk < K; ++kk) {
            const int diff = to - kk;
            if (diff < 0 || diff % stride != 0) continue;
            const int t = diff / stride;
            if (t >= L) continue;
            acc = __fadd_rn(acc, __fmul_rn(xr[t], wr[kk]));
        }
    }
    (void) trim;
    if (b) acc = __fadd_rn(acc, b[co]);
    y[(size_t) co * keep + to] = acc;
    }
}

// (rows, cols) -> (cols, rows) transpose of BF16-valued F32 buffers; grid.y iterates the batch.
__global__ void k_transpose_f32(const float* in, float* out, int rows, int cols) {
    const size_t n = (size_t) rows * cols;
    const float* src = in + (size_t) blockIdx.y * n;
    float* dst = out + (size_t) blockIdx.y * n;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) blockDim.x * gridDim.x)
        dst[(size_t) (i % cols) * rows + (i / cols)] = src[i];
}

// Add the residual of a matching-shape tensor: y = x + r (F32, torch add order).
__global__ void k_add_tensors_f32(const float* a, const float* b, float* y, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        y[i] = __fadd_rn(a[i], b[i]);
}

}  // namespace basalt::models::voxcpm2
