// src/models/fireredtts3/kernels.cuh - CUDA kernels for the FireRedTTS3 speech runtime.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::fireredtts3 {

constexpr float kPi = 3.14159265358979323846f;

inline int qwen_last_pow2(int n) {
    int p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

// PyTorch Reduce.cuh config for a contiguous last-dimension F32 mean with vectorized input (dim % 4 == 0, dim >= 128).
__host__ __device__ inline int qwen_rms_block_width(int dim, int rows) {
    const int vec_dim = dim / 4;
    const int d0 = vec_dim < 512 ? qwen_last_pow2(vec_dim) : 512;
    const int d1 = rows < 512 ? qwen_last_pow2(rows) : 512;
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
        if (!p) { err = "fireredtts3: cudaMalloc failed"; return false; }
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

__global__ void k_add_f32(float* a, const float* b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        a[i] += b[i];
}

__global__ void k_set_zero_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = 0.f;
}

__global__ void k_mul_scalar_f32(float* x, float s, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] *= s;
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

__global__ void k_bias_ct_f32(float* y, const float* b, int C, int T) {
    const int c = blockIdx.y;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += blockDim.x * gridDim.x)
        y[(size_t) c * T + t] += b[c];
}

// Matches PyTorch's vectorized F32 mean reduction tree (Reduce.cuh) for a contiguous dim.
__device__ __forceinline__ float qwen_rms_mean_sq_exact(const float* x, int dim, int bw) {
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

__global__ void k_rmsnorm_rows_f32(const float* x, const float* w, float* y, int rows, int dim, float eps,
                                   int round_bf16 = 0) {
    __shared__ double red[256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) r * dim;
    float* yr = y + (size_t) r * dim;
    double ss = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) ss += (double) xr[i] * (double) xr[i];
    red[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf((float) (red[0] / (double) dim) + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i] * inv;
        if (round_bf16) v = bf16_round_f(v);
        yr[i] = v * w[i];
    }
}

__global__ void k_qwen_rmsnorm_rows_f32(const float* x, const float* w, float* y, int rows, int dim, float eps,
                                        int round_bf16, int bw) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) r * dim;
    float* yr = y + (size_t) r * dim;
    __shared__ float inv_s;
    if (tid == 0) inv_s = rsqrtf(__fadd_rn(qwen_rms_mean_sq_exact(xr, dim, bw), eps));
    __syncthreads();
    const float inv = inv_s;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i] * inv;
        if (round_bf16) v = bf16_round_f(v);
        yr[i] = v * w[i];
    }
}

__global__ void k_layernorm_noaffine_f32(const float* x, float* y, int rows, int dim, float eps) {
    __shared__ double red[256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) r * dim;
    float* yr = y + (size_t) r * dim;
    double mean = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) mean += xr[i];
    red[tid] = mean;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    mean = red[0] / dim;
    double var = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) { const double d = xr[i] - mean; var += d * d; }
    red[tid] = var;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    const float inv = (float) (1.0 / sqrt(red[0] / dim + eps));
    const float mf = (float) mean;
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = (xr[i] - mf) * inv;
}

__global__ void k_silu_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = v / (1.f + expf(-v));
    }
}

__global__ void k_mish_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float sp = v > 20.f ? v : log1pf(expf(v));
        x[i] = v * tanhf(sp);
    }
}

__global__ void k_gelu_tanh_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float k = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.f + tanhf(k));
    }
}

__global__ void k_swiglu_f32(float* gate, const float* up, size_t n, int round_bf16 = 0) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        float a = g / (1.f + expf(-g));
        if (round_bf16) {
            a = bf16_round_f(a);
            gate[i] = bf16_round_f(a * up[i]);
        } else {
            gate[i] = a * up[i];
        }
    }
}

// Non-interleaved (HF Qwen3) per-head Q/K RMSNorm and RoPE; positions reset every seq_len rows.
__global__ void k_qk_norm_rope_f32(float* q, float* k, const float* qw, const float* kw, const float* inv_freq,
                                   int rows, int nh, int nkv, int hd, int seq_len, float theta, float eps,
                                   int cos_bf16, int norm_bf16) {
    const int per_row = nh + nkv;
    const int row = blockIdx.x / per_row;
    const int h = blockIdx.x % per_row;
    const bool is_q = h < nh;
    const int head = is_q ? h : h - nh;
    float* x = (is_q ? q : k) + ((size_t) row * (is_q ? nh : nkv) + (size_t) head) * hd;
    const float* w = is_q ? qw : kw;
    __shared__ float buf[128];
    __shared__ float inv_s;
    const int tid = threadIdx.x;
    if (tid == 0) inv_s = rsqrtf(__fadd_rn(qwen_rms_mean_sq_exact(x, hd, qwen_rms_block_width(hd, rows * (is_q ? nh : nkv))), eps));
    __syncthreads();
    const float inv = inv_s;
    if (tid < hd) {
        float v = x[tid] * inv;
        if (norm_bf16) v = bf16_round_f(v);
        buf[tid] = v * w[tid];
    }
    __syncthreads();
    const int half = hd / 2;
    if (tid < half) {
        const int pos = seq_len > 0 ? (row % seq_len) : row;
        const float ang = (float) pos * inv_freq[tid];
        float c = cosf(ang), s = sinf(ang);
        if (cos_bf16) { c = bf16_round_f(c); s = bf16_round_f(s); }
        const float a = buf[tid], b = buf[tid + half];
        const float ac = __fmul_rn(a, c), bs = __fmul_rn(b, s);
        x[tid] = __fsub_rn(ac, bs);
        x[tid + half] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
    }
}

// Interleaved RoPE (x_transformers FireRedTTS3 DiT/PatchEncoder), base 10000, pos = row % seq_len.
__global__ void k_rope_interleaved_f32(float* x, int rows, int heads, int head_dim, int seq_len) {
    const int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    const int r = rh / heads;
    const int pos = r % seq_len;
    const int half = head_dim / 2;
    float* xr = x + (size_t) rh * head_dim;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float inv_freq = 1.0f / powf(10000.0f, 2.0f * (float) j / (float) head_dim);
        const float ang = (float) pos * inv_freq;
        const float c = cosf(ang), s = sinf(ang);
        const float a = xr[2 * j], b = xr[2 * j + 1];
        xr[2 * j] = a * c - b * s;
        xr[2 * j + 1] = a * s + b * c;
    }
}

__global__ void k_store_kv_f32(const float* k, const float* v, float* kc, float* vc, int rows, int start_pos,
                               int kv_dim) {
    const int r = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_dim; j += blockDim.x * gridDim.x) {
        kc[(size_t) (start_pos + r) * kv_dim + j] = k[(size_t) r * kv_dim + j];
        vc[(size_t) (start_pos + r) * kv_dim + j] = v[(size_t) r * kv_dim + j];
    }
}

// Causal attention over q/k/v sequences (rows grouped batch-major), optional sliding window.
__global__ void k_attn_seq_f32(const float* q, const float* k, const float* v, float* out, int B, int S,
                               int n_heads, int n_kv, int head_dim, float scale, int window) {
    extern __shared__ float sc[];
    const int bh = blockIdx.x;
    const int b = bh / n_heads;
    const int head = bh % n_heads;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int kv_head = head / (n_heads / n_kv);
    const int qdim = n_heads * head_dim;
    const int kv_dim = n_kv * head_dim;
    const float* qr = q + (size_t) (b * S + s) * qdim + (size_t) head * head_dim;
    const int k0 = window > 0 ? (s - window + 1 > 0 ? s - window + 1 : 0) : 0;
    const int nkeys = s - k0 + 1;
    for (int kk = tid; kk < nkeys; kk += blockDim.x) {
        const int kp = k0 + kk;
        const float* kr = k + (size_t) (b * S + kp) * kv_dim + (size_t) kv_head * head_dim;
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
        for (int kk = 0; kk < nkeys; ++kk) {
            const int kp = k0 + kk;
            sum += sc[kk] * v[(size_t) (b * S + kp) * kv_dim + (size_t) kv_head * head_dim + d];
        }
        orow[d] = sum;
    }
}

// PyTorch SDPA math backend for F32 attention values (BF16 inputs already stored as F32):
// q/k are split-scaled by sqrt(scale), BMMs use cuBLAS, softmax replicates softmax_warp_forward.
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

__global__ void k_attn_causal_mask_f32(float* sc, int BNH, int S, int window) {
    const size_t total = (size_t) BNH * S * S;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % (size_t) S);
        const int q = (int) ((i / (size_t) S) % (size_t) S);
        if (k > q || (window > 0 && q - k >= window)) sc[i] = -INFINITY;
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

// Full attention over B sequences of S rows (DiT/PatchEncoder), no causal mask.
__global__ void k_attn_full_f32(const float* q, const float* k, const float* v, float* out, int B, int S,
                                int heads, int head_dim) {
    extern __shared__ float sc[];
    const int bh = blockIdx.x;
    const int s = blockIdx.y;
    const int b = bh / heads;
    const int h = bh % heads;
    const int dim = heads * head_dim;
    const float* qr = q + (size_t) (b * S + s) * dim + (size_t) h * head_dim;
    const float scale = 1.0f / sqrtf((float) head_dim);
    for (int kk = threadIdx.x; kk < S; kk += blockDim.x) {
        const float* kr = k + (size_t) (b * S + kk) * dim + (size_t) h * head_dim;
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        sc[kk] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -3.402823466e+38f;
        for (int kk = 0; kk < S; ++kk) mx = fmaxf(mx, sc[kk]);
        float sum = 0.f;
        for (int kk = 0; kk < S; ++kk) { sc[kk] = expf(sc[kk] - mx); sum += sc[kk]; }
        const float inv = 1.f / sum;
        for (int kk = 0; kk < S; ++kk) sc[kk] *= inv;
    }
    __syncthreads();
    float* orow = out + (size_t) (b * S + s) * dim + (size_t) h * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float sum = 0.f;
        for (int kk = 0; kk < S; ++kk)
            sum += sc[kk] * v[(size_t) (b * S + kk) * dim + (size_t) h * head_dim + d];
        orow[d] = sum;
    }
}

// Single-row per-head Q/K RMSNorm + RoPE for the cached decode step (q/k updated in place, F32 post-rope).
__global__ void k_step_qk_norm_rope_f32(float* q, float* k, const float* qw, const float* kw,
                                        const float* inv_freq, int pos, int nh, int nkv, int hd, float eps,
                                        int cos_bf16, int norm_bf16) {
    __shared__ float s_buf[128];
    __shared__ float inv_s;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int half = hd / 2;
    const bool is_q = blk < nh;
    const int head = is_q ? blk : (blk - nh);
    float* x = (is_q ? q : k) + (size_t) head * hd;
    const float* w = is_q ? qw : kw;
    if (tid == 0) inv_s = rsqrtf(__fadd_rn(qwen_rms_mean_sq_exact(x, hd, qwen_rms_block_width(hd, 1)), eps));
    __syncthreads();
    if (tid < hd) {
        float v = x[tid] * inv_s;
        if (norm_bf16) v = bf16_round_f(v);
        s_buf[tid] = v * w[tid];
    }
    __syncthreads();
    if (tid < half) {
        const float ang = (float) pos * inv_freq[tid];
        float c = cosf(ang), s = sinf(ang);
        if (cos_bf16) { c = bf16_round_f(c); s = bf16_round_f(s); }
        const float a = s_buf[tid], b = s_buf[tid + half];
        const float ac = __fmul_rn(a, c), bs = __fmul_rn(b, s);
        x[tid] = __fsub_rn(ac, bs);
        x[tid + half] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
    }
}

// Pack single-row decode Q/K/V for PyTorch's BF16 SDPA math backend (BF16 round, F32 upcast, sqrt scale split).
__global__ void k_attn_pack_q_bf16_f32(const float* q, float* out, int nh, int hd, float scale) {
    const int total = nh * hd;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        const int d = i % hd, h = i / hd;
        out[i] = __fmul_rn(bf16_round_f(q[h * hd + d]), scale);
    }
}

// Layout [head][key][d] so cuBLAS dispatches the same gemvNSP path as PyTorch's q @ k^T.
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

__global__ void k_gather_table_f32(const float* table, const int32_t* ids, float* out, int n, int dim) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int id = ids[r];
    for (int d = blockIdx.y * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.y)
        out[(size_t) r * dim + d] = (id >= 0) ? table[(size_t) id * dim + d] : 0.f;
}

__global__ void k_gather_table_one_f32(const float* table, int id, float* out, int dim) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        out[d] = table[(size_t) id * dim + d];
}

__global__ void k_scatter_rows_f32(float* dst, const float* src, const int32_t* pos, int n, int dim) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int p = pos[r];
    for (int d = blockIdx.y * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.y)
        dst[(size_t) p * dim + d] = src[(size_t) r * dim + d];
}

__global__ void k_split_chunk_f32(const float* src, float* dst, int rows, int src_stride, int offset, int len) {
    const int r = blockIdx.y;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < len; d += blockDim.x * gridDim.x)
        dst[(size_t) r * len + d] = src[(size_t) r * src_stride + offset + d];
}

// y = x * (1 + scale[batch]) + shift[batch], row batch = row / seq_len.
__global__ void k_modulate_f32(const float* x, const float* shift, const float* scale, float* y, int rows, int dim,
                               int seq_len) {
    const int r = blockIdx.y;
    const int b = seq_len > 0 ? r / seq_len : r;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        y[(size_t) r * dim + d] = x[(size_t) r * dim + d] * (1.f + scale[(size_t) b * dim + d]) +
                                  shift[(size_t) b * dim + d];
}

// x += gate[batch] * src, row batch = row / seq_len.
__global__ void k_gated_add_f32(float* x, const float* src, const float* gate, int rows, int dim, int seq_len) {
    const int r = blockIdx.y;
    const int b = seq_len > 0 ? r / seq_len : r;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        x[(size_t) r * dim + d] += gate[(size_t) b * dim + d] * src[(size_t) r * dim + d];
}

// PatchEncoder input: projected [B*4, H] latents plus CLS -> [B, 5, H].
__global__ void k_pack_patch_encoder_inputs(const float* proj, const float* cls, float* out, int B, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) B * 5 * H;
    if (idx >= total) return;
    const int d = (int) (idx % (size_t) H);
    const size_t row = idx / (size_t) H;
    const int b = (int) (row / 5);
    const int j = (int) (row % 5);
    out[idx] = (j == 0) ? cls[d] : proj[((size_t) b * 4 + (size_t) (j - 1)) * H + d];
}

__global__ void k_extract_cls_rows_f32(const float* x, float* out, int B, int out_dim, int in_dim) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) B * out_dim) return;
    const int b = (int) (idx / (size_t) out_dim);
    const int d = (int) (idx % (size_t) out_dim);
    out[idx] = x[(size_t) (b * 5) * in_dim + d];
}

__global__ void k_pack_downsample_f32(const float* h, const float* cls, float* out, int N, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * 3 * H;
    if (idx >= total) return;
    const int d = (int) (idx % (size_t) H);
    const size_t row = idx / (size_t) H;
    const int i = (int) (row / 3);
    const int j = (int) (row % 3);
    out[idx] = j < 2 ? h[(size_t) (2 * i + j) * H + d] : cls[d];
}

__global__ void k_extract_downsample_cls_f32(const float* x, float* out, int N, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) N * H) return;
    const int i = (int) (idx / (size_t) H);
    const int d = (int) (idx % (size_t) H);
    out[idx] = x[(size_t) (i * 3 + 2) * H + d];
}

// Channel-last shift for a 3-tap convolution: shifted[b,s,c] = x[b, s+k-pad, c] or 0.
__global__ void k_conv_shift_sc_f32(const float* x, float* y, int B, int S, int Cin, int k, int pad) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) B * S * Cin;
    if (idx >= total) return;
    const int c = (int) (idx % (size_t) Cin);
    const size_t row = idx / (size_t) Cin;
    const int s = (int) (row % (size_t) S);
    const int b = (int) (row / (size_t) S);
    const int src_s = s + k - pad;
    y[idx] = (src_s >= 0 && src_s < S) ? x[((size_t) b * S + src_s) * Cin + c] : 0.f;
}

__global__ void k_conv_repack_f32(const float* src, float* dst, int cin, int cout, int k, size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int ic = (int) (idx % (size_t) cin);
    const size_t t = idx / (size_t) cin;
    const int oc = (int) (t % (size_t) cout);
    const int kk = (int) (t / (size_t) cout);
    dst[((size_t) kk * cout + oc) * cin + ic] = src[((size_t) oc * cin + ic) * k + kk];
}

__global__ void k_flow_combine_update_f32(const float* v0, const float* v1, float* xt_last, float cfg, float dt,
                                         int n) {
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (size_t) n;
         idx += (size_t) gridDim.x * blockDim.x) {
        const float guided = (1.0f + cfg) * v0[idx] - cfg * v1[idx];
        xt_last[idx] += dt * guided;
    }
}

// Build DiT input: [2, S, latent + cond_ch] from xt [S,latent], cond [S,cond_ch]; the CFG row zeroes cond.
__global__ void k_pack_dit_input_f32(float* x_in, const float* xt, const float* cond, int S, int latent,
                                     int cond_ch) {
    const size_t total = (size_t) 2 * S * (latent + cond_ch);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int ch = (int) (idx % (size_t) (latent + cond_ch));
        const size_t row = idx / (size_t) (latent + cond_ch);
        const int r = (int) (row % (size_t) S);
        const int b = (int) (row / (size_t) S);
        if (ch < latent)
            x_in[idx] = xt[(size_t) r * latent + ch];
        else
            x_in[idx] = b == 0 ? cond[(size_t) r * cond_ch + (ch - latent)] : 0.f;
    }
}

__global__ void k_history_shift_append_f32(float* hist, const float* one, int history_len, int patch_rows, int dim) {
    const size_t total = (size_t) history_len * dim;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / (size_t) dim);
        const int d = (int) (idx % (size_t) dim);
        if (r < history_len - patch_rows)
            hist[idx] = hist[(size_t) (r + patch_rows) * dim + d];
        else
            hist[idx] = one[(size_t) (r - (history_len - patch_rows)) * dim + d];
    }
}

__global__ void k_cond_ring_append_f32(float* ring, const float* rows, int ring_rows, int add, int start, int dim) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) ring_rows * dim;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) dim);
    const int d = (int) (idx % (size_t) dim);
    if (r < add) ring[idx] = rows[(size_t) (start + r) * dim + d];
}

__global__ void k_cond_ring_shift_f32(float* ring, int ring_rows, int shift, int dim) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) ring_rows * dim;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) dim);
    const int d = (int) (idx % (size_t) dim);
    if (r < ring_rows - shift) ring[idx] = ring[(size_t) (r + shift) * dim + d];
}

__global__ void k_bn_ct_f32(const float* x, const float* w, const float* b, const float* mean, const float* var,
                            float* y, int C, int T, float eps, int relu) {
    const size_t n = (size_t) C * T;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / (size_t) T);
        const float v = (x[i] - mean[c]) * rsqrtf(var[c] + eps) * (w ? w[c] : 1.f) + (b ? b[c] : 0.f);
        y[i] = (relu && v < 0.f) ? 0.f : v;
    }
}

__global__ void k_bn2d_relu_f32(const float* x, const float* w, const float* b, const float* mean, const float* var,
                                float* y, int C, int HW, float eps, int relu) {
    const size_t n = (size_t) C * HW;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / (size_t) HW);
        const float v = (x[i] - mean[c]) * rsqrtf(var[c] + eps) * w[c] + b[c];
        y[i] = (relu && v < 0.f) ? 0.f : v;
    }
}

__global__ void k_conv2d_f32(const float* x, int Cin, int Hin, int Win, const float* w, const float* b, float* y,
                             int Cout, int Hout, int Wout, int kh, int kw, int sh, int sw, int ph, int pw) {
    const size_t total = (size_t) Cout * Hout * Wout;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int ow = (int) (idx % (size_t) Wout);
        const size_t t1 = idx / (size_t) Wout;
        const int oh = (int) (t1 % (size_t) Hout);
        const int oc = (int) (t1 / (size_t) Hout);
        float sum = b ? b[oc] : 0.f;
        for (int ic = 0; ic < Cin; ++ic) {
            for (int ky = 0; ky < kh; ++ky) {
                const int ih = oh * sh + ky - ph;
                if (ih < 0 || ih >= Hin) continue;
                for (int kx = 0; kx < kw; ++kx) {
                    const int iw = ow * sw + kx - pw;
                    if (iw < 0 || iw >= Win) continue;
                    sum += w[((((size_t) oc * Cin + ic) * kh + ky) * kw + kx)] *
                           x[(((size_t) ic * Hin + ih) * Win + iw)];
                }
            }
        }
        y[idx] = sum;
    }
}

__global__ void k_conv1d_ct_f32(const float* x, int Cin, int T, const float* w, const float* b, float* y, int Cout,
                                int K, int pad, int stride, int dilation) {
    const int Tout = (T + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
    const size_t total = (size_t) Cout * Tout;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx % (size_t) Tout);
        const int co = (int) (idx / (size_t) Tout);
        float sum = b ? b[co] : 0.f;
        for (int ci = 0; ci < Cin; ++ci) {
            for (int k = 0; k < K; ++k) {
                const int ti = t * stride + k * dilation - pad;
                if (ti < 0 || ti >= T) continue;
                sum += w[(((size_t) co * Cin + ci) * K + k)] * x[(size_t) ci * T + ti];
            }
        }
        y[idx] = sum;
    }
}

__global__ void k_row_mean_full_f32(const float* x, float* mean, int C, int T) {
    __shared__ double red[256];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    double s = 0.0;
    for (int t = tid; t < T; t += blockDim.x) s += (double) x[(size_t) c * T + t];
    red[tid] = s;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) { if (tid < sh) red[tid] += red[tid + sh]; __syncthreads(); }
    if (tid == 0) mean[c] = (float) (red[0] / (double) T);
}

__global__ void k_row_mean_std_f32(const float* x, float* stats, int C, int T) {
    __shared__ double red[256];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    double mean = 0.0;
    for (int t = tid; t < T; t += blockDim.x) mean += (double) x[(size_t) c * T + t];
    red[tid] = mean;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) { if (tid < sh) red[tid] += red[tid + sh]; __syncthreads(); }
    mean = red[0] / (double) T;
    double var = 0.0;
    for (int t = tid; t < T; t += blockDim.x) {
        const double d = (double) x[(size_t) c * T + t] - mean;
        var += d * d;
    }
    red[tid] = var;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) { if (tid < sh) red[tid] += red[tid + sh]; __syncthreads(); }
    if (tid == 0) {
        stats[c] = (float) mean;
        stats[C + c] = (float) sqrt(red[0] / (double) (T > 1 ? T - 1 : 1));
    }
}

// PyTorch avg_pool1d(ceil_mode=True) partial tail average (divisor is the actual window length).
__global__ void k_seg_means_f32(const float* x, float* seg, int C, int T, int Nseg) {
    const int c = blockIdx.x;
    const int s = blockIdx.y;
    const int start = s * 100;
    const int end = min(start + 100, T);
    __shared__ double red[128];
    const int tid = threadIdx.x;
    double acc = 0.0;
    for (int t = start + tid; t < end; t += blockDim.x) acc += (double) x[(size_t) c * T + t];
    red[tid] = acc;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) { if (tid < sh) red[tid] += red[tid + sh]; __syncthreads(); }
    if (tid == 0) seg[(size_t) c * Nseg + s] = (float) (red[0] / (double) (end - start));
}

__global__ void k_cam_ctx_f32(const float* mean, const float* seg, float* ctx, int C, int Nseg) {
    const size_t n = (size_t) C * Nseg;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / (size_t) Nseg);
        ctx[i] = mean[c] + seg[i];
    }
}

__global__ void k_cam_mul_f32(const float* local, const float* gate, float* out, int T, int Nseg) {
    const size_t n = (size_t) 32 * T;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / (size_t) T);
        const int t = (int) (i % (size_t) T);
        out[i] = local[i] * gate[(size_t) c * Nseg + t / 100];
    }
}

__global__ void k_relu_inplace_f32(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        if (x[i] < 0.f) x[i] = 0.f;
}

__global__ void k_sigmoid_inplace_f32(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = 1.f / (1.f + expf(-x[i]));
}

__global__ void k_concat_channels_f32(const float* a, int Ca, const float* b, int Cb, float* y, int T) {
    const int C = Ca + Cb;
    const size_t n = (size_t) C * T;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / (size_t) T);
        const int t = (int) (i % (size_t) T);
        y[i] = c < Ca ? a[(size_t) c * T + t] : b[(size_t) (c - Ca) * T + t];
    }
}

// PyTorch CUDA multinomial(n_sample=1) samples an exponential race: argmax(prob / E) with
// E = -__logf(curand_uniform(philox(seed, subsequence=token, offset=4*block))). ids is ascending.
__global__ void k_text_multinomial_f32(const int32_t* ids, const float* probs, int n, uint64_t seed,
                                       uint64_t block, int32_t* out) {
    uint32_t best_id = 0;
    float best = -1.0f;
    for (int j = 0; j < n; ++j) {
        const uint32_t seq = (uint32_t) ids[j];
        uint32_t x0 = (uint32_t) block, x1 = (uint32_t) (block >> 32), x2 = seq, x3 = 0u;
        uint32_t k0 = (uint32_t) seed, k1 = (uint32_t) (seed >> 32);
        for (int r = 0; r < 10; ++r) {
            const uint32_t lo0 = 0xD2511F53u * x0;
            const uint32_t hi0 = __umulhi(0xD2511F53u, x0);
            const uint32_t lo1 = 0xCD9E8D57u * x2;
            const uint32_t hi1 = __umulhi(0xCD9E8D57u, x2);
            const uint32_t n0 = hi1 ^ x1 ^ k0, n2 = hi0 ^ x3 ^ k1;
            x0 = n0; x1 = lo1; x2 = n2; x3 = lo0;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const float inv = 2.3283064365386963e-10f;
        const float u = (float) x0 * inv + inv * 0.5f;
        const float eps = 1.1920928955078125e-07f;
        const float e = u >= 1.0f - eps * 0.5f ? eps * 0.5f : -__logf(u);
        const float score = probs[j] / e;
        if (score > best) { best = score; best_id = (uint32_t) ids[j]; }
    }
    *out = (int32_t) best_id;
}

}  // namespace basalt::models::fireredtts3
