// src/models/qwen3tts/runtime.cu - Qwen3-TTS 12Hz inference on CUDA: text prompt, Talker, code predictor,
// 12Hz speech tokenizer decoder.
#include "runtime.hpp"

#include "pack.hpp"

#include "basalt/platform/memory.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace basalt::models::qwen3tts {
namespace {

constexpr float kRmsEps = 1e-6f;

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

// Process-wide device scratch pool: temporary Bufs are reused across layers and requests instead of
// calling cudaMalloc/cudaFree on every convolution and every synthesis.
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
        if (!p) { err = "qwen3tts: cudaMalloc failed"; return false; }
        bytes = got;
        return true;
    }
    float* f() const { return reinterpret_cast<float*>(p); }
    uint16_t* u16() const { return reinterpret_cast<uint16_t*>(p); }
    uint8_t* u8() const { return reinterpret_cast<uint8_t*>(p); }
    void swap(Buf& o) { std::swap(p, o.p); std::swap(bytes, o.bytes); }
};

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// M=1 linear with BF16 weights expanded to F32 on the fly: y[r] = w[r] . x (+ bias).
// The BF16 weights are the exact values stored in the F32 copies, so this keeps the F32 math while
// halving weight bandwidth and avoiding cuBLAS launch overhead for single-row decode.
__global__ void k_gemv_bf16_f32(const float* x, const float* x_partner, const float* norm_w, float eps,
                                const uint16_t* w0, int n0, const uint16_t* w1, int n1,
                                const uint16_t* w2, int n2, const float* bias, float* y, int K, int accumulate) {
    extern __shared__ float xs[];
    __shared__ double red[256];
    const int tid = threadIdx.x;
    const int K4 = K >> 2;
    // Store x in four planes so each lane's 4-wide weight load reads conflict-free shared banks.
    if (norm_w) {
        double ss = 0.0;
        for (int i = tid; i < K; i += blockDim.x) ss += (double) x[i] * (double) x[i];
        red[tid] = ss;
        __syncthreads();
        for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
            if (tid < sh) red[tid] += red[tid + sh];
            __syncthreads();
        }
        const float inv = (float) (1.0 / sqrt(red[0] / (double) K + (double) eps));
        for (int j = tid; j < K4; j += blockDim.x) {
            const int base = j * 4;
            xs[j] = x[base] * inv * norm_w[base];
            xs[K4 + j] = x[base + 1] * inv * norm_w[base + 1];
            xs[2 * K4 + j] = x[base + 2] * inv * norm_w[base + 2];
            xs[3 * K4 + j] = x[base + 3] * inv * norm_w[base + 3];
        }
    } else if (x_partner) {
        for (int j = tid; j < K4; j += blockDim.x) {
            const int base = j * 4;
            for (int p = 0; p < 4; ++p) {
                const float g = x[base + p];
                xs[p * K4 + j] = (g / (1.f + expf(-g))) * x_partner[base + p];
            }
        }
    } else {
        for (int j = tid; j < K4; j += blockDim.x) {
            const int base = j * 4;
            xs[j] = x[base];
            xs[K4 + j] = x[base + 1];
            xs[2 * K4 + j] = x[base + 2];
            xs[3 * K4 + j] = x[base + 3];
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int N = n0 + n1 + n2;
    const int wid = blockIdx.x * 8 + warp;
    if (wid >= N) return;
    const uint16_t* w;
    int row;
    if (wid < n0) {
        w = w0;
        row = wid;
    } else if (wid < n0 + n1) {
        w = w1;
        row = wid - n0;
    } else {
        w = w2;
        row = wid - n0 - n1;
    }
    const uint16_t* wr = w + (size_t) row * K;
    float acc = 0.f;
    const uint64_t* wr4 = reinterpret_cast<const uint64_t*>(wr);
    int j = lane;
    for (; j + 96 < K4; j += 128) {
        const uint64_t v0 = wr4[j];
        const uint64_t v1 = wr4[j + 32];
        const uint64_t v2 = wr4[j + 64];
        const uint64_t v3 = wr4[j + 96];
        const int j0 = j, j1 = j + 32, j2 = j + 64, j3 = j + 96;
        acc += bf2f((uint16_t) (v0 & 0xffffu)) * xs[j0] + bf2f((uint16_t) ((v0 >> 16) & 0xffffu)) * xs[K4 + j0] +
               bf2f((uint16_t) ((v0 >> 32) & 0xffffu)) * xs[2 * K4 + j0] +
               bf2f((uint16_t) (v0 >> 48)) * xs[3 * K4 + j0];
        acc += bf2f((uint16_t) (v1 & 0xffffu)) * xs[j1] + bf2f((uint16_t) ((v1 >> 16) & 0xffffu)) * xs[K4 + j1] +
               bf2f((uint16_t) ((v1 >> 32) & 0xffffu)) * xs[2 * K4 + j1] +
               bf2f((uint16_t) (v1 >> 48)) * xs[3 * K4 + j1];
        acc += bf2f((uint16_t) (v2 & 0xffffu)) * xs[j2] + bf2f((uint16_t) ((v2 >> 16) & 0xffffu)) * xs[K4 + j2] +
               bf2f((uint16_t) ((v2 >> 32) & 0xffffu)) * xs[2 * K4 + j2] +
               bf2f((uint16_t) (v2 >> 48)) * xs[3 * K4 + j2];
        acc += bf2f((uint16_t) (v3 & 0xffffu)) * xs[j3] + bf2f((uint16_t) ((v3 >> 16) & 0xffffu)) * xs[K4 + j3] +
               bf2f((uint16_t) ((v3 >> 32) & 0xffffu)) * xs[2 * K4 + j3] +
               bf2f((uint16_t) (v3 >> 48)) * xs[3 * K4 + j3];
    }
    for (; j < K4; j += 32) {
        const uint64_t v = wr4[j];
        acc += bf2f((uint16_t) (v & 0xffffu)) * xs[j] + bf2f((uint16_t) ((v >> 16) & 0xffffu)) * xs[K4 + j] +
               bf2f((uint16_t) ((v >> 32) & 0xffffu)) * xs[2 * K4 + j] +
               bf2f((uint16_t) (v >> 48)) * xs[3 * K4 + j];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const float v = bias ? acc + bias[wid] : acc;
        y[wid] = accumulate ? y[wid] + v : v;
    }
}

// Per-head Q/K RMSNorm + RoPE in one launch (HD = 128).
__global__ void k_qk_norm_rope_f32(float* q, float* k, const float* qw, const float* kw, int rows, int nh, int nkv,
                                   int hd, int start_pos, float theta, float eps) {
    const int per_row = nh + nkv;
    const int row = blockIdx.x / per_row;
    const int h = blockIdx.x % per_row;
    const bool is_q = h < nh;
    const int head = is_q ? h : h - nh;
    float* x = (is_q ? q : k) + ((size_t) row * (is_q ? nh : nkv) + (size_t) head) * hd;
    const float* w = is_q ? qw : kw;
    __shared__ double red[128];
    __shared__ float buf[128];
    const int tid = threadIdx.x;
    double ss = 0.0;
    if (tid < hd) ss = (double) x[tid] * (double) x[tid];
    red[tid] = ss;
    __syncthreads();
    for (int sh = 64; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    const float inv = (float) (1.0 / sqrt(red[0] / (double) hd + (double) eps));
    if (tid < hd) buf[tid] = x[tid] * inv * w[tid];
    __syncthreads();
    const int half = hd / 2;
    if (tid < half) {
        const float ang = (float) (start_pos + row) * powf(theta, -2.0f * (float) tid / (float) hd);
        const float c = cosf(ang), s = sinf(ang);
        const float a = buf[tid], b = buf[tid + half];
        x[tid] = a * c - b * s;
        x[tid + half] = b * c + a * s;
    }
}

__global__ void k_silu_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = v / (1.f + expf(-v));
    }
}

__global__ void k_swiglu_f32(float* gate, const float* up, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        gate[i] = (g / (1.f + expf(-g))) * up[i];
    }
}

__global__ void k_conv_repack_f32(const float* src, float* dst, int cin, int cout, int k, int transpose,
                                size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int ic = (int) (idx % (size_t) cin);
    const size_t t = idx / (size_t) cin;
    const int oc = (int) (t % (size_t) cout);
    const int kk = (int) (t / (size_t) cout);
    const size_t r = transpose ? (((size_t) ic * cout + oc) * k + kk) : (((size_t) oc * cin + ic) * k + kk);
    dst[idx] = src[r];
}

__global__ void k_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = bf2f(src[i]);
}

__global__ void k_add_f32(float* a, const float* b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        a[i] += b[i];
}

__global__ void k_copy_f32(const float* src, float* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_bias_f32(float* y, const float* b, int rows, int cols) {
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x)
        y[(size_t) r * cols + c] += b[c];
}

__global__ void k_rmsnorm_rows_f32(const float* x, const float* w, float* y, int rows, int dim, float eps) {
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
    const float inv = (float) (1.0 / sqrt(red[0] / (double) dim + (double) eps));
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void k_rmsnorm_heads_inplace_f32(float* x, const float* w, int rows_heads, int dim, float eps) {
    __shared__ double red[128];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    float* xr = x + (size_t) r * dim;
    double ss = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) ss += (double) xr[i] * (double) xr[i];
    red[tid] = ss;
    __syncthreads();
    for (int s = (int) blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = (float) (1.0 / sqrt(red[0] / (double) dim + (double) eps));
    for (int i = tid; i < dim; i += blockDim.x) xr[i] = xr[i] * inv * w[i];
}

__global__ void k_rope_f32(float* x, int rows, int heads, int head_dim, int start_pos, float theta) {
    const int rh = blockIdx.x;
    const int r = rh / heads;
    const int h = rh % heads;
    const int half = head_dim / 2;
    const int pos = start_pos + r;
    float* xr = x + (size_t) rh * head_dim;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float inv_freq = powf(theta, -2.0f * (float) j / (float) head_dim);
        const float ang = (float) pos * inv_freq;
        const float c = cosf(ang), s = sinf(ang);
        const float a = xr[j], b = xr[j + half];
        xr[j] = a * c - b * s;
        xr[j + half] = b * c + a * s;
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

// q: [rows, n_heads * head_dim]; out: same shape. Causal attention over kc/vc rows 0..pos (window 0: all).
__global__ void k_attn_causal_f32(const float* q, const float* kc, const float* vc, float* out, int rows,
                                  int start_pos, int n_heads, int n_kv, int head_dim, float scale, int window) {
    extern __shared__ float sc[];
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = start_pos + row;
    const int kv_head = head / (n_heads / n_kv);
    const int qdim = n_heads * head_dim;
    const int kv_dim = n_kv * head_dim;
    const float* qr = q + (size_t) row * qdim + (size_t) head * head_dim;
    const int k0 = window > 0 ? (pos - window + 1 > 0 ? pos - window + 1 : 0) : 0;
    const int nkeys = pos - k0 + 1;
    for (int k = tid; k < nkeys; k += blockDim.x) {
        const int kp = k0 + k;
        const float* kr = kc + (size_t) kp * kv_dim + (size_t) kv_head * head_dim;
        float s = 0.f;
        for (int d = 0; d < head_dim; ++d) s += qr[d] * kr[d];
        sc[k] = s * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -INFINITY;
        for (int k = 0; k < nkeys; ++k) mx = fmaxf(mx, sc[k]);
        float sum = 0.f;
        for (int k = 0; k < nkeys; ++k) { sc[k] = expf(sc[k] - mx); sum += sc[k]; }
        const float inv = 1.f / sum;
        for (int k = 0; k < nkeys; ++k) sc[k] *= inv;
    }
    __syncthreads();
    float* orow = out + (size_t) row * qdim + (size_t) head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < nkeys; ++k) {
            const int kp = k0 + k;
            s += sc[k] * vc[(size_t) kp * kv_dim + (size_t) kv_head * head_dim + d];
        }
        orow[d] = s;
    }
}

__global__ void k_gather_bf16_rows(const uint16_t* table, const int32_t* ids, float* out, int n, int dim) {
    const int r = blockIdx.x;
    const int id = ids[r];
    const int stride = gridDim.y;
    for (int d = blockIdx.y * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * stride) {
        out[(size_t) r * dim + d] = (id >= 0 && id < n) ? bf2f(table[(size_t) id * dim + d]) : 0.f;
    }
}

__global__ void k_transpose_f32(const float* x, float* y, int C, int T) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < C * T; idx += blockDim.x * gridDim.x) {
        const int c = idx / T, t = idx % T;
        y[(size_t) t * C + c] = x[idx];
    }
}

__global__ void k_set_int(int* dst, int v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = v;
}

__global__ void k_argmax_f32(const float* logits, int n, int* out) {
    __shared__ float sval[256];
    __shared__ int sidx[256];
    const int tid = threadIdx.x;
    float bv = -INFINITY;
    int bi = n;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    sval[tid] = bv;
    sidx[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sval[tid + s] > sval[tid] || (sval[tid + s] == sval[tid] && sidx[tid + s] < sidx[tid])) {
                sval[tid] = sval[tid + s];
                sidx[tid] = sidx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out = sidx[0];
}

__global__ void k_gather_bf16_tok_f32(const uint16_t* table, const int* tok_ptr, float* out, int dim) {
    const int id = *tok_ptr;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        out[d] = bf2f(table[(size_t) id * dim + d]);
}

__global__ void k_gather_bf16_one_f32(const uint16_t* table, int id, float* out, int dim) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        out[d] = bf2f(table[(size_t) id * dim + d]);
}

struct FrameEmbArg {
    const uint16_t* t[16];
    int ids[16];
};

__global__ void k_frame_row_f32(FrameEmbArg a, const float* trail, float* out, int dim) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x) {
        float v = trail[d];
        for (int j = 0; j < 16; ++j) v += bf2f(a.t[j][(size_t) a.ids[j] * dim + d]);
        out[d] = v;
    }
}

// Single-row decode attention with fused per-head Q/K RMSNorm + RoPE and KV-cache update.
__global__ void k_attn_decode_norm_rope_f32(const float* q, const float* k, const float* v, const float* qw,
                                            const float* kw, float* kc, float* vc, float* out, const int* pos_ptr,
                                            int nh, int nkv, int hd, float scale, float theta, float eps) {
    extern __shared__ float smem[];
    __shared__ double red[128];
    const int start_pos = *pos_ptr;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int group = nh / nkv;
    const int kv_head = head / group;
    const int kv_dim = nkv * hd;
    const float* qr = q + (size_t) head * hd;
    const float* kr = k + (size_t) kv_head * hd;
    const float* vr = v + (size_t) kv_head * hd;
    float* s_q = smem;
    float* s_k = smem + hd;
    float* sc = smem + 2 * hd;
    double ss = 0.0;
    if (tid < hd) ss = (double) qr[tid] * (double) qr[tid];
    red[tid] = ss;
    __syncthreads();
    for (int sh = (hd >> 1); sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    const float invq = (float) (1.0 / sqrt(red[0] / (double) hd + (double) eps));
    if (tid < hd) s_q[tid] = qr[tid] * invq * qw[tid];
    __syncthreads();
    ss = 0.0;
    if (tid < hd) ss = (double) kr[tid] * (double) kr[tid];
    red[tid] = ss;
    __syncthreads();
    for (int sh = (hd >> 1); sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    const float invk = (float) (1.0 / sqrt(red[0] / (double) hd + (double) eps));
    if (tid < hd) s_k[tid] = kr[tid] * invk * kw[tid];
    __syncthreads();
    const int half = hd / 2;
    if (tid < half) {
        const float ang = (float) start_pos * powf(theta, -2.0f * (float) tid / (float) hd);
        const float c = cosf(ang), s = sinf(ang);
        const float qa = s_q[tid], qb = s_q[tid + half];
        s_q[tid] = qa * c - qb * s;
        s_q[tid + half] = qb * c + qa * s;
        const float ka = s_k[tid], kb = s_k[tid + half];
        s_k[tid] = ka * c - kb * s;
        s_k[tid + half] = kb * c + ka * s;
    }
    __syncthreads();
    if (head % group == 0 && tid < hd) {
        const size_t cache = (size_t) start_pos * kv_dim + (size_t) kv_head * hd + tid;
        kc[cache] = s_k[tid];
        vc[cache] = vr[tid];
    }
    const int nkeys = start_pos + 1;
    for (int kk = tid; kk < nkeys; kk += blockDim.x) {
        float s = 0.f;
        if (kk < start_pos) {
            const float* kp = kc + (size_t) kk * kv_dim + (size_t) kv_head * hd;
            for (int d = 0; d < hd; ++d) s += s_q[d] * kp[d];
        } else {
            for (int d = 0; d < hd; ++d) s += s_q[d] * s_k[d];
        }
        sc[kk] = s * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -INFINITY;
        for (int kk = 0; kk < nkeys; ++kk) mx = fmaxf(mx, sc[kk]);
        float sum = 0.f;
        for (int kk = 0; kk < nkeys; ++kk) {
            sc[kk] = expf(sc[kk] - mx);
            sum += sc[kk];
        }
        const float inv = 1.f / sum;
        for (int kk = 0; kk < nkeys; ++kk) sc[kk] *= inv;
    }
    __syncthreads();
    float* orow = out + (size_t) head * hd;
    if (tid < hd) {
        float val = 0.f;
        for (int kk = 0; kk < start_pos; ++kk)
            val += sc[kk] * vc[(size_t) kk * kv_dim + (size_t) kv_head * hd + tid];
        val += sc[start_pos] * vr[tid];
        orow[tid] = val;
    }
}

__global__ void k_layernorm_f32(const float* x, const float* w, const float* b, float* y, int rows, int dim,
                                float eps) {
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
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = (xr[i] - mf) * inv * w[i] + b[i];
}

__global__ void k_gelu_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
    }
}

__global__ void k_snake_f32(float* x, const float* alpha, const float* beta, int C, int T) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < C * T; idx += blockDim.x * gridDim.x) {
        const int c = idx / T;
        const float a = expf(alpha[c]);
        const float b = expf(beta[c]) + 1e-9f;
        const float v = x[idx];
        const float s = sinf(v * a);
        x[idx] = v + (1.f / b) * s * s;
    }
}

__global__ void k_conv1d_bias_f32(float* y, const float* b, int Cout, int T) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Cout * T; idx += blockDim.x * gridDim.x) {
        const int c = idx / T;
        y[idx] = b[c];
    }
}

// Shift-copy: out[c, t] = (t - pad + k in [0,T)) ? in[c, t - pad + k] : 0.
__global__ void k_shift_f32(const float* in, float* out, int C, int T, int k, int pad) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < C * T; idx += blockDim.x * gridDim.x) {
        const int c = idx / T, t = idx % T;
        const int src = t - pad + k;
        out[idx] = (src >= 0 && src < T) ? in[(size_t) c * T + src] : 0.f;
    }
}

__global__ void k_convtranspose_scatter_add_f32(const float* yk, float* out, int Cout, int T, int stride, int k,
                                                int Tout) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Cout * T; idx += blockDim.x * gridDim.x) {
        const int oc = idx / T, t = idx % T;
        const int o = t * stride + k;
        if (o < Tout) out[(size_t) oc * Tout + o] += yk[idx];
    }
}

__global__ void k_convtranspose_bias_f32(float* y, const float* b, int Cout, int Tout) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Cout * Tout; idx += blockDim.x * gridDim.x) {
        const int c = idx / Tout;
        y[idx] = b[c];
    }
}

// Depthwise causal conv1d: weight [C,1,K] as stored, bias [C].
__global__ void k_depthwise_conv1d_causal_f32(const float* w, const float* b, const float* x, float* y, int C, int T,
                                              int K, int dilation, int pad) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < C * T; idx += blockDim.x * gridDim.x) {
        const int c = idx / T, t = idx % T;
        float s = b[c];
        const float* wc = w + (size_t) c * K;
        const float* xc = x + (size_t) c * T;
        for (int k = 0; k < K; ++k) {
            const int src = t - pad + k * dilation;
            if (src >= 0 && src < T) s += wc[k] * xc[src];
        }
        y[idx] = s;
    }
}

__global__ void k_codebook_first_f32(const float* sum, const float* usage, const int32_t* codes, float* out, int T,
                                     int dim) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < dim * T; idx += blockDim.x * gridDim.x) {
        const int d = idx / T, t = idx % T;
        const int c = codes[(size_t) t * 16];
        out[idx] = sum[(size_t) c * dim + d] / fmaxf(usage[c], 1e-5f);
    }
}

__global__ void k_codebook_layer_f32(const float* sum, const float* usage, const int32_t* codes, float* out, int T,
                                     int dim, int group, int add) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < dim * T; idx += blockDim.x * gridDim.x) {
        const int d = idx / T, t = idx % T;
        const int c = codes[(size_t) t * 16 + group];
        const float v = sum[(size_t) c * dim + d] / fmaxf(usage[c], 1e-5f);
        out[idx] = add ? out[idx] + v : v;
    }
}

__global__ void k_codebook_lookup_f32(const float* sum, const float* usage, const int* code_ptr, float* out,
                                      int dim) {
    const int c = *code_ptr;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.x)
        out[d] = sum[(size_t) c * dim + d] / fmaxf(usage[c], 1e-5f);
}

__global__ void k_add_f32_scaled(float* x, const float* y, const float* scale, int dim, int rows) {
    const size_t n = (size_t) dim * rows;
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < n; idx += (size_t) blockDim.x * gridDim.x)
        x[idx] += y[idx] * scale[idx % (size_t) dim];
}

__global__ void k_mul_gamma_f32(float* x, const float* gamma, int dim, int rows) {
    const size_t n = (size_t) dim * rows;
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < n; idx += (size_t) blockDim.x * gridDim.x)
        x[idx] *= gamma[idx % (size_t) dim];
}
// mode: 0 = zero, 1 = reflect, 2 = replicate
__global__ void k_pad1d_f32(const float* x, float* out, int C, int T, int left, int right, int mode) {
    const int Tp = T + left + right;
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) C * Tp;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (idx / (size_t) Tp), tp = (int) (idx % (size_t) Tp);
        int t = tp - left;
        float v = 0.f;
        if (t >= 0 && t < T) v = x[(size_t) c * T + t];
        else if (mode == 1) {
            if (t < 0) t = -t;
            if (t >= T) t = 2 * (T - 1) - t;
            if (t >= 0 && t < T) v = x[(size_t) c * T + t];
        } else if (mode == 2) {
            v = x[(size_t) c * T + (t < 0 ? 0 : T - 1)];
        }
        out[idx] = v;
    }
}

__global__ void k_extract_strided_f32(const float* full, float* y, int Cout, int Tp, int offset, int stride,
                                      int Tout) {
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) Cout * Tout;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (idx / (size_t) Tout), t = (int) (idx % (size_t) Tout);
        y[idx] = full[(size_t) c * Tp + offset + t * stride];
    }
}

__global__ void k_bias_row_f32(float* y, const float* b, int rows, int cols) {
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) rows * cols;
         idx += (size_t) gridDim.x * blockDim.x)
        y[idx] += b[idx / (size_t) cols];
}

__global__ void k_relu_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        if (x[i] < 0.f) x[i] = 0.f;
}

__global__ void k_elu_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        if (v <= 0.f) x[i] = expf(v) - 1.f;
    }
}

__global__ void k_tanh_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = tanhf(x[i]);
}

__global__ void k_sigmoid_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = 1.f / (1.f + expf(-x[i]));
}

__global__ void k_mul_channel_f32(float* x, const float* scale, int C, int T) {
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) C * T;
         idx += (size_t) gridDim.x * blockDim.x)
        x[idx] *= scale[idx / (size_t) T];
}

__global__ void k_channel_stats_f32(const float* x, float* mean, float* stdv, int C, int T, float eps) {
    __shared__ double red[256];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) c * T;
    double s = 0.0;
    for (int t = tid; t < T; t += blockDim.x) s += (double) xr[t];
    red[tid] = s;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    const double mu = red[0] / (double) T;
    double v = 0.0;
    for (int t = tid; t < T; t += blockDim.x) {
        const double d = (double) xr[t] - mu;
        v += d * d;
    }
    __syncthreads();
    red[tid] = v;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    if (tid == 0) {
        mean[c] = (float) mu;
        const double var = red[0] / (double) T;
        stdv[c] = (float) sqrt(var > (double) eps ? var : (double) eps);
    }
}

__global__ void k_fill_asp_cat_f32(const float* x, const float* mean, const float* stdv, float* cat, int C, int T) {
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) C * T;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (idx / (size_t) T);
        cat[idx] = x[idx];
        cat[(size_t) (C + c) * T + idx % (size_t) T] = mean[c];
        cat[(size_t) (2 * C + c) * T + idx % (size_t) T] = stdv[c];
    }
}

__global__ void k_softmax_rows_f32(float* x, int rows, int cols) {
    __shared__ double red[256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    float* xr = x + (size_t) r * cols;
    double mx = -1e300;
    for (int c = tid; c < cols; c += blockDim.x) {
        const double v = xr[c];
        if (v > mx) mx = v;
    }
    red[tid] = mx;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh && red[tid + sh] > red[tid]) red[tid] = red[tid + sh];
        __syncthreads();
    }
    const double mmax = red[0];
    __syncthreads();
    double s = 0.0;
    for (int c = tid; c < cols; c += blockDim.x) {
        const double e = exp((double) xr[c] - mmax);
        xr[c] = (float) e;
        s += e;
    }
    red[tid] = s;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    const double inv = 1.0 / red[0];
    for (int c = tid; c < cols; c += blockDim.x) xr[c] = (float) ((double) xr[c] * inv);
}

__global__ void k_weighted_stats_f32(const float* x, const float* w, float* mean, float* stdv, int C, int T,
                                     float eps) {
    __shared__ double red[256];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) c * T;
    const float* wr = w + (size_t) c * T;
    double s = 0.0;
    for (int t = tid; t < T; t += blockDim.x) s += (double) wr[t] * (double) xr[t];
    red[tid] = s;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    const double mu = red[0];
    double v = 0.0;
    for (int t = tid; t < T; t += blockDim.x) {
        const double d = (double) xr[t] - mu;
        v += (double) wr[t] * d * d;
    }
    __syncthreads();
    red[tid] = v;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    if (tid == 0) {
        mean[c] = (float) mu;
        const double var = red[0];
        stdv[c] = (float) sqrt(var > (double) eps ? var : (double) eps);
    }
}

__global__ void k_res2net_input_f32(const float* x, const float* prev, float* out, int chunk, int C, int T,
                                    int add_prev) {
    const size_t off = (size_t) chunk * C * T;
    const size_t poff = add_prev ? (size_t) (chunk - 1) * C * T : 0;
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) C * T;
         idx += (size_t) gridDim.x * blockDim.x)
        out[idx] = x[off + idx] + (add_prev ? prev[poff + idx] : 0.f);
}

__global__ void k_transpose_tc_to_ct_f32(const float* x, float* y, int T, int C) {
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) T * C;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / (size_t) C), c = (int) (idx % (size_t) C);
        y[(size_t) c * T + t] = x[idx];
    }
}

__global__ void k_vq_build_codebook(const float* sum, const float* usage, float* emb, int rows, int dim, float eps) {
    for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x; idx < (size_t) rows * dim;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (idx / (size_t) dim);
        const float u = usage[c] > eps ? usage[c] : eps;
        emb[idx] = sum[idx] / u;
    }
}

__global__ void k_vq_nearest_f32(const float* x, const float* emb, int* idx_out, int T, int dim, int rows) {
    __shared__ float bidx[256];
    __shared__ float bdist[256];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * dim;
    float best_d = 3.4e38f;
    float best_i = 0.f;
    for (int c = tid; c < rows; c += blockDim.x) {
        const float* er = emb + (size_t) c * dim;
        float d = 0.f;
        for (int k = 0; k < dim; ++k) {
            const float df = xr[k] - er[k];
            d += df * df;
        }
        if (d < best_d) {
            best_d = d;
            best_i = (float) c;
        }
    }
    bidx[tid] = best_i;
    bdist[tid] = best_d;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (bdist[tid + s] < bdist[tid] ||
                (bdist[tid + s] == bdist[tid] && bidx[tid + s] < bidx[tid])) {
                bdist[tid] = bdist[tid + s];
                bidx[tid] = bidx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) idx_out[t] = (int) bidx[0];
}

__global__ void k_vq_subtract_f32(float* x, const float* emb, const int* idx, int T, int dim) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < (size_t) T * dim;
         i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / (size_t) dim), d = (int) (i % (size_t) dim);
        x[i] -= emb[(size_t) idx[t] * dim + d];
    }
}

}  // namespace

// 24 kHz log-mel spectrogram for the Base speaker encoder: torch.stft + librosa Slaney mel basis.
static bool qwen3tts_mel_f32(const float* pcm, int n, std::vector<float>& mel, int& n_mels, int& n_frames,
                             std::string& err) {
    constexpr int kSr = 24000, kNfft = 1024, kHop = 256, kWindow = 1024, kMels = 128;
    constexpr int kPad = (kNfft - kHop) / 2;
    if (n <= kPad || n < 2) {
        err = "qwen3tts: reference audio is too short";
        return false;
    }
    const int padded_len = n + 2 * kPad;
    n_frames = 1 + (padded_len - kNfft) / kHop;
    if (n_frames < 1) {
        err = "qwen3tts: reference audio is too short";
        return false;
    }
    std::vector<float> padded((size_t) padded_len);
    for (int i = 0; i < kPad; ++i) {
        padded[(size_t) i] = pcm[kPad - i];
        padded[(size_t) (kPad + n + i)] = pcm[n - 2 - i];
    }
    std::memcpy(padded.data() + kPad, pcm, (size_t) n * sizeof(float));
    std::vector<float> window((size_t) kWindow);
    for (int i = 0; i < kWindow; ++i)
        window[(size_t) i] = (float) (0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / kWindow));

    // librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000, htk=False, norm="slaney")
    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = (min_log_hz - 0.0) / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    auto hz_to_mel = [&](double f) {
        return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) / logstep : (f - 0.0) / f_sp;
    };
    auto mel_to_hz = [&](double m) {
        return m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : 0.0 + f_sp * m;
    };
    std::vector<double> mel_f((size_t) kMels + 2);
    const double mel_min = hz_to_mel(0.0), mel_max = hz_to_mel(kSr / 2.0);
    for (int i = 0; i < kMels + 2; ++i) mel_f[(size_t) i] = mel_to_hz(mel_min + (mel_max - mel_min) * i / (kMels + 1));
    const int n_freq = 1 + kNfft / 2;
    std::vector<double> fftfreqs((size_t) n_freq);
    for (int k = 0; k < n_freq; ++k) fftfreqs[(size_t) k] = (double) k * kSr / kNfft;
    std::vector<float> basis((size_t) kMels * n_freq, 0.f);
    std::vector<double> fdiff((size_t) kMels + 1);
    for (int i = 0; i < kMels + 1; ++i) fdiff[(size_t) i] = mel_f[(size_t) (i + 1)] - mel_f[(size_t) i];
    for (int m = 0; m < kMels; ++m) {
        const double enorm = 2.0 / (mel_f[(size_t) (m + 2)] - mel_f[(size_t) m]);
        for (int k = 0; k < n_freq; ++k) {
            const double f = fftfreqs[(size_t) k];
            const double lower = (f - mel_f[(size_t) m]) / fdiff[(size_t) m];
            const double upper = (mel_f[(size_t) (m + 2)] - f) / fdiff[(size_t) (m + 1)];
            double w = lower < upper ? lower : upper;
            if (w < 0.0) w = 0.0;
            basis[(size_t) m * n_freq + k] = (float) (w * enorm);
        }
    }

    std::vector<float> spec((size_t) n_freq * n_frames);
    const int N = kNfft;
    std::vector<float> re((size_t) N), im((size_t) N);
    std::vector<float> twc((size_t) N / 2), tws((size_t) N / 2);
    for (int k = 0; k < N / 2; ++k) {
        const double ang = -2.0 * 3.14159265358979323846 * k / N;
        twc[(size_t) k] = (float) std::cos(ang);
        tws[(size_t) k] = (float) std::sin(ang);
    }
    for (int t = 0; t < n_frames; ++t) {
        const int start = t * kHop;
        for (int i = 0; i < N; ++i) {
            re[(size_t) i] = padded[(size_t) (start + i)] * window[(size_t) i];
            im[(size_t) i] = 0.f;
        }
        for (int i = 1, j = 0; i < N; ++i) {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                std::swap(re[(size_t) i], re[(size_t) j]);
                std::swap(im[(size_t) i], im[(size_t) j]);
            }
        }
        for (int len = 2; len <= N; len <<= 1) {
            const int half = len >> 1;
            const int step = N / len;
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; ++j) {
                    const int u = i + j, v2 = u + half;
                    const float wc = twc[(size_t) (j * step)], ws = tws[(size_t) (j * step)];
                    const float tr = re[(size_t) v2] * wc - im[(size_t) v2] * ws;
                    const float ti = re[(size_t) v2] * ws + im[(size_t) v2] * wc;
                    re[(size_t) v2] = re[(size_t) u] - tr;
                    im[(size_t) v2] = im[(size_t) u] - ti;
                    re[(size_t) u] += tr;
                    im[(size_t) u] += ti;
                }
            }
        }
        for (int k = 0; k < n_freq; ++k) {
            const float r = re[(size_t) k], iv = im[(size_t) k];
            spec[(size_t) k * n_frames + t] = std::sqrt(r * r + iv * iv + 1e-9f);
        }
    }
    mel.assign((size_t) kMels * n_frames, 0.f);
    for (int m = 0; m < kMels; ++m) {
        for (int t = 0; t < n_frames; ++t) {
            float acc = 0.f;
            for (int k = 0; k < n_freq; ++k)
                acc += basis[(size_t) m * n_freq + k] * spec[(size_t) k * n_frames + t];
            if (acc < 1e-5f) acc = 1e-5f;
            mel[(size_t) m * n_frames + t] = std::log(acc);
        }
    }
    n_mels = kMels;
    return true;
}

struct Runtime::Impl {
    Pack pack;
    uint8_t* base = nullptr;
    uint64_t base_bytes = 0;
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;
    Buf scratch;

    struct T {
        uint8_t* p = nullptr;
        uint64_t bytes = 0;
        bool bf16 = false;
        int ndim = 0;
        int64_t dim[3] = {0, 0, 0};
    };
    std::unordered_map<std::string, T> ts;

    struct LayerW {
        const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *q, *k, *v, *o, *gate, *up, *down;
        const uint16_t *bq, *bk, *bv, *bo, *bgate, *bup, *bdown;
    };
    std::vector<LayerW> talker_layers, cp_layers;
    const float *talker_final_norm = nullptr;
    const uint16_t *text_embedding = nullptr;
    const uint16_t *codec_embedding = nullptr;
    const float *text_fc1_w = nullptr, *text_fc1_b = nullptr;
    const float *text_fc2_w = nullptr, *text_fc2_b = nullptr;
    const float *codec_head = nullptr;
    const uint16_t *codec_head_bf = nullptr;
    std::vector<const uint16_t*> cp_codec_embedding;
    std::vector<const float*> cp_lm_head;
    std::vector<const uint16_t*> cp_lm_head_bf;
    const float *cp_final_norm = nullptr;
    const float *cp_proj_w = nullptr, *cp_proj_b = nullptr;
    const uint16_t *cp_proj_bf = nullptr;
    std::unordered_map<std::string, Buf*> f32_weights;
    // Last Base reference audio's speaker embedding and tokenizer codes (voice clone reuses a reference).
    std::vector<float> cache_ref_pcm;
    std::vector<float> cache_spk;
    bool has_cache_spk = false;
    std::vector<int32_t> cache_ref_codes;
    int cache_ref_frames = 0;
    bool has_cache_codes = false;
    std::vector<uint16_t> h_codec_emb;
    std::vector<std::vector<uint16_t>> h_cp_emb;

    struct ConvW {
        float* w = nullptr;   // [K][Cout][Cin]
        int cin = 0, cout = 0, k = 0;
    };
    std::unordered_map<std::string, ConvW> convs;
    std::vector<void*> owned;
    std::vector<Buf*> bufs;

    ~Impl() {
        for (auto& kv : f32_weights) delete kv.second;
        for (void* p : owned) cudaFree(p);
        for (Buf* b : bufs) delete b;
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (base) cudaFree(base);
    }

    bool init(std::string& err) {
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
            err = "qwen3tts: cannot create cuBLAS handle";
            return false;
        }
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            err = "qwen3tts: cannot create CUDA stream";
            return false;
        }
        cublasSetStream(blas, stream);
        return true;
    }

    bool load_pack(const std::string& path, std::string& err) {
        if (!pack.open(path, err)) return false;
        const uint64_t host_bytes = pack.gguf.size();
        if (host_bytes == 0) { err = "qwen3tts: empty gguf section"; return false; }
        base_bytes = host_bytes;
        CK(cudaMalloc((void**) &base, (size_t) base_bytes));
        // Stream the gguf section through two pinned staging chunks: reads overlap the H2D copies.
        constexpr uint64_t kChunk = 64ull << 20;
        const size_t stage_bytes = (size_t) std::min<uint64_t>(kChunk, host_bytes) + 4096;
        uint8_t* raw[2] = {nullptr, nullptr};
        uint8_t* stage[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool pinned[2] = {false, false};
        auto release_staging = [&]() {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) cudaEventDestroy(ev[i]);
                if (raw[i]) {
                    if (pinned[i]) cudaFreeHost(raw[i]);
                    else basalt::platform::free_aligned(raw[i]);
                }
                raw[i] = nullptr;
                stage[i] = nullptr;
                ev[i] = nullptr;
                pinned[i] = false;
            }
        };
        // test/constrained-host override: force the pageable staging fallback
        bool use_pinned = std::getenv("BASALT_QWEN3TTS_PAGEABLE_LOAD") == nullptr;
        for (int i = 0; i < 2 && use_pinned; ++i) {
            if (cudaHostAlloc((void**) &raw[i], stage_bytes, cudaHostAllocPortable) != cudaSuccess) {
                use_pinned = false;
                break;
            }
            pinned[i] = true;
            stage[i] = reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(raw[i]) + 4095) & ~(uintptr_t) 4095);
            if (cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) use_pinned = false;
        }
        if (!use_pinned) {
            release_staging();
            for (int i = 0; i < 2; ++i) {
                raw[i] = static_cast<uint8_t*>(basalt::platform::alloc_aligned(stage_bytes, 4096));
                if (!raw[i]) {
                    release_staging();
                    (void) cudaGetLastError();
                    err = "qwen3tts: cannot allocate load staging";
                    return false;
                }
                stage[i] = raw[i];
            }
            (void) cudaGetLastError();
        }
        // cuBLAS initializes its kernels on the first GEMM; run a tiny one on a side stream while the pack streams in.
        int cur_dev = 0;
        (void) cudaGetDevice(&cur_dev);
        std::thread blas_warm([cur_dev] {
            if (cudaSetDevice(cur_dev) != cudaSuccess) return;
            cudaStream_t ws = nullptr;
            if (cudaStreamCreateWithFlags(&ws, cudaStreamNonBlocking) != cudaSuccess) return;
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
                cublasSetStream(h, ws);
                float *a = nullptr, *b = nullptr, *c = nullptr;
                if (cudaMalloc((void**) &a, 16 * 16 * 4) == cudaSuccess &&
                    cudaMalloc((void**) &b, 16 * 16 * 4) == cudaSuccess &&
                    cudaMalloc((void**) &c, 16 * 16 * 4) == cudaSuccess) {
                    const float alpha = 1.f, beta = 0.f;
                    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, a, CUDA_R_32F, 16, b,
                                        CUDA_R_32F, 16, &beta, c, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT);
                    (void) cudaStreamSynchronize(ws);
                }
                if (a) cudaFree(a);
                if (b) cudaFree(b);
                if (c) cudaFree(c);
                cublasDestroy(h);
            }
            cudaStreamDestroy(ws);
        });
        bool ok = true;
        uint64_t done = 0;
        for (int idx = 0; ok && done < host_bytes; ++idx) {
            const int slot = idx & 1;
            const uint64_t len = std::min<uint64_t>(kChunk, host_bytes - done);
            if (use_pinned && idx >= 2) {
                const cudaError_t e = cudaEventSynchronize(ev[slot]);
                if (e != cudaSuccess) {
                    err = std::string("qwen3tts: staging sync failed: ") + cudaGetErrorString(e);
                    ok = false;
                    break;
                }
            }
            if (!core::read_range_at(pack.gguf, done, stage[slot], len, err)) { ok = false; break; }
            const cudaError_t ce =
                use_pinned ? cudaMemcpyAsync(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice, stream)
                           : cudaMemcpy(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                err = std::string("qwen3tts: load copy failed: ") + cudaGetErrorString(ce);
                ok = false;
                break;
            }
            if (use_pinned) {
                const cudaError_t re = cudaEventRecord(ev[slot], stream);
                if (re != cudaSuccess) {
                    err = std::string("qwen3tts: staging event failed: ") + cudaGetErrorString(re);
                    ok = false;
                    break;
                }
            }
            done += len;
        }
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (ok && se != cudaSuccess) {
            err = std::string("qwen3tts: load sync failed: ") + cudaGetErrorString(se);
            ok = false;
        }
        release_staging();
        blas_warm.join();
        if (!ok) return false;
        for (const auto& ti : pack.tensors) {
            T t;
            t.p = base + ti.offset;
            t.bytes = ti.bytes;
            t.bf16 = ti.type == "BF16";
            if (ti.type != "BF16" && ti.type != "F32") {
                err = "qwen3tts: tensor " + ti.name + " has type " + ti.type;
                return false;
            }
            t.ndim = (int) std::min<size_t>(ti.shape.size(), 3);
            for (int i = 0; i < t.ndim; ++i) t.dim[i] = ti.shape[(size_t) i];
            ts.emplace(ti.name, t);
        }
        for (const auto& ti : pack.tensors) {
            if (ti.type != "BF16" ||
                (ti.name.rfind("talker.", 0) != 0 && ti.name.rfind("speaker_encoder.", 0) != 0))
                continue;
            size_t numel = 1;
            for (int64_t d : ti.shape) numel *= (size_t) d;
            Buf* fb = new Buf;
            if (!fb->ensure(numel * 4, err)) { delete fb; return false; }
            k_bf16_to_f32<<<(unsigned) ((numel + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(base + ti.offset), fb->f(), numel);
            f32_weights.emplace(ti.name, fb);
        }
        if (!bind_weights(err)) return false;
        CK(cudaStreamSynchronize(stream));
        return true;
    }

    const T* get(const std::string& name) const {
        const auto it = ts.find(name);
        return it == ts.end() ? nullptr : &it->second;
    }
    const uint16_t* bf16(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const T* t = get(name);
        if (!t || !t->bf16) {
            err = "qwen3tts: missing BF16 tensor " + name;
            return nullptr;
        }
        if ((int) shape.size() != t->ndim) {
            err = "qwen3tts: " + name + " rank mismatch";
            return nullptr;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t->dim[i++] != d) {
                err = "qwen3tts: " + name + " shape mismatch";
                return nullptr;
            }
        }
        return reinterpret_cast<const uint16_t*>(t->p);
    }
    const float* f32w(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const T* t = get(name);
        const auto it = f32_weights.find(name);
        if (!t || it == f32_weights.end()) {
            err = "qwen3tts: missing F32 tensor " + name;
            return nullptr;
        }
        if ((int) shape.size() != t->ndim) {
            err = "qwen3tts: " + name + " rank mismatch";
            return nullptr;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t->dim[i++] != d) {
                err = "qwen3tts: " + name + " shape mismatch";
                return nullptr;
            }
        }
        return it->second->f();
    }
    const float* f32_any(const std::string& name, std::string& err) const {
        const auto it = f32_weights.find(name);
        if (it != f32_weights.end()) return it->second->f();
        const T* t = get(name);
        if (t && !t->bf16) return reinterpret_cast<const float*>(t->p);
        err = "qwen3tts: missing F32 tensor " + name;
        return nullptr;
    }

    const T* f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const T* t = get(name);
        if (!t || t->bf16) {
            err = "qwen3tts: missing F32 tensor " + name;
            return nullptr;
        }
        if ((int) shape.size() != t->ndim) {
            err = "qwen3tts: " + name + " rank mismatch";
            return nullptr;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t->dim[i++] != d) {
                err = "qwen3tts: " + name + " shape mismatch";
                return nullptr;
            }
        }
        return t;
    }

    bool bind_layers(const std::string& prefix, int n, int H, int FF, int NH, int NKV, int HD,
                     std::vector<LayerW>& out, std::string& err) {
        out.clear();
        out.reserve((size_t) n);
        for (int l = 0; l < n; ++l) {
            const std::string p = prefix + std::to_string(l) + ".";
            LayerW w{};
            w.attn_norm = f32w(p + "input_layernorm.weight", {H}, err);
            w.ffn_norm = f32w(p + "post_attention_layernorm.weight", {H}, err);
            w.q = f32w(p + "self_attn.q_proj.weight", {(int64_t) NH * HD, H}, err);
            w.k = f32w(p + "self_attn.k_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.v = f32w(p + "self_attn.v_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.o = f32w(p + "self_attn.o_proj.weight", {H, (int64_t) NH * HD}, err);
            w.q_norm = f32w(p + "self_attn.q_norm.weight", {HD}, err);
            w.k_norm = f32w(p + "self_attn.k_norm.weight", {HD}, err);
            w.gate = f32w(p + "mlp.gate_proj.weight", {FF, H}, err);
            w.up = f32w(p + "mlp.up_proj.weight", {FF, H}, err);
            w.down = f32w(p + "mlp.down_proj.weight", {H, FF}, err);
            w.bq = bf16(p + "self_attn.q_proj.weight", {(int64_t) NH * HD, H}, err);
            w.bk = bf16(p + "self_attn.k_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.bv = bf16(p + "self_attn.v_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.bo = bf16(p + "self_attn.o_proj.weight", {H, (int64_t) NH * HD}, err);
            w.bgate = bf16(p + "mlp.gate_proj.weight", {FF, H}, err);
            w.bup = bf16(p + "mlp.up_proj.weight", {FF, H}, err);
            w.bdown = bf16(p + "mlp.down_proj.weight", {H, FF}, err);
            if (!err.empty()) return false;
            out.push_back(w);
        }
        return true;
    }

    bool bind_weights(std::string& err) {
        const auto& g = pack;
        text_embedding = bf16("talker.model.text_embedding.weight", {g.text_vocab, g.text_hidden}, err);
        codec_embedding = bf16("talker.model.codec_embedding.weight", {g.codec_vocab, g.hidden}, err);
        text_fc1_w = f32w("talker.text_projection.linear_fc1.weight", {g.text_hidden, g.text_hidden}, err);
        text_fc1_b = f32w("talker.text_projection.linear_fc1.bias", {g.text_hidden}, err);
        text_fc2_w = f32w("talker.text_projection.linear_fc2.weight", {g.hidden, g.text_hidden}, err);
        text_fc2_b = f32w("talker.text_projection.linear_fc2.bias", {g.hidden}, err);
        codec_head = f32w("talker.codec_head.weight", {g.codec_vocab, g.hidden}, err);
        codec_head_bf = bf16("talker.codec_head.weight", {g.codec_vocab, g.hidden}, err);
        talker_final_norm = f32w("talker.model.norm.weight", {g.hidden}, err);
        if (!err.empty()) return false;
        if (!bind_layers("talker.model.layers.", g.n_layers, g.hidden, g.ff, g.n_heads, g.n_kv, g.head_dim,
                         talker_layers, err)) return false;
        cp_final_norm = f32w("talker.code_predictor.model.norm.weight", {g.cp_hidden}, err);
        if (!err.empty()) return false;
        if (!bind_layers("talker.code_predictor.model.layers.", g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads,
                         g.cp_kv, g.cp_head_dim, cp_layers, err)) return false;
        cp_codec_embedding.clear();
        cp_lm_head.clear();
        cp_lm_head_bf.clear();
        for (int i = 0; i < g.num_groups - 1; ++i) {
            cp_codec_embedding.push_back(bf16("talker.code_predictor.model.codec_embedding." + std::to_string(i) +
                                                  ".weight", {g.cp_vocab, g.hidden}, err));
            cp_lm_head.push_back(f32w("talker.code_predictor.lm_head." + std::to_string(i) + ".weight",
                                      {g.cp_vocab, g.cp_hidden}, err));
            cp_lm_head_bf.push_back(bf16("talker.code_predictor.lm_head." + std::to_string(i) + ".weight",
                                         {g.cp_vocab, g.cp_hidden}, err));
            if (!err.empty()) return false;
        }
        if (g.hidden != g.cp_hidden) {
            cp_proj_w = f32w("talker.code_predictor.small_to_mtp_projection.weight", {g.cp_hidden, g.hidden}, err);
            cp_proj_b = f32w("talker.code_predictor.small_to_mtp_projection.bias", {g.cp_hidden}, err);
            cp_proj_bf = bf16("talker.code_predictor.small_to_mtp_projection.weight", {g.cp_hidden, g.hidden}, err);
            if (!err.empty()) return false;
        }
        if (g.model_type != "base") return true;
        auto host_copy = [&](const uint16_t* src, size_t n, std::vector<uint16_t>& dst) -> bool {
            dst.resize(n);
            if (cudaMemcpy(dst.data(), src, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "qwen3tts: cannot copy embedding table to host";
                return false;
            }
            return true;
        };
        if (!host_copy(codec_embedding, (size_t) g.codec_vocab * g.hidden, h_codec_emb)) return false;
        h_cp_emb.resize((size_t) g.num_groups - 1);
        for (int i = 0; i < g.num_groups - 1; ++i)
            if (!host_copy(cp_codec_embedding[(size_t) i], (size_t) g.cp_vocab * g.hidden, h_cp_emb[(size_t) i]))
                return false;
        return true;
    }

    bool gemv_bf16_f32(const float* x, int K, const uint16_t* w0, int n0, const uint16_t* w1, int n1,
                       const uint16_t* w2, int n2, const float* bias, float* y, std::string& err,
                       const float* x_partner = nullptr, const float* norm_w = nullptr, float norm_eps = 0.f,
                       int accumulate = 0) {
        const int N = n0 + n1 + n2;
        if (N <= 0) return true;
        if (K & 3) {
            err = "qwen3tts: gemv input length must be a multiple of 4";
            return false;
        }
        const size_t smem = (size_t) K * 4;
        if (smem + 2048 > 48 * 1024) {
            err = "qwen3tts: gemv input is too wide for shared memory";
            return false;
        }
        k_gemv_bf16_f32<<<(unsigned) ((N + 7) / 8), 256, smem, stream>>>(x, x_partner, norm_w, norm_eps, w0, n0, w1, n1,
                                                                 w2, n2, bias, y, K, accumulate);
        return true;
    }

    bool linear_f32(const float* x, int M, int K, const float* w, int N, const float* bias, float* y,
                    std::string& err) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_32F, K, x, CUDA_R_32F, K,
                        &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (bias) {
            dim3 grid((unsigned) std::max(1, (N + 255) / 256), (unsigned) M);
            k_bias_f32<<<grid, 256, 0, stream>>>(y, bias, M, N);
        }
        return true;
    }

    // Y[M,N] = A[M,K] * B[K,N], row-major A/B/Y.
    bool gemm_nn_f32(const float* A, const float* B, float* Y, int M, int N, int K, float beta, std::string& err) {
        const float alpha = 1.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K,
                        &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    struct LayerScratch {
        int cap_rows = 0, H = 0, FF = 0, qdim = 0, kv_dim = 0;
        Buf cur, norm, q, k, v, attn, gate, up, act, down, qkv, gu;
        bool ensure(int rows, int h, int ff, int nh, int nkv, int hd, std::string& err) {
            const int qd = nh * hd, kvd = nkv * hd;
            if (cap_rows >= rows && H == h && FF == ff && qdim == qd && kv_dim == kvd) return true;
            cap_rows = rows; H = h; FF = ff; qdim = qd; kv_dim = kvd;
            return cur.ensure((size_t) rows * h * 4, err) && norm.ensure((size_t) rows * h * 4, err) &&
                   q.ensure((size_t) rows * qd * 4, err) && k.ensure((size_t) rows * kvd * 4, err) &&
                   v.ensure((size_t) rows * kvd * 4, err) && attn.ensure((size_t) rows * qd * 4, err) &&
                   gate.ensure((size_t) rows * ff * 4, err) && up.ensure((size_t) rows * ff * 4, err) &&
                   act.ensure((size_t) rows * ff * 4, err) && down.ensure((size_t) rows * h * 4, err);
        }
    };

    bool forward_layers(const std::vector<LayerW>& layers, int n_layers, int H, int FF, int NH, int NKV, int HD,
                        float eps, float theta, float* kc, float* vc, int max_seq, int start_pos, const float* input,
                        int rows, const float* final_norm, float* out_last, LayerScratch& sc, const int* pos_dev,
                        int attn_max_pos, std::string& err) {
        if (!sc.ensure(rows, H, FF, NH, NKV, HD, err)) return false;
        const int qdim = NH * HD, kv_dim = NKV * HD;
        const size_t n_h = (size_t) rows * H;
        k_copy_f32<<<(unsigned) ((n_h + 255) / 256), 256, 0, stream>>>(input, sc.cur.f(), n_h);
        const unsigned rb = (unsigned) rows;
        for (int l = 0; l < n_layers; ++l) {
            const LayerW& w = layers[(size_t) l];
            const bool single = rows == 1;
            float *qptr = sc.q.f(), *kptr = sc.k.f(), *vptr = sc.v.f();
            if (single) {
                if (!sc.qkv.ensure((size_t) (qdim + 2 * kv_dim) * 4, err)) return false;
                if (!gemv_bf16_f32(sc.cur.f(), H, w.bq, qdim, w.bk, kv_dim, w.bv, kv_dim, nullptr,
                                   sc.qkv.f(), err, nullptr, w.attn_norm, eps))
                    return false;
                qptr = sc.qkv.f();
                kptr = qptr + qdim;
                vptr = kptr + kv_dim;
            } else {
                k_rmsnorm_rows_f32<<<rb, 256, 0, stream>>>(sc.cur.f(), w.attn_norm, sc.norm.f(), rows, H, eps);
                if (!linear_f32(sc.norm.f(), rows, H, w.q, qdim, nullptr, sc.q.f(), err)) return false;
                if (!linear_f32(sc.norm.f(), rows, H, w.k, kv_dim, nullptr, sc.k.f(), err)) return false;
                if (!linear_f32(sc.norm.f(), rows, H, w.v, kv_dim, nullptr, sc.v.f(), err)) return false;
            }
            float* kl = kc + (size_t) l * max_seq * kv_dim;
            float* vl = vc + (size_t) l * max_seq * kv_dim;
            if (single) {
                const size_t smem = (size_t) (2 * HD + (pos_dev ? attn_max_pos : start_pos) + 1) * sizeof(float);
                k_attn_decode_norm_rope_f32<<<(unsigned) NH, (unsigned) HD, smem, stream>>>(
                    qptr, kptr, vptr, w.q_norm, w.k_norm, kl, vl, sc.attn.f(), pos_dev, NH, NKV, HD,
                    1.0f / sqrtf((float) HD), theta, eps);
            } else {
                k_qk_norm_rope_f32<<<(unsigned) (rows * (NH + NKV)), 128, 0, stream>>>(qptr, kptr, w.q_norm, w.k_norm, rows,
                                                                            NH, NKV, HD, start_pos, theta, eps);
                dim3 sg((unsigned) std::max(1, (kv_dim + 255) / 256), (unsigned) rows);
                k_store_kv_f32<<<sg, 256, 0, stream>>>(kptr, vptr, kl, vl, rows, start_pos, kv_dim);
                const int smem = std::max(1, start_pos + rows) * (int) sizeof(float);
                dim3 ag((unsigned) NH, (unsigned) rows);
                k_attn_causal_f32<<<ag, 128, (size_t) smem, stream>>>(qptr, kl, vl, sc.attn.f(), rows, start_pos, NH,
                                                              NKV, HD, 1.0f / sqrtf((float) HD), 0);
            }
            if (single) {
                if (!gemv_bf16_f32(sc.attn.f(), qdim, w.bo, H, nullptr, 0, nullptr, 0, nullptr, sc.cur.f(), err,
                                   nullptr, nullptr, 0.f, 1))
                    return false;
            } else {
                if (!linear_f32(sc.attn.f(), rows, qdim, w.o, H, nullptr, sc.norm.f(), err)) return false;
                k_add_f32<<<(unsigned) ((n_h + 255) / 256), 256, 0, stream>>>(sc.cur.f(), sc.norm.f(), n_h);
            }
            if (single) {
                if (!sc.gu.ensure((size_t) 2 * FF * 4, err)) return false;
                if (!gemv_bf16_f32(sc.cur.f(), H, w.bgate, FF, w.bup, FF, nullptr, 0, nullptr, sc.gu.f(), err,
                                   nullptr, w.ffn_norm, eps))
                    return false;
                if (!gemv_bf16_f32(sc.gu.f(), FF, w.bdown, H, nullptr, 0, nullptr, 0, nullptr, sc.cur.f(), err,
                                   sc.gu.f() + FF, nullptr, 0.f, 1))
                    return false;
            } else {
                k_rmsnorm_rows_f32<<<rb, 256, 0, stream>>>(sc.cur.f(), w.ffn_norm, sc.norm.f(), rows, H, eps);
                if (!linear_f32(sc.norm.f(), rows, H, w.gate, FF, nullptr, sc.gate.f(), err)) return false;
                if (!linear_f32(sc.norm.f(), rows, H, w.up, FF, nullptr, sc.up.f(), err)) return false;
                k_swiglu_f32<<<(unsigned) (((size_t) rows * FF + 255) / 256), 256, 0, stream>>>(sc.gate.f(), sc.up.f(),
                                                                                     (size_t) rows * FF);
                if (!linear_f32(sc.gate.f(), rows, FF, w.down, H, nullptr, sc.down.f(), err)) return false;
                k_add_f32<<<(unsigned) ((n_h + 255) / 256), 256, 0, stream>>>(sc.cur.f(), sc.down.f(), n_h);
            }
        }
        k_rmsnorm_rows_f32<<<1, 256, 0, stream>>>(sc.cur.f() + (size_t) (rows - 1) * H, final_norm, out_last, 1, H, eps);
        return true;
    }

    const ConvW& conv_weight(const std::string& name, bool transpose, std::string& err) {
        auto it = convs.find(name);
        if (it != convs.end()) return it->second;
        const T* t = get(name);
        if (!t || t->ndim != 3) {
            err = "qwen3tts: missing F32 conv weight " + name;
            static ConvW dummy{};
            return dummy;
        }
        const float* src_dev = reinterpret_cast<const float*>(t->p);
        if (t->bf16) {
            const auto fit = f32_weights.find(name);
            if (fit == f32_weights.end()) {
                err = "qwen3tts: missing converted conv weight " + name;
                static ConvW dummy{};
                return dummy;
            }
            src_dev = fit->second->f();
        }
        ConvW c;
        if (transpose) {
            c.cin = (int) t->dim[0]; c.cout = (int) t->dim[1]; c.k = (int) t->dim[2];
        } else {
            c.cout = (int) t->dim[0]; c.cin = (int) t->dim[1]; c.k = (int) t->dim[2];
        }
        const size_t n = (size_t) c.cin * c.cout * c.k * 4;
        float* w = nullptr;
        if (cudaMalloc((void**) &w, n) != cudaSuccess) {
            err = "qwen3tts: out of memory for conv " + name;
            static ConvW dummy{};
            return dummy;
        }
        owned.push_back(w);
        // Repack to [k][cout][cin] row-major on device.
        const size_t count = (size_t) c.cin * c.cout * c.k;
        k_conv_repack_f32<<<(unsigned) ((count + 255) / 256), 256, 0, stream>>>(
            src_dev, w, c.cin, c.cout, c.k, transpose ? 1 : 0, count);
        c.w = w;
        return convs.emplace(name, c).first->second;
    }

    bool conv1d_f32(const float* x, int Cin, int T, const std::string& wname, const float* bias, int Cout, int K,
                    int dilation, float* y, std::string& err) {
        const ConvW& cw = conv_weight(wname, false, err);
        if (!err.empty()) return false;
        if (cw.cin != Cin || cw.cout != Cout || cw.k != K) {
            err = "qwen3tts: conv geometry mismatch for " + wname;
            return false;
        }
        const int pad = (K - 1) * dilation;
        Buf shifted, tmp;
        if (!shifted.ensure((size_t) Cin * T * 4, err) || !tmp.ensure((size_t) Cout * T * 4, err)) return false;
        if (bias) k_conv1d_bias_f32<<<(unsigned) ((Cout * T + 255) / 256), 256, 0, stream>>>(y, bias, Cout, T);
        else cudaMemset(y, 0, (size_t) Cout * T * 4);
        const int pad_k = (K - 1) * dilation;
        for (int k = 0; k < K; ++k) {
            const size_t n = (size_t) Cin * T;
            k_shift_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(x, shifted.f(), Cin, T, k * dilation, pad_k);
            if (!gemm_nn_f32(cw.w + (size_t) k * Cout * Cin, shifted.f(), tmp.f(), Cout, T, Cin, 0.f, err)) return false;
            k_add_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, tmp.f(), (size_t) Cout * T);
        }
        return true;
    }

    bool conv_transpose_f32(const float* x, int Cin, int T, const std::string& wname, const float* bias, int Cout,
                            int K, int stride, float* y, std::string& err) {
        const ConvW& cw = conv_weight(wname, true, err);
        if (!err.empty()) return false;
        if (cw.cin != Cin || cw.cout != Cout || cw.k != K) {
            err = "qwen3tts: conv_transpose geometry mismatch for " + wname;
            return false;
        }
        const int Tout = T * stride;
        if (bias) k_convtranspose_bias_f32<<<(unsigned) ((Cout * Tout + 255) / 256), 256, 0, stream>>>(y, bias, Cout, Tout);
        else cudaMemset(y, 0, (size_t) Cout * Tout * 4);
        Buf tmp;
        if (!tmp.ensure((size_t) Cout * T * 4, err)) return false;
        for (int k = 0; k < K; ++k) {
            if (!gemm_nn_f32(cw.w + (size_t) k * Cout * Cin, x, tmp.f(), Cout, T, Cin, 0.f, err)) return false;
            k_convtranspose_scatter_add_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(
                tmp.f(), y, Cout, T, stride, k, Tout);
        }
        return true;
    }

    // Conv1d over an explicitly padded signal; extracts stride-spaced columns of the valid conv.
    bool conv1d_general_f32(const float* x, int Cin, int T, const std::string& wname, const float* bias, int Cout,
                            int K, int dilation, int stride, int left, int right, int pad_mode, float* y,
                            std::string& err) {
        if (pad_mode == 1 && (left >= T || right >= T)) {
            err = "qwen3tts: reflect padding is longer than the signal";
            return false;
        }
        const int Tp = T + left + right;
        const int offset = (K - 1) * dilation;
        if (Tp <= offset) {
            err = "qwen3tts: conv input is shorter than its kernel";
            return false;
        }
        const int Tout = (Tp - 1 - offset) / stride + 1;
        Buf xpad, full;
        if (!xpad.ensure((size_t) Cin * Tp * 4, err) || !full.ensure((size_t) Cout * Tp * 4, err)) return false;
        k_pad1d_f32<<<(unsigned) (((size_t) Cin * Tp + 255) / 256), 256, 0, stream>>>(x, xpad.f(), Cin, T, left, right, pad_mode);
        if (!conv1d_f32(xpad.f(), Cin, Tp, wname, bias, Cout, K, dilation, full.f(), err)) return false;
        k_extract_strided_f32<<<(unsigned) (((size_t) Cout * Tout + 255) / 256), 256, 0, stream>>>(full.f(), y, Cout, Tp,
                                                                                       offset, stride, Tout);
        return true;
    }

    bool tdn_reflect_f32(const float* x, int Cin, int T, const std::string& module, int Cout, int K, int dilation,
                         bool relu, float* y, std::string& err) {
        const float* w = f32_any(module + ".conv.weight", err);
        if (!w) return false;
        const float* b = f32_any(module + ".conv.bias", err);
        if (!b) return false;
        if (K == 1) {
            if (!gemm_nn_f32(w, x, y, Cout, T, Cin, 0.f, err)) return false;
            k_bias_row_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, b, Cout, T);
        } else {
            const int eff = (K - 1) * dilation + 1;
            const int pad = (eff - 1) / 2;
            if (!conv1d_general_f32(x, Cin, T, module + ".conv.weight", b, Cout, K, dilation, 1, pad, pad, 1, y, err))
                return false;
        }
        if (relu) k_relu_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, (size_t) Cout * T);
        return true;
    }

    bool pointwise_f32(const float* x, int Cin, int T, const std::string& wname, const std::string& bname, int Cout,
                       float* y, std::string& err) {
        const float* w = f32_any(wname, err);
        if (!w) return false;
        if (!gemm_nn_f32(w, x, y, Cout, T, Cin, 0.f, err)) return false;
        if (!bname.empty()) {
            const float* b = f32_any(bname, err);
            if (!b) return false;
            k_bias_row_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, b, Cout, T);
        }
        return true;
    }

    bool speaker_embed(const float* pcm, int samples, std::vector<float>& out, std::string& err) {
        const int enc_dim = pack.speaker_enc_dim;
        if (enc_dim <= 0) {
            err = "qwen3tts: pack has no speaker encoder";
            return false;
        }
        std::vector<float> mel;
        int n_mels = 0, T = 0;
        if (!qwen3tts_mel_f32(pcm, samples, mel, n_mels, T, err)) return false;
        Buf d_mel, cur, td1, td2, resout, tmp, chunk, next, scale, mean, stdv;
        if (!d_mel.ensure(mel.size() * 4, err) || !cur.ensure((size_t) 512 * T * 4, err) ||
            !td1.ensure((size_t) 512 * T * 4, err) || !td2.ensure((size_t) 512 * T * 4, err) ||
            !resout.ensure((size_t) 512 * T * 4, err) || !tmp.ensure((size_t) 512 * T * 4, err) ||
            !chunk.ensure((size_t) 1536 * T * 4, err) || !next.ensure((size_t) 1536 * T * 4, err) ||
            !scale.ensure((size_t) 512 * 4, err) || !mean.ensure((size_t) 1536 * 4, err) ||
            !stdv.ensure((size_t) 1536 * 4, err))
            return false;
        CK(cudaMemcpy(d_mel.p, mel.data(), mel.size() * 4, cudaMemcpyHostToDevice));
        if (!tdn_reflect_f32(d_mel.f(), 128, T, "speaker_encoder.blocks.0", 512, 5, 1, true, cur.f(), err)) return false;
        Buf saved[3];
        const int dilations[3] = {2, 3, 4};
        for (int b = 1; b <= 3; ++b) {
            const std::string bp = "speaker_encoder.blocks." + std::to_string(b);
            if (!tdn_reflect_f32(cur.f(), 512, T, bp + ".tdnn1", 512, 1, 1, true, td1.f(), err)) return false;
            CK(cudaMemcpy(resout.p, td1.p, (size_t) 64 * T * 4, cudaMemcpyDeviceToDevice));
            for (int i = 1; i < 8; ++i) {
                const size_t nt = (size_t) 64 * T;
                k_res2net_input_f32<<<(unsigned) ((nt + 255) / 256), 256, 0, stream>>>(td1.f(), resout.f(), tmp.f(), i, 64, T,
                                                                            i >= 2 ? 1 : 0);
                if (!tdn_reflect_f32(tmp.f(), 64, T,
                                     bp + ".res2net_block.blocks." + std::to_string(i - 1), 64, 3, dilations[b - 1],
                                     true, resout.f() + (size_t) i * 64 * T, err))
                    return false;
            }
            if (!tdn_reflect_f32(resout.f(), 512, T, bp + ".tdnn2", 512, 1, 1, true, td2.f(), err)) return false;
            k_channel_stats_f32<<<512, 256, 0, stream>>>(td2.f(), mean.f(), stdv.f(), 512, T, 1e-12f);
            if (!pointwise_f32(mean.f(), 512, 1, bp + ".se_block.conv1.weight", bp + ".se_block.conv1.bias", 128,
                               tmp.f(), err))
                return false;
            k_relu_f32<<<1, 256, 0, stream>>>(tmp.f(), 128);
            if (!pointwise_f32(tmp.f(), 128, 1, bp + ".se_block.conv2.weight", bp + ".se_block.conv2.bias", 512,
                               scale.f(), err))
                return false;
            k_sigmoid_f32<<<1, 256, 0, stream>>>(scale.f(), 512);
            k_mul_channel_f32<<<(unsigned) (((size_t) 512 * T + 255) / 256), 256, 0, stream>>>(td2.f(), scale.f(), 512, T);
            const size_t nt = (size_t) 512 * T;
            k_add_f32<<<(unsigned) ((nt + 255) / 256), 256, 0, stream>>>(td2.f(), cur.f(), nt);
            cur.swap(td2);
            if (!saved[b - 1].ensure(nt * 4, err)) return false;
            CK(cudaMemcpy(saved[b - 1].p, cur.p, nt * 4, cudaMemcpyDeviceToDevice));
        }
        // Multi-layer feature aggregation over blocks 1..3.
        for (int i = 0; i < 3; ++i)
            CK(cudaMemcpy(chunk.f() + (size_t) i * 512 * T, saved[i].f(), (size_t) 512 * T * 4,
                          cudaMemcpyDeviceToDevice));
        if (!tdn_reflect_f32(chunk.f(), 1536, T, "speaker_encoder.mfa", 1536, 1, 1, true, next.f(), err)) return false;
        // Attentive statistics pooling.
        k_channel_stats_f32<<<1536, 256, 0, stream>>>(next.f(), mean.f(), stdv.f(), 1536, T, 1e-12f);
        Buf asp_tmp, big, attn, pooled, fc;
        if (!asp_tmp.ensure((size_t) 128 * T * 4, err) || !big.ensure((size_t) 4608 * T * 4, err) ||
            !attn.ensure((size_t) 1536 * T * 4, err) || !pooled.ensure((size_t) 3072 * 4, err) ||
            !fc.ensure((size_t) enc_dim * 4, err))
            return false;
        k_fill_asp_cat_f32<<<(unsigned) (((size_t) 1536 * T + 255) / 256), 256, 0, stream>>>(next.f(), mean.f(), stdv.f(),
                                                                                 big.f(), 1536, T);
        if (!tdn_reflect_f32(big.f(), 4608, T, "speaker_encoder.asp.tdnn", 128, 1, 1, true, asp_tmp.f(), err))
            return false;
        k_tanh_f32<<<(unsigned) (((size_t) 128 * T + 255) / 256), 256, 0, stream>>>(asp_tmp.f(), (size_t) 128 * T);
        if (!pointwise_f32(asp_tmp.f(), 128, T, "speaker_encoder.asp.conv.weight", "speaker_encoder.asp.conv.bias",
                           1536, attn.f(), err))
            return false;
        k_softmax_rows_f32<<<1536, 256, 0, stream>>>(attn.f(), 1536, T);
        k_weighted_stats_f32<<<1536, 256, 0, stream>>>(next.f(), attn.f(), mean.f(), stdv.f(), 1536, T, 1e-12f);
        CK(cudaMemcpy(pooled.p, mean.f(), (size_t) 1536 * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(pooled.f() + 1536, stdv.f(), (size_t) 1536 * 4, cudaMemcpyDeviceToDevice));
        if (!pointwise_f32(pooled.f(), 3072, 1, "speaker_encoder.fc.weight", "speaker_encoder.fc.bias", enc_dim,
                           fc.f(), err))
            return false;
        out.resize((size_t) enc_dim);
        CK(cudaMemcpy(out.data(), fc.p, out.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }

    // Causal Conv1d (MimiConv1d): left padding = effective kernel - stride, right padding chosen so the
    // output length is ceil((T - eff + pad_total) / stride) + 1 matches PyTorch.
    bool conv_causal_f32(const float* x, int Cin, int T, const std::string& wname, const std::string& bname, int Cout,
                         int K, int dilation, int stride, int pad_mode, Buf& out, int& Tout, std::string& err) {
        const int eff = (K - 1) * dilation + 1;
        const int pt = eff - stride;
        if (pt < 0) {
            err = "qwen3tts: invalid conv padding";
            return false;
        }
        const double nf = std::ceil((double) (T - eff + pt) / stride + 1.0) - 1.0;
        const int ideal = (int) ((long long) std::llround(nf) * stride + eff - pt);
        int right = ideal - T;
        if (right < 0) right = 0;
        const int Tp = T + pt + right;
        const int offset = (K - 1) * dilation;
        Tout = (Tp - 1 - offset) / stride + 1;
        if (Tout <= 0) {
            err = "qwen3tts: conv output is empty";
            return false;
        }
        const float* bias = nullptr;
        if (!bname.empty()) {
            bias = f32_any(bname, err);
            if (!bias) return false;
        }
        if (!out.ensure((size_t) Cout * Tout * 4, err)) return false;
        return conv1d_general_f32(x, Cin, T, wname, bias, Cout, K, dilation, stride, pt, right, pad_mode, out.f(),
                                  err);
    }

    bool tokenizer_encode(const float* pcm, int samples, std::vector<int>& codes, int& frames, std::string& err) {
        codes.clear();
        frames = 0;
        Buf x, y, a, b, c;
        if (!x.ensure((size_t) samples * 4, err)) return false;
        CK(cudaMemcpy(x.p, pcm, (size_t) samples * 4, cudaMemcpyHostToDevice));
        int T = samples;
        int dim = 64;
        // Mimi SEANet encoder conv stack.
        if (!conv_causal_f32(x.f(), 1, T, "encoder.encoder.layers.0.conv.weight",
                             "encoder.encoder.layers.0.conv.bias", 64, 7, 1, 1, 0, y, T, err))
            return false;
        x.swap(y);
        const int ratios[4] = {4, 5, 6, 8};
        const int res_layers[4] = {1, 4, 7, 10};
        const int down_layers[4] = {3, 6, 9, 12};
        for (int r = 0; r < 4; ++r) {
            const int ratio = ratios[r];
            const int hidden = dim / 2;
            const std::string rp = "encoder.encoder.layers." + std::to_string(res_layers[r]) + ".";
            if (!a.ensure((size_t) dim * T * 4, err)) return false;
            CK(cudaMemcpy(a.p, x.p, (size_t) dim * T * 4, cudaMemcpyDeviceToDevice));
            k_elu_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(a.f(), (size_t) dim * T);
            int th = T;
            if (!conv_causal_f32(a.f(), dim, T, rp + "block.1.conv.weight", rp + "block.1.conv.bias", hidden, 3, 1, 1,
                                 0, b, th, err))
                return false;
            k_elu_f32<<<(unsigned) (((size_t) hidden * th + 255) / 256), 256, 0, stream>>>(b.f(), (size_t) hidden * th);
            int t2 = th;
            if (!conv_causal_f32(b.f(), hidden, th, rp + "block.3.conv.weight", rp + "block.3.conv.bias", dim, 1, 1,
                                 1, 0, c, t2, err))
                return false;
            // residual is x (before ELU); add into c.
            k_add_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(c.f(), x.f(), (size_t) dim * T);
            x.swap(c);
            T = t2;
            k_elu_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(x.f(), (size_t) dim * T);
            const std::string dp = "encoder.encoder.layers." + std::to_string(down_layers[r]) + ".";
            int tout = T;
            if (!conv_causal_f32(x.f(), dim, T, dp + "conv.weight", dp + "conv.bias", dim * 2, ratio * 2, 1, ratio,
                                 0, y, tout, err))
                return false;
            x.swap(y);
            T = tout;
            dim *= 2;
        }
        k_elu_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(x.f(), (size_t) dim * T);
        {
            int tout = T;
            if (!conv_causal_f32(x.f(), dim, T, "encoder.encoder.layers.14.conv.weight",
                                 "encoder.encoder.layers.14.conv.bias", 512, 3, 1, 1, 0, y, tout, err))
                return false;
            x.swap(y);
            T = tout;
        }
        // Encoder transformer (8 layers, 512 hidden, 8 heads x 64, RoPE theta 10000, GELU MLP).
        Buf xr, xn, q, k, v, attn, tmp, mlp;
        if (!xr.ensure((size_t) T * 512 * 4, err) || !xn.ensure((size_t) T * 512 * 4, err) ||
            !q.ensure((size_t) T * 512 * 4, err) || !k.ensure((size_t) T * 512 * 4, err) ||
            !v.ensure((size_t) T * 512 * 4, err) || !attn.ensure((size_t) T * 512 * 4, err) ||
            !tmp.ensure((size_t) T * 512 * 4, err) || !mlp.ensure((size_t) T * 2048 * 4, err))
            return false;
        k_transpose_f32<<<(unsigned) (((size_t) 512 * T + 255) / 256), 256, 0, stream>>>(x.f(), xr.f(), 512, T);
        for (int l = 0; l < 8; ++l) {
            const std::string p = "encoder.encoder_transformer.layers." + std::to_string(l) + ".";
            const float* inw = f32_any(p + "input_layernorm.weight", err);
            const float* inb = f32_any(p + "input_layernorm.bias", err);
            const float* postw = f32_any(p + "post_attention_layernorm.weight", err);
            const float* postb = f32_any(p + "post_attention_layernorm.bias", err);
            const float* qw = f32_any(p + "self_attn.q_proj.weight", err);
            const float* kw = f32_any(p + "self_attn.k_proj.weight", err);
            const float* vw = f32_any(p + "self_attn.v_proj.weight", err);
            const float* ow = f32_any(p + "self_attn.o_proj.weight", err);
            const float* as = f32_any(p + "self_attn_layer_scale.scale", err);
            const float* ms = f32_any(p + "mlp_layer_scale.scale", err);
            const float* f1 = f32_any(p + "mlp.fc1.weight", err);
            const float* f2 = f32_any(p + "mlp.fc2.weight", err);
            if (!inw || !inb || !postw || !postb || !qw || !kw || !vw || !ow || !as || !ms || !f1 || !f2)
                return false;
            k_layernorm_f32<<<(unsigned) T, 256, 0, stream>>>(xr.f(), inw, inb, xn.f(), T, 512, 1e-5f);
            if (!linear_f32(xn.f(), T, 512, qw, 512, nullptr, q.f(), err)) return false;
            if (!linear_f32(xn.f(), T, 512, kw, 512, nullptr, k.f(), err)) return false;
            if (!linear_f32(xn.f(), T, 512, vw, 512, nullptr, v.f(), err)) return false;
            k_rope_f32<<<(unsigned) (T * 8), 32, 0, stream>>>(q.f(), T, 8, 64, 0, 10000.0f);
            k_rope_f32<<<(unsigned) (T * 8), 32, 0, stream>>>(k.f(), T, 8, 64, 0, 10000.0f);
            {
                const int smem = std::max(1, T) * (int) sizeof(float);
                dim3 ag(8, (unsigned) T);
                k_attn_causal_f32<<<ag, 128, (size_t) smem, stream>>>(q.f(), k.f(), v.f(), attn.f(), T, 0, 8, 8, 64,
                                                             1.0f / 8.0f, 250);
            }
            if (!linear_f32(attn.f(), T, 512, ow, 512, nullptr, tmp.f(), err)) return false;
            k_add_f32_scaled<<<(unsigned) (((size_t) T * 512 + 255) / 256), 256, 0, stream>>>(xr.f(), tmp.f(), as, 512, T);
            k_layernorm_f32<<<(unsigned) T, 256, 0, stream>>>(xr.f(), postw, postb, xn.f(), T, 512, 1e-5f);
            if (!linear_f32(xn.f(), T, 512, f1, 2048, nullptr, mlp.f(), err)) return false;
            k_gelu_f32<<<(unsigned) (((size_t) T * 2048 + 255) / 256), 256, 0, stream>>>(mlp.f(), (size_t) T * 2048);
            if (!linear_f32(mlp.f(), T, 2048, f2, 512, nullptr, tmp.f(), err)) return false;
            k_add_f32_scaled<<<(unsigned) (((size_t) T * 512 + 255) / 256), 256, 0, stream>>>(xr.f(), tmp.f(), ms, 512, T);
        }
        if (!c.ensure((size_t) 512 * T * 4, err)) return false;
        k_transpose_tc_to_ct_f32<<<(unsigned) (((size_t) T * 512 + 255) / 256), 256, 0, stream>>>(xr.f(), c.f(), T, 512);
        int T2 = T;
        if (!conv_causal_f32(c.f(), 512, T, "encoder.downsample.conv.weight", "", 512, 4, 1, 2, 2, y, T2, err))
            return false;
        // Residual vector quantization: 1 semantic + first 15 acoustic codebooks (16 used by the tokenizer).
        const int keep = std::min(T2, (samples + 1919) / 1920);
        frames = keep;
        codes.assign((size_t) keep * 16, 0);
        Buf proj, rowmajor, residual, codebook, idx_dev;
        if (!proj.ensure((size_t) 256 * T2 * 4, err) || !rowmajor.ensure((size_t) T2 * 256 * 4, err) ||
            !residual.ensure((size_t) T2 * 256 * 4, err) || !codebook.ensure((size_t) 2048 * 256 * 4, err) ||
            !idx_dev.ensure((size_t) T2 * 4, err))
            return false;
        std::vector<int> idx_host((size_t) T2);
        auto run_rvq = [&](const std::string& qprefix, int layers, int code_offset) -> bool {
            if (!pointwise_f32(y.f(), 512, T2, qprefix + ".input_proj.weight", "", 256, proj.f(), err)) return false;
            CK(cudaMemcpy(residual.p, proj.p, (size_t) 256 * T2 * 4, cudaMemcpyDeviceToDevice));
            // transpose [256,T2] -> [T2,256]
            k_transpose_f32<<<(unsigned) (((size_t) 256 * T2 + 255) / 256), 256, 0, stream>>>(proj.f(), rowmajor.f(), 256, T2);
            CK(cudaMemcpy(residual.p, rowmajor.p, (size_t) 256 * T2 * 4, cudaMemcpyDeviceToDevice));
            for (int l = 0; l < layers; ++l) {
                const std::string lp = qprefix + ".layers." + std::to_string(l) + ".codebook.";
                const float* sum = f32_any(lp + "embed_sum", err);
                const float* use = f32_any(lp + "cluster_usage", err);
                if (!sum || !use) return false;
                k_vq_build_codebook<<<(unsigned) (((size_t) 2048 * 256 + 255) / 256), 256, 0, stream>>>(sum, use, codebook.f(),
                                                                                            2048, 256, 1e-5f);
                k_vq_nearest_f32<<<T2, 256, 0, stream>>>(residual.f(), codebook.f(), reinterpret_cast<int*>(idx_dev.p), T2, 256,
                                              2048);
                CK(cudaMemcpy(idx_host.data(), idx_dev.p, (size_t) T2 * 4, cudaMemcpyDeviceToHost));
                for (int t = 0; t < keep; ++t) codes[(size_t) t * 16 + (size_t) (code_offset + l)] = idx_host[(size_t) t];
                if (l + 1 < layers)
                    k_vq_subtract_f32<<<(unsigned) (((size_t) T2 * 256 + 255) / 256), 256, 0, stream>>>(
                        residual.f(), codebook.f(), reinterpret_cast<const int*>(idx_dev.p), T2, 256);
            }
            return true;
        };
        if (!run_rvq("encoder.quantizer.semantic_residual_vector_quantizer", 1, 0)) return false;
        if (!run_rvq("encoder.quantizer.acoustic_residual_vector_quantizer", 15, 1)) return false;
        return true;
    }

    bool project_ids(const std::vector<int>& ids, int H_out, std::vector<float>& out, std::string& err) {
        out.clear();
        if (ids.empty()) return true;
        const int R = (int) ids.size(), TH = pack.text_hidden;
        Buf ids_b, emb, a, b;
        if (!ids_b.ensure((size_t) R * 4, err) || !emb.ensure((size_t) R * TH * 4, err) ||
            !a.ensure((size_t) R * TH * 4, err) || !b.ensure((size_t) R * H_out * 4, err)) return false;
        cudaMemcpy(ids_b.p, ids.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
        {
            dim3 grid((unsigned) R, 8);
            k_gather_bf16_rows<<<grid, 128, 0, stream>>>(text_embedding, (const int32_t*) ids_b.p, emb.f(), pack.text_vocab, TH);
        }
        if (!linear_f32(emb.f(), R, TH, text_fc1_w, TH, text_fc1_b, a.f(), err)) return false;
        const size_t na = (size_t) R * TH;
        k_silu_f32<<<(unsigned) ((na + 255) / 256), 256, 0, stream>>>(a.f(), na);
        if (!linear_f32(a.f(), R, TH, text_fc2_w, H_out, text_fc2_b, b.f(), err)) return false;
        out.resize((size_t) R * H_out);
        CK(cudaMemcpy(out.data(), b.p, out.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }

    bool gather_embed_rows(const uint16_t* table, int vocab, const std::vector<int>& ids, int dim,
                           std::vector<float>& out, std::string& err) {
        out.clear();
        if (ids.empty()) return true;
        const int R = (int) ids.size();
        Buf ids_b, emb;
        if (!ids_b.ensure((size_t) R * 4, err) || !emb.ensure((size_t) R * dim * 4, err)) return false;
        cudaMemcpy(ids_b.p, ids.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
        dim3 grid((unsigned) R, 8);
        k_gather_bf16_rows<<<grid, 128, 0, stream>>>(table, (const int32_t*) ids_b.p, emb.f(), vocab, dim);
        out.resize((size_t) R * dim);
        CK(cudaMemcpy(out.data(), emb.p, out.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }

    int sample_host(std::vector<float>& logits, const std::vector<int>& history, const SynthParams& p, bool suppress,
                    std::mt19937_64& rng) const {
        const int n = (int) logits.size();
        const float penalty = p.repetition_penalty;
        if (penalty != 1.f) {
            // HF's RepetitionPenaltyLogitsProcessor scatters once per unique token id.
            std::vector<uint8_t> seen((size_t) n, 0);
            for (int t : history) {
                if (t < 0 || t >= n || seen[(size_t) t]) continue;
                seen[(size_t) t] = 1;
                logits[(size_t) t] = logits[(size_t) t] > 0 ? logits[(size_t) t] / penalty : logits[(size_t) t] * penalty;
            }
        }
        if (suppress) {
            const int start = pack.codec_vocab - 1024;
            for (int i = std::max(0, start); i < pack.codec_vocab && i < n; ++i)
                if (i != pack.codec_eos_id) logits[(size_t) i] = -INFINITY;
        }
        if (p.temperature <= 0.f) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (logits[(size_t) i] > logits[(size_t) best]) best = i;
            return best;
        }
        const float inv_t = 1.f / p.temperature;
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        const int k = p.top_k > 0 && p.top_k < n ? p.top_k : n;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        float mx = logits[(size_t) idx[0]];
        std::vector<float> probs((size_t) k);
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            const float e = expf((logits[(size_t) idx[(size_t) i]] - mx) * inv_t);
            probs[(size_t) i] = e;
            sum += e;
        }
        const int kmax = k;
        double keep = sum;
        if (p.top_p > 0.f && p.top_p < 1.f) {
            double cum = 0.0;
            keep = 0.0;
            for (int i = 0; i < kmax; ++i) {
                keep += probs[(size_t) i];
                cum += probs[(size_t) i] / sum;
                if (cum >= p.top_p) { keep = keep; break; }
            }
        }
        std::uniform_real_distribution<double> uni(0.0, keep);
        double r = uni(rng);
        double acc = 0.0;
        for (int i = 0; i < kmax; ++i) {
            acc += probs[(size_t) i];
            if (r <= acc) return idx[(size_t) i];
        }
        return idx[0];
    }

    bool codec_decode(const std::vector<int32_t>& codes, int frames, std::vector<float>& pcm, std::string& err) {
        pcm.clear();
        if (frames <= 0) return true;
        // Match Qwen3TTSTokenizerV2Decoder.chunked_decode (chunk 300 frames, 25 frames of left context).
        constexpr int kChunk = 300, kLeft = 25;
        if (frames > kChunk) {
            const int G = pack.num_groups;
            int start = 0;
            while (start < frames) {
                const int end = std::min(start + kChunk, frames);
                const int context = start - kLeft > 0 ? kLeft : start;
                const int c0 = start - context;
                std::vector<int32_t> chunk;
                chunk.assign(codes.begin() + (size_t) c0 * G, codes.begin() + (size_t) end * G);
                std::vector<float> part;
                if (!codec_decode(chunk, end - c0, part, err)) return false;
                const size_t trim = (size_t) context * (size_t) pack.decode_upsample_rate;
                if (trim > part.size()) {
                    err = "qwen3tts: chunked decode trim past output";
                    return false;
                }
                pcm.insert(pcm.end(), part.begin() + (long long) trim, part.end());
                start = end;
            }
            return true;
        }
        const auto& scfg = pack.speech_config;
        const core::Json* dec = scfg.get("decoder_config");
        const core::Json* dv = scfg.get("decode_upsample_rate");
        const int upsample_rate = dv && dv->is_number() ? (int) dv->i64() : 1920;
        const int T0 = frames;
        auto ci = [&](const char* k, int d) {
            const core::Json* v = dec ? dec->get(k) : nullptr;
            return v && v->is_number() ? (int) v->i64() : d;
        };
        const int hidden = ci("hidden_size", 512), latent = ci("latent_dim", 1024);
        const int dec_dim = ci("decoder_dim", 1536), codebook_dim = ci("codebook_dim", 512);
        const int n_heads = ci("num_attention_heads", 16), n_kv = ci("num_key_value_heads", 16);
        const int head_dim = ci("head_dim", 64), n_layers = ci("num_hidden_layers", 8);
        const int num_q = ci("num_quantizers", 16), sliding = ci("sliding_window", 72);
        const float eps = (float) (dec && dec->get("rms_norm_eps") && dec->get("rms_norm_eps")->is_number()
                                       ? dec->get("rms_norm_eps")->num() : 1e-5);
        const float rope_theta = (float) (dec && dec->get("rope_theta") && dec->get("rope_theta")->is_number()
                                              ? dec->get("rope_theta")->num() : 10000.0);
        const int up_dim = codebook_dim;
        const int mid_dim = dec_dim / (1 << 4);  // 4 decoder upsample rates (8,5,4,3)

        // 1) codes -> quantized latent [up_dim, T0]
        const T* first_sum = f32("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
                                 {2048, up_dim / 2}, err);
        const T* first_use = f32("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", {2048}, err);
        if (!err.empty()) return false;
        Buf codes_b, qfirst, qrest, latent_b;
        if (!codes_b.ensure((size_t) frames * 16 * 4, err) || !qfirst.ensure((size_t) (up_dim / 2) * T0 * 4, err) ||
            !qrest.ensure((size_t) (up_dim / 2) * T0 * 4, err) ||
            !latent_b.ensure((size_t) up_dim * T0 * 4, err)) return false;
        CK(cudaMemcpy(codes_b.p, codes.data(), (size_t) frames * 16 * 4, cudaMemcpyHostToDevice));
        const int half_up = up_dim / 2;
        k_codebook_first_f32<<<(unsigned) ((half_up * T0 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float*>(first_sum->p), reinterpret_cast<const float*>(first_use->p),
            reinterpret_cast<const int32_t*>(codes_b.p), qfirst.f(), T0, half_up);
        for (int l = 0; l < 15; ++l) {
            const std::string rp = "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(l) + "._codebook.";
            const T* rs = f32(rp + "embedding_sum", {2048, half_up}, err);
            const T* ru = f32(rp + "cluster_usage", {2048}, err);
            if (!err.empty()) return false;
            k_codebook_layer_f32<<<(unsigned) ((half_up * T0 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float*>(rs->p), reinterpret_cast<const float*>(ru->p),
                reinterpret_cast<const int32_t*>(codes_b.p), qrest.f(), T0, half_up, 1 + l, l > 0 ? 1 : 0);
        }
        // Conv1d k=1 projections on [T0, half_up] -> [T0, up_dim], then sum and transpose back to channel-first.
        {
            Buf qf_t, qr_t, p1_t, p2_t;
            if (!qf_t.ensure((size_t) T0 * half_up * 4, err) || !qr_t.ensure((size_t) T0 * half_up * 4, err) ||
                !p1_t.ensure((size_t) T0 * up_dim * 4, err) || !p2_t.ensure((size_t) T0 * up_dim * 4, err))
                return false;
            k_transpose_f32<<<(unsigned) (((size_t) half_up * T0 + 255) / 256), 256, 0, stream>>>(qfirst.f(), qf_t.f(), half_up, T0);
            k_transpose_f32<<<(unsigned) (((size_t) half_up * T0 + 255) / 256), 256, 0, stream>>>(qrest.f(), qr_t.f(), half_up, T0);
            const T* pw = f32("decoder.quantizer.rvq_first.output_proj.weight", {up_dim, half_up, 1}, err);
            const T* rw = f32("decoder.quantizer.rvq_rest.output_proj.weight", {up_dim, half_up, 1}, err);
            if (!err.empty()) return false;
            if (!linear_f32(qf_t.f(), T0, half_up, (const float*) pw->p, up_dim, nullptr, p1_t.f(), err)) return false;
            if (!linear_f32(qr_t.f(), T0, half_up, (const float*) rw->p, up_dim, nullptr, p2_t.f(), err)) return false;
            const size_t nlat = (size_t) T0 * up_dim;
            k_add_f32<<<(unsigned) ((nlat + 255) / 256), 256, 0, stream>>>(p1_t.f(), p2_t.f(), nlat);
            k_transpose_f32<<<(unsigned) ((nlat + 255) / 256), 256, 0, stream>>>(p1_t.f(), latent_b.f(), T0, up_dim);
        }

        // 2) pre_conv (causal conv1d up_dim -> latent, k=3), then transpose to [T0, latent]
        Buf pre_conv, seq_buf, tmp_b;
        if (!pre_conv.ensure((size_t) latent * T0 * 4, err) || !seq_buf.ensure((size_t) T0 * latent * 4, err))
            return false;
        {
            const T* cw = f32("decoder.pre_conv.conv.weight", {latent, up_dim, 3}, err);
            const T* cb = f32("decoder.pre_conv.conv.bias", {latent}, err);
            if (!err.empty()) return false;
            if (!conv1d_f32(latent_b.f(), up_dim, T0, "decoder.pre_conv.conv.weight",
                            reinterpret_cast<const float*>(cb->p), latent, 3, 1, pre_conv.f(), err)) return false;
        }
        k_transpose_f32<<<(unsigned) (((size_t) latent * T0 + 255) / 256), 256, 0, stream>>>(pre_conv.f(), seq_buf.f(), latent, T0);

        // 3) pre_transformer: input_proj latent->hidden, n_layers, output_proj hidden->latent
        Buf x, xn, q, k, v, attn, gate, up, act, down, trans_k, trans_v, hbuf;
        if (!x.ensure((size_t) T0 * hidden * 4, err) || !xn.ensure((size_t) T0 * hidden * 4, err) ||
            !q.ensure((size_t) T0 * n_heads * head_dim * 4, err) ||
            !k.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !v.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !attn.ensure((size_t) T0 * n_heads * head_dim * 4, err) ||
            !gate.ensure((size_t) T0 * 1024 * 4, err) || !up.ensure((size_t) T0 * 1024 * 4, err) ||
            !act.ensure((size_t) T0 * 1024 * 4, err) || !down.ensure((size_t) T0 * hidden * 4, err) ||
            !trans_k.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !trans_v.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !hbuf.ensure((size_t) T0 * latent * 4, err)) return false;
        {
            const T* iw = f32("decoder.pre_transformer.input_proj.weight", {hidden, latent}, err);
            const T* ib = f32("decoder.pre_transformer.input_proj.bias", {hidden}, err);
            if (!err.empty()) return false;
            if (!linear_f32(seq_buf.f(), T0, latent, (const float*) iw->p, hidden,
                            (const float*) ib->p, x.f(), err)) return false;
        }
        const int qdim = n_heads * head_dim, kvdim = n_kv * head_dim;
        Buf kc, vc, rope_tmp;
        if (!kc.ensure((size_t) n_layers * T0 * kvdim * 4, err) ||
            !vc.ensure((size_t) n_layers * T0 * kvdim * 4, err)) return false;
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
            const T* in_norm = f32(p + "input_layernorm.weight", {hidden}, err);
            const T* post_norm = f32(p + "post_attention_layernorm.weight", {hidden}, err);
            const T* qw = f32(p + "self_attn.q_proj.weight", {qdim, hidden}, err);
            const T* kw = f32(p + "self_attn.k_proj.weight", {kvdim, hidden}, err);
            const T* vw = f32(p + "self_attn.v_proj.weight", {kvdim, hidden}, err);
            const T* ow = f32(p + "self_attn.o_proj.weight", {hidden, qdim}, err);
            const T* attn_scale = f32(p + "self_attn_layer_scale.scale", {hidden}, err);
            const T* mlp_scale = f32(p + "mlp_layer_scale.scale", {hidden}, err);
            const T* gw = f32(p + "mlp.gate_proj.weight", {1024, hidden}, err);
            const T* uw = f32(p + "mlp.up_proj.weight", {1024, hidden}, err);
            const T* dw = f32(p + "mlp.down_proj.weight", {hidden, 1024}, err);
            if (!err.empty()) return false;
            k_rmsnorm_rows_f32<<<(unsigned) T0, 256, 0, stream>>>(x.f(), (const float*) in_norm->p, xn.f(), T0, hidden, eps);
            if (!linear_f32(xn.f(), T0, hidden, (const float*) qw->p, qdim, nullptr, q.f(), err)) return false;
            if (!linear_f32(xn.f(), T0, hidden, (const float*) kw->p, kvdim, nullptr, k.f(), err)) return false;
            if (!linear_f32(xn.f(), T0, hidden, (const float*) vw->p, kvdim, nullptr, v.f(), err)) return false;
            k_rope_f32<<<(unsigned) (T0 * n_heads), head_dim / 2, 0, stream>>>(q.f(), T0, n_heads, head_dim, 0, rope_theta);
            k_rope_f32<<<(unsigned) (T0 * n_kv), head_dim / 2, 0, stream>>>(k.f(), T0, n_kv, head_dim, 0, rope_theta);
            {
                const int smem = std::max(1, T0) * (int) sizeof(float);
                dim3 ag((unsigned) n_heads, (unsigned) T0);
                k_attn_causal_f32<<<ag, 128, (size_t) smem, stream>>>(q.f(), k.f(), v.f(), attn.f(), T0, 0, n_heads,
                                                              n_kv, head_dim, 1.0f / sqrtf((float) head_dim), sliding);
            }
            if (!linear_f32(attn.f(), T0, qdim, (const float*) ow->p, hidden, nullptr, xn.f(), err)) return false;
            // x += attn_scale * xn
            {
                const float* sc = (const float*) attn_scale->p;
                k_add_f32_scaled<<<(unsigned) (((size_t) T0 * hidden + 255) / 256), 256, 0, stream>>>(x.f(), xn.f(), sc, hidden, T0);
            }
            k_rmsnorm_rows_f32<<<(unsigned) T0, 256, 0, stream>>>(x.f(), (const float*) post_norm->p, xn.f(), T0, hidden, eps);
            if (!linear_f32(xn.f(), T0, hidden, (const float*) gw->p, 1024, nullptr, gate.f(), err)) return false;
            if (!linear_f32(xn.f(), T0, hidden, (const float*) uw->p, 1024, nullptr, up.f(), err)) return false;
            k_swiglu_f32<<<(unsigned) (((size_t) T0 * 1024 + 255) / 256), 256, 0, stream>>>(gate.f(), up.f(), (size_t) T0 * 1024);
            if (!linear_f32(gate.f(), T0, 1024, (const float*) dw->p, hidden, nullptr, down.f(), err)) return false;
            {
                const float* sc = (const float*) mlp_scale->p;
                k_add_f32_scaled<<<(unsigned) (((size_t) T0 * hidden + 255) / 256), 256, 0, stream>>>(x.f(), down.f(), sc, hidden, T0);
            }
        }
        {
            const T* nw = f32("decoder.pre_transformer.norm.weight", {hidden}, err);
            const T* ow = f32("decoder.pre_transformer.output_proj.weight", {latent, hidden}, err);
            const T* ob = f32("decoder.pre_transformer.output_proj.bias", {latent}, err);
            if (!err.empty()) return false;
            k_rmsnorm_rows_f32<<<(unsigned) T0, 256, 0, stream>>>(x.f(), (const float*) nw->p, xn.f(), T0, hidden, eps);
            if (!linear_f32(xn.f(), T0, hidden, (const float*) ow->p, latent, (const float*) ob->p, hbuf.f(), err))
                return false;
            // hbuf [T0, latent] -> transpose to [latent, T0]
            k_transpose_f32<<<(unsigned) (((size_t) T0 * latent + 255) / 256), 256, 0, stream>>>(hbuf.f(), seq_buf.f(), T0, latent);
        }
        // 4) upsample: two ConvTranspose1d(k=2,s=2)+ConvNeXt blocks at dim latent
        {
            Buf cur, up, tr, ln, p1, p2, actb, back;
            if (!cur.ensure((size_t) latent * T0 * 4, err)) return false;
            cudaMemcpy(cur.p, seq_buf.p, (size_t) latent * T0 * 4, cudaMemcpyDeviceToDevice);
            int Tlen = T0;
            for (int u = 0; u < 2; ++u) {
                const std::string p = "decoder.upsample." + std::to_string(u) + ".";
                const T* tw = f32(p + "0.conv.weight", {latent, latent, 2}, err);
                const T* tb = f32(p + "0.conv.bias", {latent}, err);
                const T* dw = f32(p + "1.dwconv.conv.weight", {latent, 1, 7}, err);
                const T* db = f32(p + "1.dwconv.conv.bias", {latent}, err);
                const T* nw = f32(p + "1.norm.weight", {latent}, err);
                const T* nb = f32(p + "1.norm.bias", {latent}, err);
                const T* pw1w = f32(p + "1.pwconv1.weight", {4 * latent, latent}, err);
                const T* pw1b = f32(p + "1.pwconv1.bias", {4 * latent}, err);
                const T* pw2w = f32(p + "1.pwconv2.weight", {latent, 4 * latent}, err);
                const T* pw2b = f32(p + "1.pwconv2.bias", {latent}, err);
                const T* gam = f32(p + "1.gamma", {latent}, err);
                if (!err.empty()) return false;
                const int Tup = Tlen * 2;
                if (!up.ensure((size_t) latent * Tup * 4, err) || !tr.ensure((size_t) Tup * latent * 4, err) ||
                    !ln.ensure((size_t) Tup * latent * 4, err) || !p1.ensure((size_t) Tup * 4 * latent * 4, err) ||
                    !p2.ensure((size_t) Tup * latent * 4, err) || !actb.ensure((size_t) latent * Tup * 4, err) ||
                    !back.ensure((size_t) latent * Tup * 4, err)) return false;
                if (!conv_transpose_f32(cur.f(), latent, Tlen, p + "0.conv.weight", reinterpret_cast<const float*>(tb->p),
                                        latent, 2, 2, up.f(), err)) return false;
                // depthwise causal conv on up [latent, Tup] -> actb
                {
                    const size_t n = (size_t) latent * Tup;
                    k_depthwise_conv1d_causal_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(
                        (const float*) dw->p, reinterpret_cast<const float*>(db->p), up.f(), actb.f(), latent, Tup, 7,
                        1, 6);
                    k_transpose_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(actb.f(), tr.f(), latent, Tup);
                    k_layernorm_f32<<<(unsigned) Tup, 256, 0, stream>>>(tr.f(), (const float*) nw->p, (const float*) nb->p, ln.f(),
                                                             Tup, latent, 1e-6f);
                    if (!linear_f32(ln.f(), Tup, latent, (const float*) pw1w->p, 4 * latent,
                                    (const float*) pw1b->p, p1.f(), err)) return false;
                    const size_t np1 = (size_t) Tup * 4 * latent;
                    k_gelu_f32<<<(unsigned) ((np1 + 255) / 256), 256, 0, stream>>>(p1.f(), np1);
                    if (!linear_f32(p1.f(), Tup, 4 * latent, (const float*) pw2w->p, latent,
                                    (const float*) pw2b->p, p2.f(), err)) return false;
                    k_mul_gamma_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(p2.f(), (const float*) gam->p, latent, Tup);
                    k_transpose_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(p2.f(), actb.f(), Tup, latent);
                    // actb = [latent, Tup] output of ConvNeXt; residual with up
                    const size_t nu = (size_t) latent * Tup;
                    k_add_f32<<<(unsigned) ((nu + 255) / 256), 256, 0, stream>>>(actb.f(), up.f(), nu);
                    cur.swap(actb);
                    Tlen = Tup;
                }
            }
            // 5) decoder blocks
            Buf c0, c1, c2, c3, c4;
            const int rates[4] = {8, 5, 4, 3};
            int Cin = latent, Tcur = Tlen;
            // decoder.0 conv1d latent -> dec_dim k=7
            {
                const T* cb = f32("decoder.decoder.0.conv.bias", {dec_dim}, err);
                if (!err.empty()) return false;
                if (!c0.ensure((size_t) dec_dim * Tcur * 4, err)) return false;
                if (!conv1d_f32(cur.f(), latent, Tcur, "decoder.decoder.0.conv.weight",
                                reinterpret_cast<const float*>(cb->p), dec_dim, 7, 1, c0.f(), err)) return false;
                Cin = dec_dim;
                cur.swap(c0);
            }
            for (int bi = 0; bi < 4; ++bi) {
                const std::string p = "decoder.decoder." + std::to_string(bi + 1) + ".block.";
                const int outdim = Cin / 2;
                const int rate = rates[bi];
                const int Tup = Tcur * rate;
                // block.0 SnakeBeta
                {
                    const T* a = f32(p + "0.alpha", {Cin}, err);
                    const T* b = f32(p + "0.beta", {Cin}, err);
                    if (!err.empty()) return false;
                    const size_t n = (size_t) Cin * Tcur;
                    k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), (const float*) a->p,
                                                                      (const float*) b->p, Cin, Tcur);
                }
                // block.1 ConvTranspose1d 2*rate stride rate
                const T* tb = f32(p + "1.conv.bias", {outdim}, err);
                if (!err.empty()) return false;
                if (!c1.ensure((size_t) outdim * Tup * 4, err)) return false;
                if (!conv_transpose_f32(cur.f(), Cin, Tcur, p + "1.conv.weight",
                                        reinterpret_cast<const float*>(tb->p), outdim, 2 * rate, rate, c1.f(), err))
                    return false;
                cur.swap(c1);
                Cin = outdim;
                Tcur = Tup;
                // block.2..4 residual units (dilations 1,3,9)
                for (int ru = 0; ru < 3; ++ru) {
                    const std::string rp = p + std::to_string(2 + ru) + ".";
                    const int dilation = ru == 0 ? 1 : (ru == 1 ? 3 : 9);
                    const T* a1 = f32(rp + "act1.alpha", {Cin}, err);
                    const T* b1 = f32(rp + "act1.beta", {Cin}, err);
                    const T* c1b = f32(rp + "conv1.conv.bias", {Cin}, err);
                    const T* a2 = f32(rp + "act2.alpha", {Cin}, err);
                    const T* b2 = f32(rp + "act2.beta", {Cin}, err);
                    const T* c2b = f32(rp + "conv2.conv.bias", {Cin}, err);
                    if (!err.empty()) return false;
                    if (!c2.ensure((size_t) Cin * Tcur * 4, err) || !c3.ensure((size_t) Cin * Tcur * 4, err))
                        return false;
                    const size_t n = (size_t) Cin * Tcur;
                    // c2 keeps the residual; cur is activated in place, then conv2 writes back into cur.
                    CK(cudaMemcpy(c2.p, cur.p, n * 4, cudaMemcpyDeviceToDevice));
                    k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), (const float*) a1->p,
                                                                      (const float*) b1->p, Cin, Tcur);
                    if (!conv1d_f32(cur.f(), Cin, Tcur, rp + "conv1.conv.weight",
                                    reinterpret_cast<const float*>(c1b->p), Cin, 7, dilation, c3.f(), err))
                        return false;
                    k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(c3.f(), (const float*) a2->p,
                                                                      (const float*) b2->p, Cin, Tcur);
                    if (!conv1d_f32(c3.f(), Cin, Tcur, rp + "conv2.conv.weight",
                                    reinterpret_cast<const float*>(c2b->p), Cin, 1, 1, cur.f(), err))
                        return false;
                    k_add_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), c2.f(), n);
                }
            }
            // decoder.5 SnakeBeta(mid_dim) + decoder.6 conv1d 7 -> 1
            {
                const T* a = f32("decoder.decoder.5.alpha", {Cin}, err);
                const T* b = f32("decoder.decoder.5.beta", {Cin}, err);
                const T* cb = f32("decoder.decoder.6.conv.bias", {1}, err);
                if (!err.empty()) return false;
                const size_t n = (size_t) Cin * Tcur;
                k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), (const float*) a->p, (const float*) b->p,
                                                                  Cin, Tcur);
                if (!c4.ensure((size_t) Tcur * 4, err)) return false;
                if (!conv1d_f32(cur.f(), Cin, Tcur, "decoder.decoder.6.conv.weight",
                                reinterpret_cast<const float*>(cb->p), 1, 7, 1, c4.f(), err)) return false;
                pcm.resize((size_t) Tcur);
                CK(cudaMemcpy(pcm.data(), c4.p, pcm.size() * 4, cudaMemcpyDeviceToHost));
                for (float& v : pcm) v = std::clamp(v, -1.f, 1.f);
            }
        }
        // decoder upsample rate sanity: T0 * upsample_rate should equal Tcur.
        if ((int) pcm.size() != frames * upsample_rate) {
            // The model's decode upsample rate is T0 * 1920; keep the computed waveform if lengths differ slightly.
        }
        return true;
    }

    // small auxiliary kernels declared through lambdas? (defined below as free helpers)
    bool load_all(const std::string& path, std::string& err);
    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    bool warmup(std::string& err);
};

// Additional kernels that need declarations before Impl? They are inside Impl inline asm-free functions:


bool Runtime::Impl::load_all(const std::string& path, std::string& err) {
    if (!init(err)) return false;
    return load_pack(path, err);
}

static std::string lower_str(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static float host_bf(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool Runtime::Impl::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out,
                               const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    const auto& g = pack;
    const int H = g.hidden, TH = g.text_hidden, FF = g.ff, NH = g.n_heads, NKV = g.n_kv, HD = g.head_dim;
    const int CV = g.codec_vocab, G = g.num_groups;
    const bool is_base = g.model_type == "base";
    if (is_base) {
        if (!p.reference_pcm || p.reference_samples <= 0) {
            err = "qwen3tts: base voice-clone models require reference audio";
            return false;
        }
        if (p.reference_rate != 24000) {
            err = "qwen3tts: base reference audio must be 24000 Hz";
            return false;
        }
    }
    const core::Json* tc = g.config.get("talker_config");
    if (!tc) { err = "qwen3tts: missing talker_config"; return false; }

    auto lookup_int = [&](const char* field, const std::string& name, int& val) -> bool {
        const core::Json* m = tc->get(field);
        if (!m || !m->is_object()) return false;
        const core::Json* v = m->get(name);
        if (!v || !v->is_number()) return false;
        val = (int) v->i64();
        return true;
    };
    std::string speaker = lower_str(p.speaker);
    bool has_speaker = false;
    int speaker_id = 0;
    bool is_dialect = false;
    std::string dialect;
    if (g.model_type == "custom_voice") {
        if (speaker.empty()) speaker = "serena";
        if (!lookup_int("spk_id", speaker, speaker_id)) {
            err = "qwen3tts: unknown speaker '" + p.speaker + "'";
            return false;
        }
        has_speaker = true;
        const core::Json* sd = tc->get("spk_is_dialect");
        if (sd && sd->is_object()) {
            const core::Json* v = sd->get(speaker);
            if (v) {
                if (v->is_string() && !v->s.empty()) { is_dialect = true; dialect = lower_str(v->s); }
                else if (v->type == core::Json::Type::Bool && v->b) { is_dialect = true; }
            }
        }
    }
    std::string lang = lower_str(p.language.empty() ? "auto" : p.language);
    int language_id = 0;
    bool has_lang = false;
    if (lang != "auto") {
        if (!lookup_int("codec_language_id", lang, language_id)) {
            err = "qwen3tts: unknown language '" + p.language + "'";
            return false;
        }
        has_lang = true;
    }
    if ((lang == "chinese" || lang == "auto") && has_speaker && is_dialect) {
        int d = 0;
        if (lookup_int("codec_language_id", dialect, d)) { language_id = d; has_lang = true; }
    }

    std::string instruct = p.instruct;
    if (g.model_type == "custom_voice" && g.config.get("tts_model_size") &&
        g.config.get("tts_model_size")->s == "0b6") instruct.clear();
    if (is_base) instruct.clear();

    std::string assistant = "<|im_start|>assistant\n" + p.text + "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<int32_t> input_ids32;
    if (!encode(assistant, input_ids32, err)) return false;
    std::vector<int> input_ids(input_ids32.begin(), input_ids32.end());
    if (input_ids.size() < 8) {
        err = "qwen3tts: prompt is too short";
        return false;
    }
    const int n_ids = (int) input_ids.size();

    auto project = [&](const std::vector<int>& ids, std::vector<float>& result) -> bool {
        std::vector<int> i32(ids.begin(), ids.end());
        return project_ids(i32, H, result, err);
    };
    std::vector<float> tts_proj;
    if (!project({g.tts_bos_id, g.tts_eos_id, g.tts_pad_id}, tts_proj)) return false;
    const float* tts_bos = tts_proj.data();
    const float* tts_eos = tts_proj.data() + H;
    const float* tts_pad = tts_proj.data() + 2 * H;

    std::vector<float> prompt;
    auto add_row_sum = [&](const float* a, const float* b) {
        const size_t base = prompt.size();
        prompt.resize(base + (size_t) H);
        for (int i = 0; i < H; ++i) prompt[base + (size_t) i] = a[i] + b[i];
    };
    auto add_row_single = [&](const float* a) {
        const size_t base = prompt.size();
        prompt.resize(base + (size_t) H);
        std::memcpy(prompt.data() + base, a, (size_t) H * sizeof(float));
    };
    auto append_rows = [&](const std::vector<float>& rows) { prompt.insert(prompt.end(), rows.begin(), rows.end()); };

    if (!instruct.empty()) {
        std::vector<int32_t> ins_ids;
        const std::string itext = "<|im_start|>user\n" + instruct + "<|im_end|>\n";
        if (!encode(itext, ins_ids, err)) return false;
        std::vector<int> iv(ins_ids.begin(), ins_ids.end());
        std::vector<float> rows;
        if (!project(iv, rows)) return false;
        append_rows(rows);
    }

    std::vector<int> role_ids(input_ids.begin(), input_ids.begin() + 3);
    std::vector<float> role_rows;
    if (!project(role_ids, role_rows)) return false;
    append_rows(role_rows);

    // codec conditioning embeddings
    std::vector<int> prefill_ids;
    if (!has_lang) prefill_ids = {g.codec_nothink_id, g.codec_think_bos_id, g.codec_think_eos_id};
    else prefill_ids = {g.codec_think_id, g.codec_think_bos_id, language_id, g.codec_think_eos_id};
    std::vector<float> pre_emb;
    if (!gather_embed_rows(codec_embedding, CV, prefill_ids, H, pre_emb, err)) return false;
    std::vector<float> tail_emb;
    if (!gather_embed_rows(codec_embedding, CV, {g.codec_pad_id, g.codec_bos_id}, H, tail_emb, err)) return false;
    std::vector<float> spk_emb;
    if (is_base) {
        if (g.speaker_enc_dim != H) {
            err = "qwen3tts: speaker embedding dim does not match talker hidden size";
            return false;
        }
        const bool ref_match = cache_ref_pcm.size() == (size_t) p.reference_samples &&
                               std::memcmp(cache_ref_pcm.data(), p.reference_pcm,
                                           (size_t) p.reference_samples * sizeof(float)) == 0;
        if (!ref_match) {
            cache_ref_pcm.assign(p.reference_pcm, p.reference_pcm + p.reference_samples);
            has_cache_spk = false;
            has_cache_codes = false;
        }
        if (has_cache_spk) {
            spk_emb = cache_spk;
        } else {
            if (!speaker_embed(p.reference_pcm, p.reference_samples, spk_emb, err)) return false;
            cache_spk = spk_emb;
            has_cache_spk = true;
        }
        has_speaker = true;
    } else if (has_speaker) {
        if (!gather_embed_rows(codec_embedding, CV, {speaker_id}, H, spk_emb, err)) return false;
    }
    std::vector<float> codec_in;
    codec_in.reserve(pre_emb.size() + spk_emb.size() + tail_emb.size());
    codec_in.insert(codec_in.end(), pre_emb.begin(), pre_emb.end());
    if (has_speaker) codec_in.insert(codec_in.end(), spk_emb.begin(), spk_emb.end());
    codec_in.insert(codec_in.end(), tail_emb.begin(), tail_emb.end());
    const int codec_rows = (int) (codec_in.size() / (size_t) H);

    std::vector<float> pad_emb;
    if (!gather_embed_rows(codec_embedding, CV, {g.codec_pad_id}, H, pad_emb, err)) return false;

    for (int j = 0; j < codec_rows - 2; ++j) add_row_sum(tts_pad, codec_in.data() + (size_t) j * H);
    add_row_sum(tts_bos, codec_in.data() + (size_t) (codec_rows - 2) * H);

    std::vector<float> trailing_rows;
    std::vector<int32_t> icl_prefix_codes;
    int icl_prefix_frames = 0;
    const std::vector<int> body_ids(input_ids.begin() + 3, input_ids.end() - 5);
    if (is_base && !p.reference_transcript.empty()) {
        // ICL voice clone: prompt carries the reference transcript + reference audio codes.
        std::vector<int> ref_codes;
        int ref_frames = 0;
        if (has_cache_codes) {
            ref_codes.assign(cache_ref_codes.begin(), cache_ref_codes.end());
            ref_frames = cache_ref_frames;
        } else {
            if (!tokenizer_encode(p.reference_pcm, p.reference_samples, ref_codes, ref_frames, err)) return false;
            cache_ref_codes.assign(ref_codes.begin(), ref_codes.end());
            cache_ref_frames = ref_frames;
            has_cache_codes = true;
        }
        icl_prefix_codes.assign(ref_codes.begin(), ref_codes.end());
        icl_prefix_frames = ref_frames;
        const std::string ref_text = "<|im_start|>assistant\n" + p.reference_transcript + "<|im_end|>\n";
        std::vector<int32_t> ref_ids32;
        if (!encode(ref_text, ref_ids32, err)) return false;
        if (ref_ids32.size() < 5) {
            err = "qwen3tts: reference transcript is too short";
            return false;
        }
        std::vector<int> ref_body(ref_ids32.begin() + 3, ref_ids32.end() - 2);
        std::vector<int> text_ids = ref_body;
        text_ids.insert(text_ids.end(), body_ids.begin(), body_ids.end());
        std::vector<float> text_rows;
        if (!text_ids.empty() && !project(text_ids, text_rows)) return false;
        text_rows.insert(text_rows.end(), tts_eos, tts_eos + H);
        const int T1 = (int) (text_rows.size() / (size_t) H);
        const int T2 = 1 + ref_frames;
        std::vector<float> ich_rows((size_t) T2 * H, 0.f);
        std::memcpy(ich_rows.data(), codec_in.data() + (size_t) (codec_rows - 1) * H, (size_t) H * sizeof(float));
        for (int t = 0; t < ref_frames; ++t) {
            float* dst = ich_rows.data() + (size_t) (t + 1) * H;
            const int c0 = ref_codes[(size_t) t * G];
            for (int i = 0; i < H; ++i) dst[i] = host_bf(h_codec_emb[(size_t) c0 * H + (size_t) i]);
            for (int j = 0; j < G - 1; ++j) {
                const auto& tab = h_cp_emb[(size_t) j];
                const int tok = ref_codes[(size_t) t * G + (size_t) (j + 1)];
                for (int i = 0; i < H; ++i) dst[i] += host_bf(tab[(size_t) tok * H + (size_t) i]);
            }
        }
        if (T1 > T2) {
            for (int r = 0; r < T2; ++r)
                add_row_sum(text_rows.data() + (size_t) r * H, ich_rows.data() + (size_t) r * H);
            trailing_rows.assign(text_rows.begin() + (size_t) T2 * H, text_rows.end());
        } else {
            for (int r = 0; r < T2; ++r) {
                const float* tr = r < T1 ? text_rows.data() + (size_t) r * H : tts_pad;
                add_row_sum(tr, ich_rows.data() + (size_t) r * H);
            }
            trailing_rows.assign(tts_pad, tts_pad + H);
        }
    } else if (is_base) {
        // generate_voice_clone defaults to non_streaming_mode=False: the first text token is in the prompt,
        // the remaining text tokens plus tts_eos are fed one per frame.
        const int first_text_id = input_ids[3];
        std::vector<float> first_row;
        if (!project({first_text_id}, first_row)) return false;
        add_row_sum(first_row.data(), codec_in.data() + (size_t) (codec_rows - 1) * H);
        std::vector<int> trailing_ids(input_ids.begin() + 4, input_ids.end() - 5);
        if (!trailing_ids.empty()) {
            std::vector<float> rows;
            if (!project(trailing_ids, rows)) return false;
            trailing_rows.insert(trailing_rows.end(), rows.begin(), rows.end());
        }
        trailing_rows.insert(trailing_rows.end(), tts_eos, tts_eos + H);
    } else {
        if (!body_ids.empty()) {
            std::vector<float> body_rows;
            if (!project(body_ids, body_rows)) return false;
            for (size_t r = 0; r < body_ids.size(); ++r)
                add_row_sum(body_rows.data() + r * (size_t) H, pad_emb.data());
        }
        add_row_sum(tts_eos, pad_emb.data());
        add_row_sum(tts_pad, codec_in.data() + (size_t) (codec_rows - 1) * H);
        trailing_rows.assign(tts_pad, tts_pad + H);
    }

    const int P = (int) (prompt.size() / (size_t) H);
    const int max_new = std::max(1, std::min(p.max_new_frames, 2048));
    const int max_seq = std::min(8192, P + max_new + 4);
    if (P + max_new + 4 > max_seq) {
        err = "qwen3tts: prompt + max_frames exceeds the 8192-token working context";
        return false;
    }
    Buf d_prompt, d_kc, d_vc, last_hidden, cp_kc, cp_vc, cp_in, cp_in_c, cp_out, cp_row_h, cp_row_c, logits_buf,
        talk_row_h, talk_logits_buf;
    if (!d_prompt.ensure((size_t) P * H * 4, err)) return false;
    CK(cudaMemcpy(d_prompt.p, prompt.data(), prompt.size() * 4, cudaMemcpyHostToDevice));
    const size_t trailing_count = trailing_rows.size() / (size_t) H;
    Buf trailing_dev;
    {
        std::vector<float> th(trailing_rows);
        th.insert(th.end(), tts_pad, tts_pad + H);
        if (!trailing_dev.ensure(th.size() * 4, err)) return false;
        CK(cudaMemcpy(trailing_dev.p, th.data(), th.size() * 4, cudaMemcpyHostToDevice));
    }
    const int kv_dim = NKV * HD;
    if (!d_kc.ensure((size_t) g.n_layers * max_seq * kv_dim * 4, err) ||
        !d_vc.ensure((size_t) g.n_layers * max_seq * kv_dim * 4, err) ||
        !last_hidden.ensure((size_t) H * 4, err) || !cp_out.ensure((size_t) g.cp_hidden * 4, err) ||
        !cp_kc.ensure((size_t) g.cp_layers * 18 * g.cp_kv * g.cp_head_dim * 4, err) ||
        !cp_vc.ensure((size_t) g.cp_layers * 18 * g.cp_kv * g.cp_head_dim * 4, err) ||
        !cp_in.ensure((size_t) 2 * H * 4, err) || !cp_in_c.ensure((size_t) 2 * g.cp_hidden * 4, err) ||
        !cp_row_h.ensure((size_t) H * 4, err) || !cp_row_c.ensure((size_t) g.cp_hidden * 4, err) ||
        !logits_buf.ensure((size_t) std::max(CV, g.cp_vocab) * 4, err) ||
        !talk_row_h.ensure((size_t) H * 4, err) || !talk_logits_buf.ensure((size_t) CV * 4, err)) return false;

    Buf talk_pos_buf, cp_pos_buf, cp_tok_buf, cp_t0_buf;
    if (!talk_pos_buf.ensure(4, err) || !cp_pos_buf.ensure(18 * 4, err) || !cp_tok_buf.ensure(16 * 4, err) ||
        !cp_t0_buf.ensure(4, err))
        return false;
    {
        int cppos[18];
        for (int i = 0; i < 18; ++i) cppos[i] = i;
        CK(cudaMemcpy(cp_pos_buf.p, cppos, sizeof cppos, cudaMemcpyHostToDevice));
    }
    const int* cp_pos_dev = reinterpret_cast<const int*>(cp_pos_buf.p);
    const int* cp_t0_dev = reinterpret_cast<const int*>(cp_t0_buf.p);
    LayerScratch tsc, csc;
    // CUDA graph(s) for the code predictor: greedy runs the whole 15-codebook chain on the GPU in one graph;
    // sampling captures each decode position and replays it every frame.
    struct GraphSet {
        std::vector<cudaGraphExec_t> execs;
        cudaGraphExec_t greedy_exec = nullptr;
        ~GraphSet() {
            for (cudaGraphExec_t e : execs)
                if (e) cudaGraphExecDestroy(e);
            if (greedy_exec) cudaGraphExecDestroy(greedy_exec);
        }
    } cp_graphs;
    bool use_cp_graphs = true;
    const bool cp_greedy = p.temperature <= 0.f;
    {
        const int cqdim = g.cp_heads * g.cp_head_dim, ckv = g.cp_kv * g.cp_head_dim;
        if (!csc.ensure(2, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv, g.cp_head_dim, err) ||
            !csc.qkv.ensure((size_t) (cqdim + 2 * ckv) * 4, err) ||
            !csc.gu.ensure((size_t) 2 * g.cp_ff * 4, err))
            return false;
        if (cp_greedy) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                use_cp_graphs = false;
            } else {
                bool ok = true;
                k_copy_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(last_hidden.f(), cp_in.f(), (size_t) H);
                k_gather_bf16_tok_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                    codec_embedding, cp_t0_dev, cp_in.f() + H, H);
                const float* row0 = cp_in.f();
                const float* row1 = cp_in.f() + H;
                if (H != g.cp_hidden) {
                    ok = gemv_bf16_f32(cp_in.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                       cp_proj_b, cp_in_c.f(), err);
                    row0 = cp_in_c.f();
                    row1 = row0 + g.cp_hidden;
                    if (ok)
                        ok = gemv_bf16_f32(cp_in.f() + H, H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                           cp_proj_b, cp_in_c.f() + g.cp_hidden, err);
                }
                if (ok)
                    ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                        g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 0, row0, 1,
                                        cp_final_norm, cp_out.f(), csc, cp_pos_dev, 18, err);
                if (ok)
                    ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                        g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 1, row1, 1,
                                        cp_final_norm, cp_out.f(), csc, cp_pos_dev + 1, 18, err);
                if (ok)
                    ok = gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[0], g.cp_vocab, nullptr, 0,
                                       nullptr, 0, nullptr, logits_buf.f(), err);
                int* toks = reinterpret_cast<int*>(cp_tok_buf.p);
                for (int j = 0; j < G - 1 && ok; ++j) {
                    k_argmax_f32<<<1, 256, 0, stream>>>(logits_buf.f(), g.cp_vocab, toks + j + 1);
                    if (j < G - 2) {
                        k_gather_bf16_tok_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                            cp_codec_embedding[(size_t) j], toks + j + 1, cp_row_h.f(), H);
                        const float* cin = cp_row_h.f();
                        if (H != g.cp_hidden) {
                            ok = gemv_bf16_f32(cp_row_h.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                               cp_proj_b, cp_row_c.f(), err);
                            cin = cp_row_c.f();
                        }
                        if (ok)
                            ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                                g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18,
                                                2 + j, cin, 1, cp_final_norm, cp_out.f(), csc, cp_pos_dev + j + 2,
                                                18, err);
                        if (ok)
                            ok = gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[(size_t) (j + 1)],
                                               g.cp_vocab, nullptr, 0, nullptr, 0, nullptr, logits_buf.f(), err);
                    }
                }
                const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
                if (!ok || ec != cudaSuccess) {
                    if (graph) cudaGraphDestroy(graph);
                    use_cp_graphs = false;
                } else {
                    const cudaError_t ie = cudaGraphInstantiateWithFlags(&cp_graphs.greedy_exec, graph, 0);
                    cudaGraphDestroy(graph);
                    use_cp_graphs = ie == cudaSuccess;
                }
            }
        } else {
            for (int j = 0; j < G - 2 && use_cp_graphs; ++j) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    use_cp_graphs = false;
                    break;
                }
                bool ok = true;
                const float* cin = cp_row_h.f();
                if (H != g.cp_hidden) {
                    ok = gemv_bf16_f32(cp_row_h.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                       cp_proj_b, cp_row_c.f(), err);
                    cin = cp_row_c.f();
                }
                if (ok)
                    ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                        g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 2 + j, cin, 1,
                                        cp_final_norm, cp_out.f(), csc, cp_pos_dev + j + 2, 18, err);
                if (ok)
                    ok = gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[(size_t) (j + 1)], g.cp_vocab,
                                       nullptr, 0, nullptr, 0, nullptr, logits_buf.f(), err);
                const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
                if (!ok || ec != cudaSuccess) {
                    if (graph) cudaGraphDestroy(graph);
                    use_cp_graphs = false;
                    break;
                }
                cudaGraphExec_t exec = nullptr;
                const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                if (ie != cudaSuccess) {
                    use_cp_graphs = false;
                    break;
                }
                cp_graphs.execs.push_back(exec);
            }
        }
    }
    if (!forward_layers(talker_layers, g.n_layers, H, FF, NH, NKV, HD, g.eps, g.rope_theta, d_kc.f(), d_vc.f(),
                        max_seq, 0, d_prompt.f(), P, talker_final_norm, last_hidden.f(), tsc, nullptr, 0, err))
        return false;

    std::vector<int32_t> codes;
    codes.reserve((size_t) max_new * (size_t) G);
    std::vector<int> hist;
    std::mt19937_64 rng(p.seed != 0 ? p.seed : 0x9e3779b97f4a7c15ull);
    std::vector<float> logits_host((size_t) CV);
    std::vector<int> frame_codes((size_t) G);
    bool stopped = false;
    int frames = 0;

    auto talk_logits = [&]() -> bool {
        if (!gemv_bf16_f32(last_hidden.f(), H, codec_head_bf, CV, nullptr, 0, nullptr, 0, nullptr,
                           talk_logits_buf.f(), err))
            return false;
        CK(cudaMemcpy(logits_host.data(), talk_logits_buf.p, (size_t) CV * 4, cudaMemcpyDeviceToHost));
        return true;
    };
    if (!talk_logits()) return false;

    // Talker decode graph: rows=1, position read from device to reuse one graph across frames.
    struct TalkGraph {
        cudaGraphExec_t exec = nullptr;
        ~TalkGraph() {
            if (exec) cudaGraphExecDestroy(exec);
        }
    } talk_graph;
    bool use_talk_graph = true;
    {
        if (!tsc.ensure(1, H, FF, NH, NKV, HD, err) ||
            !tsc.qkv.ensure((size_t) (NH * HD + 2 * NKV * HD) * 4, err) ||
            !tsc.gu.ensure((size_t) 2 * FF * 4, err))
            return false;
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            use_talk_graph = false;
        } else {
            bool ok = forward_layers(talker_layers, g.n_layers, H, FF, NH, NKV, HD, g.eps, g.rope_theta,
                                     d_kc.f(), d_vc.f(), max_seq, 0, talk_row_h.f(), 1, talker_final_norm,
                                     last_hidden.f(), tsc, reinterpret_cast<const int*>(talk_pos_buf.p), max_seq,
                                     err);
            if (ok)
                ok = gemv_bf16_f32(last_hidden.f(), H, codec_head_bf, CV, nullptr, 0, nullptr, 0, nullptr,
                                   talk_logits_buf.f(), err);
            const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
            if (!ok || ec != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                use_talk_graph = false;
            } else {
                const cudaError_t ie = cudaGraphInstantiateWithFlags(&talk_graph.exec, graph, 0);
                cudaGraphDestroy(graph);
                use_talk_graph = ie == cudaSuccess;
            }
        }
    }
    auto read_talk_logits = [&]() -> bool {
        const cudaError_t e = cudaMemcpyAsync(logits_host.data(), talk_logits_buf.p, (size_t) CV * 4,
                                              cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) {
            err = std::string("qwen3tts: talker logits copy failed: ") + cudaGetErrorString(e);
            return false;
        }
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (se != cudaSuccess) {
            err = std::string("qwen3tts: talker logits sync failed: ") + cudaGetErrorString(se);
            return false;
        }
        return true;
    };

    while (frames < max_new) {
        if (stop && stop()) { stopped = true; break; }
        // min_new_tokens = 2 from the reference wrapper: the first two steps cannot stop.
        if (frames < 2) logits_host[(size_t) g.codec_eos_id] = -INFINITY;
        int t0 = sample_host(logits_host, hist, p, true, rng);
        if (t0 == g.codec_eos_id) break;
        frame_codes[0] = t0;

        // Code predictor: prefill [past_hidden, codec_embedding(t0)], then 15 codebooks.
        if (use_cp_graphs && cp_greedy) {
            k_set_int<<<1, 1, 0, stream>>>(reinterpret_cast<int*>(cp_t0_buf.p), t0);
            const cudaError_t le = cudaGraphLaunch(cp_graphs.greedy_exec, stream);
            if (le != cudaSuccess) {
                err = std::string("qwen3tts: code predictor greedy graph failed: ") + cudaGetErrorString(le);
                return false;
            }
            int htoks[16] = {};
            const cudaError_t ce = cudaMemcpyAsync(htoks, reinterpret_cast<const int*>(cp_tok_buf.p) + 1,
                                                   15 * sizeof(int), cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                err = std::string("qwen3tts: code predictor tokens copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
            const cudaError_t se = cudaStreamSynchronize(stream);
            if (se != cudaSuccess) {
                err = std::string("qwen3tts: code predictor tokens sync failed: ") + cudaGetErrorString(se);
                return false;
            }
            for (int j = 0; j < G - 1; ++j) frame_codes[(size_t) (j + 1)] = htoks[j];
        } else {
            k_copy_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(last_hidden.f(), cp_in.f(), (size_t) H);
            k_gather_bf16_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(codec_embedding, t0,
                                                                                     cp_in.f() + H, H);
            const float* cp_pre_input = cp_in.f();
            if (H != g.cp_hidden) {
                if (!linear_f32(cp_in.f(), 2, H, cp_proj_w, g.cp_hidden, cp_proj_b, cp_in_c.f(), err)) return false;
                cp_pre_input = cp_in_c.f();
            }
            if (!forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv, g.cp_head_dim,
                                g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 0, cp_pre_input, 2, cp_final_norm,
                                cp_out.f(), csc, nullptr, 0, err))
                return false;
            std::vector<float> cpl((size_t) g.cp_vocab);
            auto read_cp_logits = [&](std::vector<float>& dst) -> bool {
                const cudaError_t e = cudaMemcpyAsync(dst.data(), logits_buf.p, dst.size() * 4,
                                                      cudaMemcpyDeviceToHost, stream);
                if (e != cudaSuccess) {
                    err = std::string("qwen3tts: cp logits copy failed: ") + cudaGetErrorString(e);
                    return false;
                }
                const cudaError_t se = cudaStreamSynchronize(stream);
                if (se != cudaSuccess) {
                    err = std::string("qwen3tts: cp logits sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
                return true;
            };
            if (use_cp_graphs) {
                if (!gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[0], g.cp_vocab, nullptr, 0, nullptr, 0,
                                   nullptr, logits_buf.f(), err))
                    return false;
                if (!read_cp_logits(cpl)) return false;
                std::vector<int> nohist;
                frame_codes[1] = sample_host(cpl, nohist, p, false, rng);
                for (int j = 0; j < G - 2; ++j) {
                    k_gather_bf16_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                        cp_codec_embedding[(size_t) j], frame_codes[(size_t) (j + 1)], cp_row_h.f(), H);
                    const cudaError_t le = cudaGraphLaunch(cp_graphs.execs[(size_t) j], stream);
                    if (le != cudaSuccess) {
                        err = std::string("qwen3tts: code predictor graph failed: ") + cudaGetErrorString(le);
                        return false;
                    }
                    if (!read_cp_logits(cpl)) return false;
                    frame_codes[(size_t) (j + 2)] = sample_host(cpl, nohist, p, false, rng);
                }
            } else {
                for (int j = 0; j < G - 1; ++j) {
                    if (!gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[(size_t) j], g.cp_vocab, nullptr, 0,
                                       nullptr, 0, nullptr, logits_buf.f(), err))
                        return false;
                    if (!read_cp_logits(cpl)) return false;
                    std::vector<int> nohist;
                    const int tok = sample_host(cpl, nohist, p, false, rng);
                    frame_codes[(size_t) (j + 1)] = tok;
                    if (j < G - 2) {
                        k_gather_bf16_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                            cp_codec_embedding[(size_t) j], tok, cp_row_h.f(), H);
                        const float* cin = cp_row_h.f();
                        if (H != g.cp_hidden) {
                            if (!gemv_bf16_f32(cp_row_h.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                               cp_proj_b, cp_row_c.f(), err))
                                return false;
                            cin = cp_row_c.f();
                        }
                        if (!forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                            g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 2 + j,
                                            cin, 1, cp_final_norm, cp_out.f(), csc, cp_pos_dev + j + 2, 18, err))
                            return false;
                    }
                }
            }
        }
        for (int c = 0; c < G; ++c) codes.push_back(frame_codes[(size_t) c]);
        hist.push_back(t0);
        ++frames;
        out.frames = frames;
        if (frames >= max_new) break;

        // Next Talker row: sum of the frame's 16 codec embeddings + the current trailing text row.
        {
            const size_t trail_idx = (size_t) (frames - 1) < trailing_count ? (size_t) (frames - 1)
                                                                            : trailing_count;
            FrameEmbArg ea{};
            ea.t[0] = codec_embedding;
            ea.ids[0] = t0;
            for (int j = 0; j < G - 1; ++j) {
                ea.t[j + 1] = cp_codec_embedding[(size_t) j];
                ea.ids[j + 1] = frame_codes[(size_t) (j + 1)];
            }
            k_frame_row_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(ea, trailing_dev.f() + trail_idx * (size_t) H,
                                                                   talk_row_h.f(), H);
        }
        const int pos = P + frames - 1;
        k_set_int<<<1, 1, 0, stream>>>(reinterpret_cast<int*>(talk_pos_buf.p), pos);
        if (use_talk_graph) {
            const cudaError_t le = cudaGraphLaunch(talk_graph.exec, stream);
            if (le != cudaSuccess) {
                err = std::string("qwen3tts: talker graph failed: ") + cudaGetErrorString(le);
                return false;
            }
            if (!read_talk_logits()) return false;
        } else {
            if (!forward_layers(talker_layers, g.n_layers, H, FF, NH, NKV, HD, g.eps, g.rope_theta, d_kc.f(),
                                d_vc.f(), max_seq, pos, talk_row_h.f(), 1, talker_final_norm, last_hidden.f(), tsc,
                                reinterpret_cast<const int*>(talk_pos_buf.p), max_seq, err))
                return false;
            if (!talk_logits()) return false;
        }
    }
    if (!stopped && frames == 0) {
        err = "qwen3tts: model produced no audio frames";
        return false;
    }
    out.codes = std::move(codes);
    out.frames = frames;
    out.sample_rate = g.sample_rate;
    if (p.codec_decode && frames > 0) {
        if (icl_prefix_frames > 0) {
            // The Python wrapper decodes reference codes + generated codes and cuts the reference prefix.
            std::vector<int32_t> all;
            all.reserve(icl_prefix_codes.size() + out.codes.size());
            all.insert(all.end(), icl_prefix_codes.begin(), icl_prefix_codes.end());
            all.insert(all.end(), out.codes.begin(), out.codes.end());
            std::vector<float> full;
            if (!codec_decode(all, icl_prefix_frames + frames, full, err)) return false;
            const double cut_d = (double) icl_prefix_frames / (double) (icl_prefix_frames + frames) * (double) full.size();
            const size_t trim = (size_t) cut_d;
            if (trim >= full.size()) {
                err = "qwen3tts: decoder output is shorter than the reference prefix";
                return false;
            }
            out.pcm.assign(full.begin() + (long long) trim, full.end());
        } else {
            if (!codec_decode(out.codes, frames, out.pcm, err)) return false;
        }
    }
    return true;
}

bool Runtime::Impl::warmup(std::string& err) {
    auto encode = [](const std::string&, std::vector<int32_t>& ids, std::string&) -> bool {
        ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        return true;
    };
    SynthParams wp;
    wp.text = "warmup";
    wp.speaker = "Serena";
    wp.language = "Auto";
    wp.max_new_frames = 2;
    wp.temperature = 0.f;
    wp.repetition_penalty = 1.05f;
    wp.seed = 1;
    std::vector<float> zeros(12000, 0.f);
    if (pack.model_type == "base") {
        wp.reference_pcm = zeros.data();
        wp.reference_samples = (int) zeros.size();
        wp.reference_rate = 24000;
        wp.reference_transcript = "warmup";
    }
    SynthOutput wo;
    std::string werr;
    // The first run can fail on unusual dummy prompts; warmup is best effort.
    synthesize(wp, encode, wo, [] { return false; }, werr);
    std::vector<int32_t> codes((size_t) 32 * (size_t) pack.num_groups, 0);
    std::vector<float> pcm;
    codec_decode(codes, 32, pcm, werr);
    (void) err;
    return true;
}

Runtime::Runtime() : impl_(new Impl) {}
Runtime::~Runtime() = default;

bool Runtime::load(const std::string& pack_path, std::string& err) {
    if (loaded_) return true;
    if (!impl_->load_all(pack_path, err)) return false;
    loaded_ = true;
    sample_rate_ = impl_->pack.sample_rate;
    num_groups_ = impl_->pack.num_groups;
    return true;
}

bool Runtime::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                         std::string& err) {
    if (!loaded_) { err = "qwen3tts: model is not loaded"; return false; }
    return impl_->synthesize(p, encode, out, stop, err);
}

bool Runtime::warmup(std::string& err) {
    if (!loaded_) { err = "qwen3tts: model is not loaded"; return false; }
    return impl_->warmup(err);
}

}  // namespace basalt::models::qwen3tts
