// src/models/cosyvoice2/cuda_kernels.cuh - CUDA support for the CosyVoice2 GPU runtime: device buffers, an F32
// cuBLASLt GEMM/linear, and the elementwise / norm / softmax / conv / attention kernels the networks use. The CPU
// runtime in math.hpp remains the reference; every kernel is checked against it stage by stage.
#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::cosyvoice2 {

constexpr float kCudaPi = 3.14159265358979323846f;

#define CK_CUDA(x)                                                                                               \
    do {                                                                                                         \
        const cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                                 \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                                               \
            return false;                                                                                        \
        }                                                                                                        \
    } while (0)

#define CB_CUDA(x)                                                                                               \
    do {                                                                                                         \
        const cublasStatus_t s_ = (x);                                                                           \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                       \
            err = std::string(#x) + ": cublas status " + std::to_string((int) s_);                               \
            return false;                                                                                        \
        }                                                                                                        \
    } while (0)

// Per-thread inference stream; DevicePool syncs it before recycling a block.
inline cudaStream_t& tls_cuda_stream_slot() {
    static thread_local cudaStream_t s = nullptr;
    return s;
}

struct DevicePool {
    static constexpr size_t kMaxCachedBytes = 512ull << 20;
    std::mutex mu;
    std::map<size_t, std::vector<void*>> free_blocks;
    size_t cached_bytes = 0;
    size_t evicted_bytes = 0;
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
            cached_bytes -= it->first;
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
        cudaStream_t stream = tls_cuda_stream_slot();
        const cudaError_t sync = stream ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
        if (sync != cudaSuccess) {
            cudaFree(p);
            return;
        }
        std::lock_guard<std::mutex> lk(mu);
        free_blocks[n].push_back(p);
        cached_bytes += n;
        // Shape history is unbounded, but cached VRAM is not: evict the largest free block until the
        // cache fits. A later smaller request can still reuse a smaller remaining block.
        while (cached_bytes > kMaxCachedBytes && !free_blocks.empty()) {
            auto largest = free_blocks.end();
            --largest;
            void* q = largest->second.back();
            const size_t freed = largest->first;
            largest->second.pop_back();
            cached_bytes -= freed;
            if (largest->second.empty()) free_blocks.erase(largest);
            if (cudaFree(q) == cudaSuccess) evicted_bytes += freed;
        }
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
        if (!p) { err = "cosyvoice2: cudaMalloc failed"; return false; }
        bytes = got;
        return true;
    }
    float* f() const { return reinterpret_cast<float*>(p); }
    int32_t* i32() const { return reinterpret_cast<int32_t*>(p); }
    void swap(Buf& o) { std::swap(p, o.p); std::swap(bytes, o.bytes); }
};

// F32 GEMM: C[M,N] = A[M,K] * B[K,N] (both row-major), using cuBLAS column-major with swapped operands.
inline bool gemm_f32(cublasHandle_t handle, const float* A, const float* B, float* C, int M, int K, int N,
                     cudaStream_t stream, std::string& err) {
    CB_CUDA(cublasSetStream(handle, stream));
    const float alpha = 1.f, beta = 0.f;
    // cuBLAS is column-major: C^T[N,M] = B^T[N,K] * A^T[K,M] with leading dimensions N, N, M.
    CB_CUDA(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
    return true;
}

// Torch nn.Linear: Y[M,N] = X[M,K] * W[N,K]^T. cuBLAS with B = W^T [K,N] handled by OP_T on W.
inline bool linear_f32(cublasHandle_t handle, const float* X, const float* W, float* Y, int M, int K, int N,
                       cudaStream_t stream, std::string& err) {
    CB_CUDA(cublasSetStream(handle, stream));
    const float alpha = 1.f, beta = 0.f;
    // Y^T[N,M] = W[N,K] * X^T[K,M]; W is [N,K] row-major = [K,N] column-major, so use OP_T on W to get [N,K].
    CB_CUDA(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, X, K, &beta, Y, N));
    return true;
}

static __global__ void k_add_bias_f32(float* y, const float* b, int rows, int cols) {
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x)
        y[(size_t) r * cols + c] += b[c];
}

static __global__ void k_rmsnorm_f32(const float* x, const float* g, float* y, int rows, int dim, float eps) {
    const int r = blockIdx.x;
    const float* xp = x + (size_t) r * dim;
    float* yp = y + (size_t) r * dim;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xp[i];
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yp[i] = xp[i] * inv * g[i];
}

static __global__ void k_layernorm_f32(const float* x, const float* g, const float* b, float* y, int rows, int dim,
                                float eps) {
    const int r = blockIdx.x;
    const float* xp = x + (size_t) r * dim;
    float* yp = y + (size_t) r * dim;
    __shared__ float red[256];
    float sum = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xp[i];
        sum += v;
        sq += v * v;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float mean = red[0] / dim;
    __syncthreads();
    float var = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xp[i] - mean;
        var += d * d;
    }
    red[threadIdx.x] = var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yp[i] = (xp[i] - mean) * inv * g[i] + b[i];
}

static __global__ void k_softmax_rows_f32(const float* x, float* y, int rows, int dim) {
    const int r = blockIdx.x;
    const float* xp = x + (size_t) r * dim;
    float* yp = y + (size_t) r * dim;
    __shared__ float red[256];
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) mx = fmaxf(mx, xp[i]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float e = expf(xp[i] - mx);
        yp[i] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yp[i] *= inv;
}

static __global__ void k_act_f32(float* x, int64_t n, int act) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        float r = v;
        switch (act) {
        case 0: r = fmaxf(0.f, v); break;                                  // relu
        case 1: r = v >= 0.f ? v : 0.1f * v; break;                        // leaky 0.1
        case 2: r = v >= 0.f ? v : 0.01f * v; break;                       // leaky 0.01
        case 3: r = v >= 0.f ? v : expf(v) - 1.f; break;                   // elu
        case 4: r = 1.f / (1.f + expf(-v)); break;                         // sigmoid
        case 5: r = tanhf(v); break;                                       // tanh
        case 6: r = v / (1.f + expf(-v)); break;                           // silu
        case 7: r = v * tanhf(logf(1.f + expf(v))); break;                 // mish
        case 8: r = 0.5f * v * (1.f + erff(v / 1.4142135381698608f)); break;  // gelu erf
        }
        x[i] = r;
    }
}

static __global__ void k_snake_f32(float* x, int64_t n, int C, int T, const float* alpha) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / T);
        const float al = alpha[c];
        const float v = x[i];
        const float s = sinf(v * al);
        x[i] = v + (1.f / (al + 1e-9f)) * s * s;
    }
}

// Conv1d, single image [Cin, Lin] -> [Cout, Lout]; explicit left/right padding and dilation.
static __global__ void k_conv1d_f32(const float* x, const float* w, const float* b, float* y, int Cin, int Cout, int Lin,
                             int K, int groups, int stride, int pad_l, int dilation) {
    const int Lout = (Lin + 2 * pad_l - dilation * (K - 1) - 1) / stride + 1;
    const int CinG = Cin / groups, CoutG = Cout / groups;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) Cout * Lout;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int co = (int) (idx / Lout);
        const int o = (int) (idx % Lout);
        const int g = co / CoutG;
        float acc = b ? b[co] : 0.f;
        for (int ci = 0; ci < CinG; ++ci) {
            const int c_in = g * CinG + ci;
            const float* xp = x + (size_t) c_in * Lin;
            const float* wp = w + ((size_t) co * CinG + ci) * K;
            for (int k = 0; k < K; ++k) {
                const int i = o * stride - pad_l + k * dilation;
                if (i >= 0 && i < Lin) acc += xp[i] * wp[k];
            }
        }
        y[(size_t) co * Lout + o] = acc;
    }
}

// ConvTranspose1d, single image [Cin, Lin] -> [Cout, Lout]; torch weight [Cin, Cout, K].
static __global__ void k_conv_transpose1d_f32(const float* x, const float* w, const float* b, float* y, int Cin, int Cout,
                                       int Lin, int K, int stride, int pad) {
    const int Lout = (Lin - 1) * stride - 2 * pad + K;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) Cout * Lout;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int co = (int) (idx / Lout);
        const int o = (int) (idx % Lout);
        float acc = b ? b[co] : 0.f;
        for (int ci = 0; ci < Cin; ++ci) {
            const float* xp = x + (size_t) ci * Lin;
            const float* wp = w + ((size_t) ci * Cout + co) * K;
            for (int k = 0; k < K; ++k) {
                const int t = o + pad - k;
                if (t < 0 || t % stride != 0) continue;
                const int i = t / stride;
                if (i >= 0 && i < Lin) acc += xp[i] * wp[k];
            }
        }
        y[(size_t) co * Lout + o] = acc;
    }
}

// Scaled dot-product attention over [B, H, T, D]; optional additive mask [B, T, T]. One block per (b, h, t):
// threads cooperate on the scores (each owns a subset of keys) and on the output (each owns a subset of dims).
static __global__ void k_attention_f32(const float* q, const float* k, const float* v, const float* mask, float* out, int B,
                                int H, int T, int D, float scale) {
    const int idx = blockIdx.x;   // one block per (b, h, t) query; threads cooperate inside the block
    if (idx >= B * H * T) return;
    const int b = idx / (H * T);
    const int ht = idx % (H * T);
    const int h = ht / T, t = ht % T;
    const float* qp = q + (((size_t) b * H + h) * T + t) * D;
    extern __shared__ float scores[];   // T floats
    __shared__ float red[256];
    // scores: each thread owns a subset of keys
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        const float* kp = k + (((size_t) b * H + h) * T + j) * D;
        float s = 0.f;
        for (int d = 0; d < D; ++d) s += qp[d] * kp[d];
        s *= scale;
        if (mask) s += mask[((size_t) b * T + t) * T + j];
        scores[j] = s;
        mx = fmaxf(mx, s);
    }
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        scores[j] = expf(scores[j] - mx);
        sum += scores[j];
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    __syncthreads();
    // output: each thread owns a subset of dims, loops all keys
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < T; ++j) {
            const float p = scores[j] * inv;
            acc += p * v[(((size_t) b * H + h) * T + j) * D + d];
        }
        out[(((size_t) b * H + h) * T + t) * D + d] = acc;
    }
}

}  // namespace basalt::models::cosyvoice2
