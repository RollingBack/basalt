// src/models/fishdrama3/dac_cuda.cu - Drama 3 DAC decode on device FP32.
#include "basalt/models/fishdrama3/dac_cuda.hpp"

#include "basalt/core/progress.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::models::fishdrama3 {

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)
#define CB(x)                                                                                      \
    do {                                                                                           \
        cublasStatus_t s_ = (x);                                                                   \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                         \
            err = std::string(#x) + " failed: " + std::to_string((int) s_);                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

namespace dac_detail {

// Active DAC CUDA stream for launches/copies (null = legacy default stream).
inline thread_local cudaStream_t tls_dac_stream = nullptr;
inline cudaStream_t dac_s() { return tls_dac_stream; }

struct WsPool {
    std::vector<float*> slabs;
    float* base = nullptr;
    size_t cap = 0, used = 0;
    void reset() {
        // Drop overflow slabs from a prior push; bump again from the first slab.
        for (size_t i = 1; i < slabs.size(); ++i) cudaFree(slabs[i]);
        if (slabs.size() > 1) slabs.resize(1);
        used = 0;
        if (!slabs.empty()) {
            base = slabs[0];
            cap = first_cap_;
        }
    }
    void release() {
        for (float* s : slabs) cudaFree(s);
        slabs.clear();
        base = nullptr;
        cap = used = first_cap_ = 0;
    }
    bool ensure(size_t elems, std::string& err) {
        if (elems <= first_cap_ && !slabs.empty()) {
            reset();
            return true;
        }
        release();
        float* s = nullptr;
        cudaError_t e = cudaMalloc(&s, elems * sizeof(float));
        if (e != cudaSuccess) {
            err = std::string("dac workspace: ") + cudaGetErrorString(e);
            return false;
        }
        slabs.push_back(s);
        base = s;
        first_cap_ = cap = elems;
        used = 0;
        return true;
    }
    float* take(size_t elems, std::string& err) {
        if (elems == 0) return base;
        if (used + elems > cap) {
            // Grow: new slab for this allocation (pointers in prior slabs stay valid).
            const size_t want = std::max(elems, size_t(16ull << 20));
            float* s = nullptr;
            cudaError_t e = cudaMalloc(&s, want * sizeof(float));
            if (e != cudaSuccess) {
                err = "dac: workspace exhausted";
                return nullptr;
            }
            slabs.push_back(s);
            base = s;
            cap = want;
            used = 0;
        }
        float* p = base + used;
        used += elems;
        return p;
    }
    void give_back(float* p, size_t elems) {
        // LIFO reclaim on the current slab only.
        if (!p || elems == 0 || !base) return;
        if (p + elems == base + used && used >= elems) used -= elems;
    }

  private:
    size_t first_cap_ = 0;
};
inline thread_local WsPool* tls_pool = nullptr;

inline cudaError_t dac_memcpy(void* dst, const void* src, size_t n, cudaMemcpyKind k) {
    if (dac_s()) return cudaMemcpyAsync(dst, src, n, k, dac_s());
    return cudaMemcpy(dst, src, n, k);
}
inline cudaError_t dac_memset(void* dst, int v, size_t n) {
    if (dac_s()) return cudaMemsetAsync(dst, v, n, dac_s());
    return cudaMemset(dst, v, n);
}

constexpr float kNormEps = 1e-5f;
constexpr int kPostDim = 1024;
constexpr int kPostHeads = 16;
constexpr int kPostHeadDim = 64;
constexpr int kPostInter = 3072;
constexpr int kPostWindow = 128;
constexpr float kRopeBase = 10000.f;

struct DevBuf {
    float* p = nullptr;
    size_t n = 0;
    bool pooled = false;
    bool alloc(size_t elems, std::string& err) {
        free();
        n = elems;
        if (elems == 0) return true;
        if (tls_pool) {
            p = tls_pool->take(elems, err);
            pooled = true;
            return p != nullptr;
        }
        CK(cudaMalloc(&p, elems * sizeof(float)));
        pooled = false;
        return true;
    }
    void free() {
        if (p && pooled && tls_pool) tls_pool->give_back(p, n);
        else if (p && !pooled) cudaFree(p);
        p = nullptr;
        n = 0;
        pooled = false;
    }
    ~DevBuf() { free(); }
};

__global__ void k_snake(const float* x, const float* alpha, float* y, int C, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * T) return;
    int c = i / T;
    float a = alpha[c];
    float inv = 1.0f / (a + 1e-9f);
    float v = x[i];
    float s = sinf(a * v);
    y[i] = v + inv * s * s;
}
__global__ void k_gelu(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    // Match host dac_cpu.cpp: exact GELU via erf (nn.GELU default).
    x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}
__global__ void k_tanh(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(x[i]);
}
__global__ void k_rms_norm(const float* x, const float* w, float* y, int T, int D) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = x + (size_t) t * D;
    float* out = y + (size_t) t * D;
    double ss = 0.0;   // double accumulation, like the host path
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += (double) row[i] * (double) row[i];
    __shared__ double sh[256];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float scale = (float) (1.0 / sqrt(sh[0] / (double) D + (double) kNormEps));
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] = row[i] * scale * w[i];
}
__global__ void k_layer_norm(const float* x, const float* w, const float* b, float* y, int T, int D) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = x + (size_t) t * D;
    float* out = y + (size_t) t * D;
    double msum = 0.0;   // double accumulation, like the host path
    for (int i = threadIdx.x; i < D; i += blockDim.x) msum += (double) row[i];
    __shared__ double sh[256];
    sh[threadIdx.x] = msum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const double mean = sh[0] / (double) D;
    __syncthreads();   // all threads must finish reading sh[0] before it is overwritten
    double var = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const double d = (double) row[i] - mean;
        var += d * d;
    }
    sh[threadIdx.x] = var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = (float) (1.0 / sqrt(sh[0] / (double) D + 1e-6));
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        out[i] = ((float) ((double) row[i] - mean) * inv) * w[i] + b[i];   // match host cast order
}
__global__ void k_cf_to_bt(const float* z, float* x, int C, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * T) return;
    int c = i / T, t = i % T;
    x[(size_t) t * C + c] = z[i];
}
__global__ void k_bt_to_cf(const float* x, float* z, int C, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * T) return;
    int t = i / C, c = i % C;
    z[(size_t) c * T + t] = x[i];
}
__global__ void k_add_bias_rows(float* y, const float* bias, int T, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * N) y[i] += bias[i % N];
}
__global__ void k_axpy_scale(float* x, const float* delta, const float* gamma, int T, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    x[i] += delta[i] * gamma[i % D];
}
__global__ void k_mul_gamma_bt(float* x, const float* gamma, int T, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    x[i] *= gamma[i % C];
}
__global__ void k_residual_cf_bt(const float* up, const float* seq, float* cur, int C, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * T) return;
    int c = i / T, t = i % T;
    cur[i] = up[i] + seq[(size_t) t * C + c];
}
__global__ void k_swiglu(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    a[i] = (v / (1.0f + expf(-v))) * b[i];
}
__global__ void k_split_qkv(const float* qkv, float* q, float* k, float* v, int T, int D) {
    const int64_t n = (int64_t) T * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / D), d = (int) (i - (int64_t) t * D);
        const float* src = qkv + (size_t) t * 3 * (size_t) D;
        q[(size_t) t * D + d] = src[d];
        k[(size_t) t * D + d] = src[D + d];
        v[(size_t) t * D + d] = src[2 * D + d];
    }
}
__global__ void k_rope(float* x, int T, int H, int D, float base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * H;
    if (idx >= n) return;
    int t = idx / H;
    float* row = x + (size_t) idx * D;
    for (int i = 0; i < D; i += 2) {
        float freq = 1.0f / powf(base, (float) (i / 2) / (float) (D / 2));
        float angle = (float) t * freq;
        float c = cosf(angle), s = sinf(angle);
        float a = row[i], b = row[i + 1];
        row[i] = a * c - b * s;
        row[i + 1] = a * s + b * c;
    }
}
__global__ void k_rope_abs(float* x, int T, int H, int D, float base, int pos0) {
    const int half = D / 2;
    const int64_t n = (int64_t) T * H * half;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int hf = (int) (i % half);
        const int64_t idx = i / half;
        const int t = (int) (idx / H);
        float* const row = x + (size_t) idx * D;
        const int d = 2 * hf;
        const float freq = 1.0f / powf(base, (float) hf / (float) half);
        const float angle = (float) (pos0 + t) * freq;
        const float c = cosf(angle), s = sinf(angle);
        const float a = row[d], b = row[d + 1];
        row[d] = a * c - b * s;
        row[d + 1] = a * s + b * c;
    }
}
// q [n,H,D]; k/v cache [cache_len,H,D]; absolute query positions start at pos0; cache rows are absolute cache_start..
__global__ void k_window_attn_stream(const float* q, const float* k, const float* v, float* out, int n, int cache_len,
                                     int heads, int head_dim, int window, float scale, int pos0, int cache_start) {
    int h = blockIdx.x;
    int qi = blockIdx.y;
    if (h >= heads || qi >= n) return;
    int p = pos0 + qi;
    int first = max(cache_start, p - window + 1);
    int last = p;   // inclusive
    int count = last - first + 1;
    if (count < 1) return;
    const float* qr = q + ((size_t) qi * heads + h) * head_dim;
    extern __shared__ float sm[];
    float* scores = sm;
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        int abs_j = first + j;
        int ci = abs_j - cache_start;
        const float* kr = k + ((size_t) ci * heads + h) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += (double) qr[d] * (double) kr[d];
        scores[j] = (float) dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = scores[0];
        for (int j = 1; j < count; ++j) m = fmaxf(m, scores[j]);
        double z = 0.0;
        for (int j = 0; j < count; ++j) {
            scores[j] = expf(scores[j] - m);
            z += (double) scores[j];
        }
        float inv = (float) (1.0 / z);
        for (int j = 0; j < count; ++j) scores[j] *= inv;
    }
    __syncthreads();
    float* orow = out + ((size_t) qi * heads + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < count; ++j) {
            int ci = first + j - cache_start;
            const float* vr = v + ((size_t) ci * heads + h) * head_dim;
            acc += scores[j] * vr[d];
        }
        orow[d] = acc;
    }
}
__global__ void k_join_hist(const float* hist, const float* x, float* joined, int C, int pad, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int Tin = pad + n;
    if (i >= C * Tin) return;
    int c = i / Tin, t = i % Tin;
    if (t < pad) joined[i] = hist ? hist[(size_t) c * pad + t] : 0.f;
    else joined[i] = x[(size_t) c * n + (t - pad)];
}
__global__ void k_tail_hist(const float* joined, float* hist, int C, int Tin, int pad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * pad) return;
    int c = i / pad, t = i % pad;
    hist[i] = joined[(size_t) c * Tin + (Tin - pad + t)];
}
__global__ void k_copy_slice_cf(const float* src, float* dst, int C, int src_T, int dst_T, int src_off) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * dst_T) return;
    int c = i / dst_T, t = i % dst_T;
    dst[i] = src[(size_t) c * src_T + src_off + t];
}
__global__ void k_window_attn(const float* q, const float* k, const float* v, float* out, int T, int heads,
                              int head_dim, int window, float scale) {
    // One block per (head, query); threads reduce over keys.
    int h = blockIdx.x;
    int qi = blockIdx.y;
    if (h >= heads || qi >= T) return;
    int start = max(0, qi - window + 1);
    int n = qi - start + 1;
    const float* qr = q + ((size_t) qi * heads + h) * head_dim;
    extern __shared__ float sm[];
    float* scores = sm;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float* kr = k + ((size_t) (start + j) * heads + h) * head_dim;
        double dot = 0.0;   // double dot, like the host path
        for (int d = 0; d < head_dim; ++d) dot += (double) qr[d] * (double) kr[d];
        scores[j] = (float) dot * scale;   // host casts the dot to float before scaling
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = scores[0];
        for (int j = 1; j < n; ++j) m = fmaxf(m, scores[j]);
        double z = 0.0;
        for (int j = 0; j < n; ++j) {
            scores[j] = expf(scores[j] - m);
            z += (double) scores[j];
        }
        float inv = (float) (1.0 / z);
        for (int j = 0; j < n; ++j) scores[j] *= inv;
    }
    __syncthreads();
    float* orow = out + ((size_t) qi * heads + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        // Host accumulates the weighted value sum in float, in this same key order, so float matches it exactly.
        float acc = 0.f;
        for (int j = 0; j < n; ++j) {
            const float* vr = v + ((size_t) (start + j) * heads + h) * head_dim;
            acc += scores[j] * vr[d];
        }
        orow[d] = acc;
    }
}

// Dense causal conv1d (groups 1, stride 1): 64x128 output tiles, 8 input channels a chunk staged in shared memory;
// same per-output sum order as k_conv1d_causal (bias then ic ascending, k ascending).
__global__ void __launch_bounds__(256) k_conv1d_dense_tiled(const float* __restrict__ W, const float* __restrict__ B,
                                                             const float* __restrict__ xp, float* __restrict__ y,
                                                             int Cin, int Cout, int Tin, int Tout, int K, int dilation) {
    constexpr int BM = 64, BT = 128, BC = 8, KS = 8, XS = 192;
    __shared__ float Ws[BC * KS * BM];
    __shared__ float Xs[BC * XS];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int oc0 = blockIdx.x * BM, t0 = blockIdx.y * BT;
    const int span = BT + (K - 1) * dilation;
    float acc[4][8];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int oc = oc0 + tx + 16 * a;
        const float bv = (B && oc < Cout) ? B[oc] : 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) acc[a][b] = bv;
    }
    for (int ic0 = 0; ic0 < Cin; ic0 += BC) {
        const int nc = min(BC, Cin - ic0);
        for (int p = tid; p < BM * nc * K; p += 256) {
            const int loc = p / (nc * K), rem = p - loc * (nc * K);
            const int ic = rem / K, k = rem - ic * K;
            const int oc = oc0 + loc;
            Ws[(ic * KS + k) * BM + loc] =
                oc < Cout ? W[((size_t) oc * Cin + (ic0 + ic)) * K + k] : 0.f;
        }
        for (int p = tid; p < nc * span; p += 256) {
            const int ic = p / span, s = p - ic * span;
            const int ti = t0 + s;
            Xs[ic * XS + s] = ti < Tin ? xp[(size_t) (ic0 + ic) * Tin + ti] : 0.f;
        }
        __syncthreads();
        for (int ic = 0; ic < nc; ++ic) {
            const float* xrow = Xs + ic * XS;
            const float* wic = Ws + ic * KS * BM;
            for (int k = 0; k < K; ++k) {
                const float* wk = wic + k * BM;
                float wv[4], xv[8];
#pragma unroll
                for (int a = 0; a < 4; ++a) wv[a] = wk[tx + 16 * a];
#pragma unroll
                for (int b = 0; b < 8; ++b) xv[b] = xrow[ty + 16 * b + k * dilation];
#pragma unroll
                for (int a = 0; a < 4; ++a)
#pragma unroll
                    for (int b = 0; b < 8; ++b) acc[a][b] += wv[a] * xv[b];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int oc = oc0 + tx + 16 * a;
        if (oc >= Cout) continue;
        float* yrow = y + (size_t) oc * Tout;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int t = t0 + ty + 16 * b;
            if (t < Tout) yrow[t] = acc[a][b];
        }
    }
}

// Dense conv_transpose1d: one output phase tr = q*stride + r per blockIdx.z, 64 output channels x 128 q a block;
// same per-output sum order as k_conv_transpose (bias then valid k ascending, ic ascending).
__global__ void __launch_bounds__(256) k_conv_transpose_tiled(const float* __restrict__ W, const float* __restrict__ B,
                                                               const float* __restrict__ x, float* __restrict__ raw,
                                                               int Cin, int Cout, int len, int Tout_raw, int K, int stride) {
    constexpr int BM = 64, BT = 128, BC = 16;
    __shared__ float Ws[BC * BM];
    __shared__ float Xs[BC * BT];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r = blockIdx.z, oc0 = blockIdx.x * BM, q0 = blockIdx.y * BT;
    float acc[4][8];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int oc = oc0 + tx + 16 * a;
        const float bv = (B && oc < Cout) ? B[oc] : 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) acc[a][b] = bv;
    }
    for (int k = r, m = 0; k < K; k += stride, ++m) {
        for (int ic0 = 0; ic0 < Cin; ic0 += BC) {
            const int nc = min(BC, Cin - ic0);
            for (int p = tid; p < nc * BT; p += 256) {
                const int ic = p / BT, s = p - ic * BT;
                const int t = q0 + s - m;
                Xs[ic * BT + s] = (t >= 0 && t < len) ? x[(size_t) (ic0 + ic) * len + t] : 0.f;
            }
            for (int p = tid; p < nc * BM; p += 256) {
                const int ic = p / BM, loc = p - ic * BM;
                const int oc = oc0 + loc;
                Ws[ic * BM + loc] =
                    oc < Cout ? W[((size_t) (ic0 + ic) * Cout + oc) * K + k] : 0.f;
            }
            __syncthreads();
            for (int ic = 0; ic < nc; ++ic) {
                const float* wrow = Ws + ic * BM;
                const float* xrow = Xs + ic * BT;
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const float w = wrow[tx + 16 * a];
#pragma unroll
                    for (int b = 0; b < 8; ++b) acc[a][b] += w * xrow[ty + 16 * b];
                }
            }
            __syncthreads();
        }
    }
    const int Q = (Tout_raw + stride - 1) / stride;
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int oc = oc0 + tx + 16 * a;
        if (oc >= Cout) continue;
        float* yrow = raw + (size_t) oc * Tout_raw;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int q = q0 + ty + 16 * b;
            if (q >= Q) continue;
            const int tr = q * stride + r;
            if (tr < Tout_raw) yrow[tr] = acc[a][b];
        }
    }
}

// Causal conv1d: channels-first. Matches host padding in dac_cpu.cpp.
__global__ void k_conv1d_causal(const float* W, const float* B, const float* xp, float* y, int Cin, int Cout, int Tin,
                                int Tout, int K, int stride, int dilation, int groups) {
    int o = blockIdx.x;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= Cout || t >= Tout) return;
    int in_per = Cin / groups;
    int out_per = Cout / groups;
    int g = o / out_per;
    float acc = B ? B[o] : 0.f;
    for (int ic = 0; ic < in_per; ++ic) {
        int i = g * in_per + ic;
        const float* wrow = W + ((size_t) o * in_per + ic) * K;
        for (int k = 0; k < K; ++k) {
            int ti = t * stride + k * dilation;
            acc += wrow[k] * xp[(size_t) i * Tin + ti];
        }
    }
    y[(size_t) o * Tout + t] = acc;
}

__global__ void k_pad_left(const float* x, float* xp, int C, int T, int Tin, int pad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * Tin) return;
    int c = i / Tin, t = i % Tin;
    if (t < pad || t >= pad + T) xp[i] = 0.f;
    else xp[i] = x[(size_t) c * T + (t - pad)];
}

__global__ void k_conv_transpose(const float* W, const float* B, const float* x, float* raw, int Cin, int Cout, int T,
                                 int Tout_raw, int K, int stride) {
    int oc = blockIdx.x;
    int tr = blockIdx.y * blockDim.x + threadIdx.x;
    if (oc >= Cout || tr >= Tout_raw) return;
    float acc = B ? B[oc] : 0.f;
    // Gather contributions where t*stride + k == tr, iterating the kernel taps (O(K), not O(T)).
    for (int k = 0; k < K; ++k) {
        int rem = tr - k;
        if (rem < 0 || (rem % stride) != 0) continue;
        int t = rem / stride;
        if (t >= T) continue;
        for (int ic = 0; ic < Cin; ++ic) {
            const float* w = W + ((size_t) ic * Cout + oc) * K;
            acc += w[k] * x[(size_t) ic * T + t];
        }
    }
    raw[(size_t) oc * Tout_raw + tr] = acc;
}

__global__ void k_unpad_right(const float* raw, float* y, int C, int Tout_raw, int Tout, int pad_left) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * Tout) return;
    int c = i / Tout, t = i % Tout;
    y[i] = raw[(size_t) c * Tout_raw + pad_left + t];
}

__global__ void k_add_codebooks_folded(const float* table, const int32_t* ids, float* z, int T, int latent_dim,
                                       int sem_vocab, int res_vocab, int n_residual, int sem_rows) {
    const int o = blockIdx.x;
    const int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= latent_dim || t >= T) return;
    int id = ids[t];
    if (id < 0) id = 0;
    if (id >= sem_vocab) id = sem_vocab - 1;
    float acc = table[(size_t) id * latent_dim + o];
    for (int i = 0; i < n_residual; ++i) {
        int rid = ids[(size_t) (i + 1) * T + t];
        if (rid < 0) rid = 0;
        if (rid >= res_vocab) rid = res_vocab - 1;
        acc += table[(size_t) (sem_rows + i * res_vocab + rid) * latent_dim + o];
    }
    z[(size_t) o * T + t] = acc;
}

__global__ void k_residual_trim(const float* y, const float* c1, float* cur, int chout, int Tin, int T1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= chout * T1) return;
    int c = i / T1, t = i % T1;
    cur[i] = y[(size_t) c * Tin + t] + c1[i];
}

int grid(int n, int bs = 256) { return (n + bs - 1) / bs; }

bool gemm_f32(cublasHandle_t blas, const float* X, const float* W, float* Y, int M, int N, int K, std::string& err) {
    const float one = 1.f, zero = 0.f;
    // Y[M,N] = X[M,K] @ W[N,K]^T
    CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_32F, K, X, CUDA_R_32F, K, &zero, Y,
                    CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return true;
}

bool conv1d_causal_gpu(cublasHandle_t /*blas*/, const float* W, const float* B, const float* x, int Cin, int Cout, int T,
                       int K, int stride, int dilation, int groups, DevBuf& y, std::string& err) {
    const int pad = (K - 1) * dilation + 1 - stride;
    const int kernel_eff = (K - 1) * dilation + 1;
    const float n_frames2 = ((float) T - (float) kernel_eff + (float) pad) / (float) stride + 1.f;
    const int ideal = ((int) ceilf(n_frames2) - 1) * stride + (kernel_eff - pad);
    const int extra = ideal - T;
    const int Tin = T + pad + std::max(extra, 0);
    const int Tout = (Tin - kernel_eff) / stride + 1;
    DevBuf xp;
    if (!xp.alloc((size_t) Cin * Tin, err)) return false;
    k_pad_left<<<grid(Cin * Tin), 256, 0, dac_s()>>>(x, xp.p, Cin, T, Tin, pad);
    if (!y.alloc((size_t) Cout * Tout, err)) return false;
    dim3 blk(256);
    dim3 grd(Cout, grid(Tout, 256));
    k_conv1d_causal<<<grd, blk, 0, dac_s()>>>(W, B, xp.p, y.p, Cin, Cout, Tin, Tout, K, stride, dilation, groups);
    CK(cudaGetLastError());
    return true;
}

bool conv_transpose_gpu(const float* W, const float* B, const float* x, int Cin, int Cout, int T, int K, int stride,
                        DevBuf& y, std::string& err) {
    const int Tout_raw = (T - 1) * stride + K;
    DevBuf raw;
    if (!raw.alloc((size_t) Cout * Tout_raw, err)) return false;
    CK(dac_memset(raw.p, 0, raw.n * sizeof(float)));
    // Use gather kernel (writes each output once)
    dim3 grd(Cout, grid(Tout_raw, 256));
    k_conv_transpose<<<grd, 256, 0, dac_s()>>>(W, B, x, raw.p, Cin, Cout, T, Tout_raw, K, stride);
    CK(cudaGetLastError());
    const int pad = K - stride;
    const int pad_right = (int) ceil((double) pad);
    const int pad_left = pad - pad_right;
    const int Tout = Tout_raw - pad_left - pad_right;
    if (!y.alloc((size_t) Cout * Tout, err)) return false;
    k_unpad_right<<<grid(Cout * Tout), 256, 0, dac_s()>>>(raw.p, y.p, Cout, Tout_raw, Tout, pad_left);
    CK(cudaGetLastError());
    return true;
}

bool run_post_gpu(cublasHandle_t blas, const float* d_w, const std::vector<DacCpu::PostLayer>& layers,
                  const DacCpu::Tensor& norm, DevBuf& x /*[T,D]*/, int T, int window, std::string& err) {
    DevBuf scratch, qkv, attn_out, ff_a, ff_b, q, k, v;
    if (!scratch.alloc((size_t) T * kPostDim, err)) return false;
    if (!qkv.alloc((size_t) T * 3 * kPostDim, err)) return false;
    if (!attn_out.alloc((size_t) T * kPostDim, err)) return false;
    if (!ff_a.alloc((size_t) T * kPostInter, err)) return false;
    if (!ff_b.alloc((size_t) T * kPostInter, err)) return false;
    if (!q.alloc((size_t) T * kPostDim, err)) return false;
    if (!k.alloc((size_t) T * kPostDim, err)) return false;
    if (!v.alloc((size_t) T * kPostDim, err)) return false;
    const float scale = 1.0f / sqrtf((float) kPostHeadDim);
    for (size_t li = 0; li < layers.size(); ++li) {
        basalt::core::progress_at("speak dac", (int64_t) li);
        basalt::core::progress_beat();
        const auto& L = layers[li];
        k_rms_norm<<<T, 256, 0, dac_s()>>>(x.p, d_w + L.attn_norm.off, scratch.p, T, kPostDim);
        if (!gemm_f32(blas, scratch.p, d_w + L.wqkv.off, qkv.p, T, 3 * kPostDim, kPostDim, err)) return false;
        k_split_qkv<<<grid(T * kPostDim), 256, 0, dac_s()>>>(qkv.p, q.p, k.p, v.p, T, kPostDim);
        k_rope<<<grid(T * kPostHeads), 256, 0, dac_s()>>>(q.p, T, kPostHeads, kPostHeadDim, kRopeBase);
        k_rope<<<grid(T * kPostHeads), 256, 0, dac_s()>>>(k.p, T, kPostHeads, kPostHeadDim, kRopeBase);
        CK(dac_memset(attn_out.p, 0, attn_out.n * sizeof(float)));
        dim3 grd(kPostHeads, T);
        size_t smem = (size_t) window * sizeof(float);
        k_window_attn<<<grd, 64, smem, dac_s()>>>(q.p, k.p, v.p, attn_out.p, T, kPostHeads, kPostHeadDim, window, scale);
        CK(cudaGetLastError());
        if (!gemm_f32(blas, attn_out.p, d_w + L.wo.off, scratch.p, T, kPostDim, kPostDim, err)) return false;
        k_axpy_scale<<<grid(T * kPostDim), 256, 0, dac_s()>>>(x.p, scratch.p, d_w + L.attn_scale.off, T, kPostDim);
        k_rms_norm<<<T, 256, 0, dac_s()>>>(x.p, d_w + L.ffn_norm.off, scratch.p, T, kPostDim);
        if (!gemm_f32(blas, scratch.p, d_w + L.w1.off, ff_a.p, T, kPostInter, kPostDim, err)) return false;
        if (!gemm_f32(blas, scratch.p, d_w + L.w3.off, ff_b.p, T, kPostInter, kPostDim, err)) return false;
        k_swiglu<<<grid(T * kPostInter), 256, 0, dac_s()>>>(ff_a.p, ff_b.p, T * kPostInter);
        if (!gemm_f32(blas, ff_a.p, d_w + L.w2.off, scratch.p, T, kPostDim, kPostInter, err)) return false;
        k_axpy_scale<<<grid(T * kPostDim), 256, 0, dac_s()>>>(x.p, scratch.p, d_w + L.ffn_scale.off, T, kPostDim);
    }
    k_rms_norm<<<T, 256, 0, dac_s()>>>(x.p, d_w + norm.off, scratch.p, T, kPostDim);
    CK(dac_memcpy(x.p, scratch.p, (size_t) T * kPostDim * sizeof(float), cudaMemcpyDeviceToDevice));
    return true;
}

struct Hist {
    float* p = nullptr;
    int ch = 0;
    int cols = 0;
    Hist() = default;
    Hist(const Hist&) = delete;
    Hist& operator=(const Hist&) = delete;
    ~Hist() { release(); }
    bool ensure(int c, int t, std::string& err) {
        if (p && ch == c && cols == t) return true;
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
        ch = c;
        cols = t;
        if (c < 1 || t < 1) return true;
        // Histories outlive one push; never take them from the bump workspace.
        WsPool* saved = tls_pool;
        tls_pool = nullptr;
        CK(cudaMalloc(&p, (size_t) c * (size_t) t * sizeof(float)));
        tls_pool = saved;
        CK(dac_memset(p, 0, (size_t) c * (size_t) t * sizeof(float)));
        return true;
    }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        ch = cols = 0;
    }
};

bool conv1d_stream(const float* W, const float* B, const float* x, int Cin, int Cout, int n, int K, int dilation,
                   int groups, Hist& hist, DevBuf& y, std::string& err) {
    const int pad = (K - 1) * dilation;   // stride 1
    if (!hist.ensure(Cin, pad, err)) return false;
    DevBuf joined;
    if (!joined.alloc((size_t) Cin * (size_t) (pad + n), err)) return false;
    k_join_hist<<<grid(Cin * (pad + n)), 256, 0, dac_s()>>>(hist.p, x, joined.p, Cin, pad, n);
    if (!y.alloc((size_t) Cout * (size_t) n, err)) return false;
    if (groups == 1 && K >= 1 && K <= 7 && (K - 1) * dilation <= 64) {
        dim3 grd((unsigned) ((Cout + 63) / 64), (unsigned) ((n + 127) / 128));
        k_conv1d_dense_tiled<<<grd, 256, 0, dac_s()>>>(W, B, joined.p, y.p, Cin, Cout, pad + n, n, K, dilation);
    } else {
        dim3 grd(Cout, grid(n, 256));
        k_conv1d_causal<<<grd, 256, 0, dac_s()>>>(W, B, joined.p, y.p, Cin, Cout, pad + n, n, K, 1, dilation, groups);
    }
    CK(cudaGetLastError());
    if (pad > 0) {
        k_tail_hist<<<grid(Cin * pad), 256, 0, dac_s()>>>(joined.p, hist.p, Cin, pad + n, pad);
        CK(cudaGetLastError());
    }
    return true;
}

bool conv_transpose_stream(const float* W, const float* B, const float* x, int Cin, int Cout, int n, int K, int stride,
                           Hist& hist, DevBuf& y, std::string& err) {
    const int have = hist.cols;
    const int len = have + n;
    DevBuf joined;
    if (!joined.alloc((size_t) Cin * (size_t) len, err)) return false;
    if (have > 0)
        k_join_hist<<<grid(Cin * len), 256, 0, dac_s()>>>(hist.p, x, joined.p, Cin, have, n);
    else
        CK(dac_memcpy(joined.p, x, (size_t) Cin * (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice));
    const int Tout_raw = (len - 1) * stride + K;
    DevBuf raw;
    if (!raw.alloc((size_t) Cout * (size_t) Tout_raw, err)) return false;
    if (stride > 0 && stride <= 65535 && K >= 1 && K <= 64) {
        const int Q = (Tout_raw + stride - 1) / stride;
        dim3 grd((unsigned) ((Cout + 63) / 64), (unsigned) ((Q + 127) / 128), (unsigned) stride);
        k_conv_transpose_tiled<<<grd, 256, 0, dac_s()>>>(W, B, joined.p, raw.p, Cin, Cout, len, Tout_raw, K, stride);
    } else {
        dim3 grd(Cout, grid(Tout_raw, 256));
        k_conv_transpose<<<grd, 256, 0, dac_s()>>>(W, B, joined.p, raw.p, Cin, Cout, len, Tout_raw, K, stride);
    }
    CK(cudaGetLastError());
    const int pad = K - stride;
    const int pad_right = (int) ceil((double) pad);
    const int pad_left = pad - pad_right;
    const int full = Tout_raw - pad_left - pad_right;
    const int skip = have * stride;
    const int keep = n * stride;
    if (skip + keep > full) {
        err = "dac stream: transpose slice";
        return false;
    }
    if (!y.alloc((size_t) Cout * (size_t) keep, err)) return false;
    k_unpad_right<<<grid(Cout * keep), 256, 0, dac_s()>>>(raw.p, y.p, Cout, Tout_raw, keep, pad_left + skip);
    CK(cudaGetLastError());
    const int carry = std::min((K + stride - 1) / stride - 1, len);
    if (!hist.ensure(Cin, carry, err)) return false;
    if (carry > 0) {
        k_tail_hist<<<grid(Cin * carry), 256, 0, dac_s()>>>(joined.p, hist.p, Cin, len, carry);
        CK(cudaGetLastError());
    }
    return true;
}

bool run_post_stream(cublasHandle_t blas, const float* d_w, const std::vector<DacCpu::PostLayer>& layers,
                     const DacCpu::Tensor& norm, DevBuf& x /*[n,D]*/, int n, int pos0, int window,
                     std::vector<DevBuf>& keys, std::vector<DevBuf>& values, std::vector<int>& cache_len,
                     int& cache_start, std::string& err) {
    DevBuf scratch, qkv, attn_out, ff_a, ff_b, q, k, v;
    if (!scratch.alloc((size_t) n * kPostDim, err)) return false;
    if (!qkv.alloc((size_t) n * 3 * kPostDim, err)) return false;
    if (!attn_out.alloc((size_t) n * kPostDim, err)) return false;
    if (!ff_a.alloc((size_t) n * kPostInter, err)) return false;
    if (!ff_b.alloc((size_t) n * kPostInter, err)) return false;
    if (!q.alloc((size_t) n * kPostDim, err)) return false;
    if (!k.alloc((size_t) n * kPostDim, err)) return false;
    if (!v.alloc((size_t) n * kPostDim, err)) return false;
    const float scale = 1.0f / sqrtf((float) kPostHeadDim);
    const size_t row = (size_t) kPostHeads * kPostHeadDim;
    for (size_t li = 0; li < layers.size(); ++li) {
        const auto& L = layers[li];
        k_rms_norm<<<n, 256, 0, dac_s()>>>(x.p, d_w + L.attn_norm.off, scratch.p, n, kPostDim);
        if (!gemm_f32(blas, scratch.p, d_w + L.wqkv.off, qkv.p, n, 3 * kPostDim, kPostDim, err)) return false;
        k_split_qkv<<<grid(n * kPostDim), 256, 0, dac_s()>>>(qkv.p, q.p, k.p, v.p, n, kPostDim);
        k_rope_abs<<<grid(n * kPostHeads * (kPostHeadDim / 2)), 256, 0, dac_s()>>>(q.p, n, kPostHeads, kPostHeadDim, kRopeBase, pos0);
        k_rope_abs<<<grid(n * kPostHeads * (kPostHeadDim / 2)), 256, 0, dac_s()>>>(k.p, n, kPostHeads, kPostHeadDim, kRopeBase, pos0);
        // Append K/V into cache (capacity window + n, then trim).
        int& cl = cache_len[li];
        const int need = cl + n;
        const int cap = window + n;
        if ((int) keys[li].n < cap * (int) row) {
            WsPool* saved = tls_pool;
            tls_pool = nullptr;   // post K/V cache must outlive the bump workspace
            DevBuf nk, nv;
            if (!nk.alloc((size_t) cap * row, err) || !nv.alloc((size_t) cap * row, err)) {
                tls_pool = saved;
                return false;
            }
            tls_pool = saved;
            if (cl > 0) {
                CK(dac_memcpy(nk.p, keys[li].p, (size_t) cl * row * sizeof(float), cudaMemcpyDeviceToDevice));
                CK(dac_memcpy(nv.p, values[li].p, (size_t) cl * row * sizeof(float), cudaMemcpyDeviceToDevice));
            }
            keys[li].free();
            values[li].free();
            keys[li].p = nk.p;
            keys[li].n = nk.n;
            keys[li].pooled = false;
            nk.p = nullptr;
            nk.pooled = false;
            values[li].p = nv.p;
            values[li].n = nv.n;
            values[li].pooled = false;
            nv.p = nullptr;
            nv.pooled = false;
        }
        CK(dac_memcpy(keys[li].p + (size_t) cl * row, k.p, (size_t) n * row * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(dac_memcpy(values[li].p + (size_t) cl * row, v.p, (size_t) n * row * sizeof(float), cudaMemcpyDeviceToDevice));
        cl += n;
        dim3 grd(kPostHeads, n);
        size_t smem = (size_t) window * sizeof(float);
        k_window_attn_stream<<<grd, 64, smem, dac_s()>>>(q.p, keys[li].p, values[li].p, attn_out.p, n, cl, kPostHeads,
                                                kPostHeadDim, window, scale, pos0, cache_start);
        CK(cudaGetLastError());
        if (!gemm_f32(blas, attn_out.p, d_w + L.wo.off, scratch.p, n, kPostDim, kPostDim, err)) return false;
        k_axpy_scale<<<grid(n * kPostDim), 256, 0, dac_s()>>>(x.p, scratch.p, d_w + L.attn_scale.off, n, kPostDim);
        k_rms_norm<<<n, 256, 0, dac_s()>>>(x.p, d_w + L.ffn_norm.off, scratch.p, n, kPostDim);
        if (!gemm_f32(blas, scratch.p, d_w + L.w1.off, ff_a.p, n, kPostInter, kPostDim, err)) return false;
        if (!gemm_f32(blas, scratch.p, d_w + L.w3.off, ff_b.p, n, kPostInter, kPostDim, err)) return false;
        k_swiglu<<<grid(n * kPostInter), 256, 0, dac_s()>>>(ff_a.p, ff_b.p, n * kPostInter);
        if (!gemm_f32(blas, ff_a.p, d_w + L.w2.off, scratch.p, n, kPostDim, kPostInter, err)) return false;
        k_axpy_scale<<<grid(n * kPostDim), 256, 0, dac_s()>>>(x.p, scratch.p, d_w + L.ffn_scale.off, n, kPostDim);
    }
    // Trim caches to the last `window` absolute positions ending at pos0+n.
    const int end = pos0 + n;
    const int keep_from = std::max(0, end - window);
    if (keep_from > cache_start) {
        const int drop = keep_from - cache_start;
        for (size_t li = 0; li < layers.size(); ++li) {
            int& cl = cache_len[li];
            if (drop >= cl) {
                cl = 0;
                continue;
            }
            const int keep = cl - drop;
            CK(dac_memcpy(keys[li].p, keys[li].p + (size_t) drop * row, (size_t) keep * row * sizeof(float),
                          cudaMemcpyDeviceToDevice));
            CK(dac_memcpy(values[li].p, values[li].p + (size_t) drop * row, (size_t) keep * row * sizeof(float),
                          cudaMemcpyDeviceToDevice));
            cl = keep;
        }
        cache_start = keep_from;
    }
    k_rms_norm<<<n, 256, 0, dac_s()>>>(x.p, d_w + norm.off, scratch.p, n, kPostDim);
    CK(dac_memcpy(x.p, scratch.p, (size_t) n * kPostDim * sizeof(float), cudaMemcpyDeviceToDevice));
    return true;
}

}  // namespace dac_detail

using dac_detail::DevBuf;
using dac_detail::Hist;
using dac_detail::WsPool;
using dac_detail::dac_s;
using dac_detail::dac_memcpy;
using dac_detail::dac_memset;
using dac_detail::grid;
using dac_detail::gemm_f32;
using dac_detail::conv1d_causal_gpu;
using dac_detail::conv_transpose_gpu;
using dac_detail::conv1d_stream;
using dac_detail::conv_transpose_stream;
using dac_detail::run_post_gpu;
using dac_detail::run_post_stream;
using dac_detail::kPostDim;
using dac_detail::kPostWindow;
using dac_detail::k_snake;
using dac_detail::k_gelu;
using dac_detail::k_tanh;
using dac_detail::k_cf_to_bt;
using dac_detail::k_bt_to_cf;
using dac_detail::k_add_bias_rows;
using dac_detail::k_mul_gamma_bt;
using dac_detail::k_residual_cf_bt;
using dac_detail::k_add_codebooks_folded;
using dac_detail::k_residual_trim;
using dac_detail::k_layer_norm;

struct DacCuda::Shared {
    DacCpu cpu_;
    float* d_w_ = nullptr;
    size_t w_n_ = 0;
    float* d_cb_table_ = nullptr;   // folded quantizer tables [semantic + residual codebooks][latent_dim]
    int cb_rows_ = 0;
    ~Shared() {
        if (d_w_) cudaFree(d_w_);
        if (d_cb_table_) cudaFree(d_cb_table_);
    }
};

struct DacCuda::Stream {
    int position = 0;
    int cache_start = 0;
    std::vector<dac_detail::DevBuf> keys, values;
    std::vector<int> cache_len;
    dac_detail::Hist up_tr[2], up_dw[2];
    dac_detail::Hist dec0;
    dac_detail::Hist dec_tr[4];
    dac_detail::Hist dec_ru[4][3];
    dac_detail::Hist dec_final;
    std::vector<int32_t> cpu_codes;
    int cpu_books = 0;
    dac_detail::WsPool pool;
    int32_t* d_codes = nullptr;
    size_t codes_cap = 0;
    float* pcm_pin = nullptr;
    size_t pcm_cap = 0;
    size_t pcm_n = 0;
    cudaEvent_t done = nullptr;
    bool inflight = false;
    ~Stream() {
        if (done) cudaEventDestroy(done);
        if (d_codes) cudaFree(d_codes);
        if (pcm_pin) cudaFreeHost(pcm_pin);
        pool.release();
    }
};

DacCuda::DacCuda() = default;
DacCuda::~DacCuda() {
    st_.reset();
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    blas_ = nullptr;
    if (stream_) cudaStreamDestroy((cudaStream_t) stream_);
    stream_ = nullptr;
}

bool DacCuda::encode_wav(const float* pcm, int n_samples, std::vector<int32_t>& codes, int& T, std::string& err) const {
    if (!shared_) { err = "dac: not loaded"; return false; }
    return shared_->cpu_.encode_wav(pcm, n_samples, codes, T, err);
}
int DacCuda::sample_rate() const { return shared_ ? shared_->cpu_.sample_rate() : 44100; }
int DacCuda::frame_samples() const { return shared_ ? shared_->cpu_.frame_samples() : 2048; }
bool DacCuda::has_encoder() const { return shared_ && shared_->cpu_.has_encoder(); }

std::unique_ptr<DacCuda> DacCuda::clone() const {
    if (!shared_) return nullptr;
    auto out = std::make_unique<DacCuda>();
    out->shared_ = shared_;
    out->ready_ = ready_;
    return out;
}

bool DacCuda::ensure_blas(std::string& err) const {
    if (blas_ && stream_) return true;
    if (!stream_) {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "dac_cuda: cannot create stream";
            return false;
        }
        stream_ = s;
    }
    if (!blas_) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "dac_cuda: cannot create cublas handle";
            return false;
        }
        blas_ = h;
    }
    if (cublasSetStream((cublasHandle_t) blas_, (cudaStream_t) stream_) != CUBLAS_STATUS_SUCCESS) {
        err = "dac_cuda: cublasSetStream failed";
        return false;
    }
    return true;
}

bool DacCuda::load(const AudioPack& pack, std::string& err) {
    ready_ = false;
    st_.reset();
    shared_ = std::make_shared<Shared>();
    if (!shared_->cpu_.load(pack, err)) {
        shared_.reset();
        return false;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        // Host-only fallback still usable.
        return true;
    }
    if (!ensure_blas(err)) {
        shared_.reset();
        return false;
    }
    shared_->w_n_ = shared_->cpu_.folded_.size();
    CK(cudaMalloc(&shared_->d_w_, shared_->w_n_ * sizeof(float)));
    CK(dac_memcpy(shared_->d_w_, shared_->cpu_.folded_.data(), shared_->w_n_ * sizeof(float), cudaMemcpyHostToDevice));
    // Fold each codebook's decode + out_proj into one [vocab, latent_dim] table: the quantizer decode becomes
    // one lookup/sum kernel instead of 10 dot-product launches with atomics (vLLM-Omni does the same as an
    // embedding_bag table).
    const int sem = shared_->cpu_.semantic_size_, res = shared_->cpu_.residual_size_, nr = shared_->cpu_.n_residual_;
    const int cd = shared_->cpu_.codebook_dim_, ld = shared_->cpu_.latent_dim_;
    shared_->cb_rows_ = sem + nr * res;
    std::vector<float> table((size_t) shared_->cb_rows_ * (size_t) ld);
    const float* fold = shared_->cpu_.folded_.data();
    auto fill = [&](const DacCpu::Tensor& cb, const DacCpu::Tensor& ow, const DacCpu::Tensor& ob, int vocab, int base) {
        for (int id = 0; id < vocab; ++id) {
            const float* row = fold + cb.off + (size_t) id * (size_t) cd;
            float* out = table.data() + (size_t) (base + id) * (size_t) ld;
            for (int o = 0; o < ld; ++o) {
                double acc = (double) fold[ob.off + (size_t) o];
                const float* wr = fold + ow.off + (size_t) o * (size_t) cd;
                for (int d = 0; d < cd; ++d) acc += (double) wr[d] * (double) row[d];
                out[o] = (float) acc;
            }
        }
    };
    fill(shared_->cpu_.sem_codebook_, shared_->cpu_.sem_out_w_, shared_->cpu_.sem_out_b_, sem, 0);
    for (int i = 0; i < nr; ++i)
        fill(shared_->cpu_.res_codebook_[(size_t) i], shared_->cpu_.res_out_w_[(size_t) i], shared_->cpu_.res_out_b_[(size_t) i], res, sem + i * res);
    CK(cudaMalloc(&shared_->d_cb_table_, table.size() * sizeof(float)));
    CK(dac_memcpy(shared_->d_cb_table_, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice));
    ready_ = true;
    return true;
}

bool DacCuda::from_indices(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav,
                           std::string& err) const {
    if (ready_) return from_indices_gpu(codes, num_codebooks, T, wav, err);
    return shared_->cpu_.from_indices(codes, num_codebooks, T, wav, err);
}

bool DacCuda::decode_prefix(const int32_t* codes, int num_codebooks, int T, int t0, std::vector<float>& wav_tail,
                            std::string& err) const {
    std::vector<float> wav;
    if (!from_indices(codes, num_codebooks, T, wav, err)) return false;
    const int fs = frame_samples();
    const size_t skip = (size_t) std::max(0, t0) * (size_t) fs;
    if (skip >= wav.size()) {
        wav_tail.clear();
        return true;
    }
    wav_tail.assign(wav.begin() + (std::ptrdiff_t) skip, wav.end());
    return true;
}

bool DacCuda::from_indices_gpu(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav,
                               std::string& err) const {
    if (num_codebooks != 1 + shared_->cpu_.n_residual_ || T < 1) {
        err = "dac: codes shape";
        return false;
    }
    if (!ensure_blas(err)) return false;
    struct TlsGuard {
        ~TlsGuard() { dac_detail::tls_dac_stream = nullptr; }
    } tls_guard;
    dac_detail::tls_dac_stream = (cudaStream_t) stream_;
    auto blas = (cublasHandle_t) blas_;
    const float* dw = shared_->d_w_;
    const DacCpu& c = shared_->cpu_;

    int32_t* d_codes = nullptr;
    CK(cudaMalloc(&d_codes, (size_t) num_codebooks * T * sizeof(int32_t)));
    CK(dac_memcpy(d_codes, codes, (size_t) num_codebooks * T * sizeof(int32_t), cudaMemcpyHostToDevice));

    DevBuf z;
    if (!z.alloc((size_t) c.latent_dim_ * T, err)) {
        cudaFree(d_codes);
        return false;
    }
    basalt::core::progress_at("speak dac", T);
    basalt::core::progress_beat();

    dim3 cb_grd(c.latent_dim_, grid(T, 256));
    k_add_codebooks_folded<<<cb_grd, 256, 0, dac_s()>>>(shared_->d_cb_table_, d_codes, z.p, T, c.latent_dim_, c.semantic_size_,
                                             c.residual_size_, c.n_residual_, c.semantic_size_);
    CK(cudaGetLastError());
    cudaFree(d_codes);

    DevBuf x;
    if (!x.alloc((size_t) T * kPostDim, err)) return false;
    k_cf_to_bt<<<grid(c.latent_dim_ * T), 256, 0, dac_s()>>>(z.p, x.p, c.latent_dim_, T);
    if (!run_post_gpu(blas, dw, c.post_, c.post_norm_, x, T, kPostWindow, err)) return false;
    if (!z.alloc((size_t) c.latent_dim_ * T, err)) return false;
    k_bt_to_cf<<<grid(c.latent_dim_ * T), 256, 0, dac_s()>>>(x.p, z.p, c.latent_dim_, T);

    int cur_T = T;
    DevBuf cur;
    cur.p = z.p;
    cur.n = z.n;
    z.p = nullptr;
    z.n = 0;

    for (int s = 0; s < 2; ++s) {
        const auto& U = c.up_[(size_t) s];
        DevBuf up;
        if (!conv_transpose_gpu(dw + U.t_w.off, dw + U.t_b.off, cur.p, kPostDim, kPostDim, cur_T, 2, 2, up, err))
            return false;
        cur_T = (int) (up.n / (size_t) kPostDim);
        DevBuf dwc;
        if (!conv1d_causal_gpu(blas, dw + U.dw_w.off, dw + U.dw_b.off, up.p, kPostDim, kPostDim, cur_T, 7, 1, 1, kPostDim,
                               dwc, err))
            return false;
        const int Tw = (int) (dwc.n / (size_t) kPostDim);
        DevBuf seq, normed, h;
        if (!seq.alloc((size_t) Tw * kPostDim, err)) return false;
        k_cf_to_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(dwc.p, seq.p, kPostDim, Tw);
        if (!normed.alloc((size_t) Tw * kPostDim, err)) return false;
        k_layer_norm<<<Tw, 256, 0, dac_s()>>>(seq.p, dw + U.norm_w.off, dw + U.norm_b.off, normed.p, Tw, kPostDim);
        if (!h.alloc((size_t) Tw * (kPostDim * 4), err)) return false;
        if (!gemm_f32(blas, normed.p, dw + U.pw1_w.off, h.p, Tw, kPostDim * 4, kPostDim, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim * 4), 256, 0, dac_s()>>>(h.p, dw + U.pw1_b.off, Tw, kPostDim * 4);
        k_gelu<<<grid((int) h.n), 256, 0, dac_s()>>>(h.p, (int) h.n);
        if (!gemm_f32(blas, h.p, dw + U.pw2_w.off, normed.p, Tw, kPostDim, kPostDim * 4, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.pw2_b.off, Tw, kPostDim);
        k_mul_gamma_bt<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.gamma.off, Tw, kPostDim);
        if (!cur.alloc((size_t) kPostDim * Tw, err)) return false;
        k_residual_cf_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(up.p, normed.p, cur.p, kPostDim, Tw);
        cur_T = Tw;
    }

    // decoder
    DevBuf d;
    {
        const auto& C0 = c.dec0_;
        int K = (int) C0.w.n2;
        if (!conv1d_causal_gpu(blas, dw + C0.w.off, dw + C0.b.off, cur.p, 1024, 1536, cur_T, K, 1, 1, 1, d, err))
            return false;
        cur_T = (int) (d.n / 1536u);
        cur.free();
        cur.p = d.p;
        cur.n = d.n;
        d.p = nullptr;
        d.n = 0;
    }

    int chin = 1536;
    const int rates[4] = {8, 8, 4, 2};
    for (int bi = 0; bi < 4; ++bi) {
        basalt::core::progress_at("speak dac", 100 + bi);
        basalt::core::progress_beat();
        const auto& B = c.dec_blocks_[bi];
        const int chout = chin / 2;
        DevBuf sn;
        if (!sn.alloc((size_t) chin * cur_T, err)) return false;
        k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + B.snake_alpha.off, sn.p, chin, cur_T);
        DevBuf up;
        if (!conv_transpose_gpu(dw + B.up.w.off, dw + B.up.b.off, sn.p, chin, chout, cur_T, 2 * rates[bi], rates[bi], up,
                                err))
            return false;
        cur_T = (int) (up.n / (size_t) chout);
        cur.free();
        cur.p = up.p;
        cur.n = up.n;
        up.p = nullptr;

        for (int r = 0; r < 3; ++r) {
            const auto& U = B.ru[r];
            DevBuf y;
            if (!y.alloc(cur.n, err)) return false;
            CK(dac_memcpy(y.p, cur.p, cur.n * sizeof(float), cudaMemcpyDeviceToDevice));
            if (!sn.alloc((size_t) chout * cur_T, err)) return false;
            k_snake<<<grid(chout * cur_T), 256, 0, dac_s()>>>(cur.p, dw + U.alpha0.off, sn.p, chout, cur_T);
            DevBuf c7;
            if (!conv1d_causal_gpu(blas, dw + U.conv7.w.off, dw + U.conv7.b.off, sn.p, chout, chout, cur_T, 7, 1,
                                   U.conv7.dilation, 1, c7, err))
                return false;
            const int T7 = (int) (c7.n / (size_t) chout);
            if (!sn.alloc((size_t) chout * T7, err)) return false;
            k_snake<<<grid(chout * T7), 256, 0, dac_s()>>>(c7.p, dw + U.alpha1.off, sn.p, chout, T7);
            DevBuf c1;
            if (!conv1d_causal_gpu(blas, dw + U.conv1.w.off, dw + U.conv1.b.off, sn.p, chout, chout, T7, 1, 1, 1, 1, c1,
                                   err))
                return false;
            const int T1 = (int) (c1.n / (size_t) chout);
            const int Tin = (int) (y.n / (size_t) chout);
            if (!cur.alloc((size_t) chout * T1, err)) return false;
            k_residual_trim<<<grid(chout * T1), 256, 0, dac_s()>>>(y.p, c1.p, cur.p, chout, Tin, T1);
            cur_T = T1;
        }
        chin = chout;
    }

    DevBuf snf, out1;
    if (!snf.alloc((size_t) chin * cur_T, err)) return false;
    k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + c.dec_final_alpha_.off, snf.p, chin, cur_T);
    if (!conv1d_causal_gpu(blas, dw + c.dec_final_.w.off, dw + c.dec_final_.b.off, snf.p, chin, 1, cur_T, 7, 1, 1, 1,
                           out1, err))
        return false;
    wav.resize(out1.n);
    DevBuf tanh_out;
    if (!tanh_out.alloc(out1.n, err)) return false;
    k_tanh<<<grid((int) out1.n), 256, 0, dac_s()>>>(out1.p, tanh_out.p, (int) out1.n);
    CK(dac_memcpy(wav.data(), tanh_out.p, out1.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize((cudaStream_t) stream_));
    return true;
}

int DacCuda::stream_position() const { return st_ ? st_->position : 0; }

bool DacCuda::begin_stream(std::string& err) {
    st_ = std::make_unique<Stream>();
    if (!ready_) return true;
    if (!ensure_blas(err)) return false;
    const size_t n_layers = shared_->cpu_.post_.size();
    st_->keys.resize(n_layers);
    st_->values.resize(n_layers);
    st_->cache_len.assign(n_layers, 0);
    st_->cache_start = 0;
    st_->position = 0;
    // First slab covers one 8-frame SPEAK push; a larger push grows overflow slabs.
    constexpr size_t kWs = 116566208;
    if (!st_->pool.ensure(kWs, err)) return false;
    if (cudaEventCreateWithFlags(&st_->done, cudaEventDisableTiming) != cudaSuccess) {
        err = "dac_cuda: cannot create event";
        return false;
    }
    return true;
}

bool DacCuda::poll_pcm(std::vector<float>& pcm, bool wait, std::string& err) {
    pcm.clear();
    if (!st_ || !st_->inflight) return true;
    if (!ready_ || !st_->done) return true;
    const cudaError_t q = wait ? cudaEventSynchronize(st_->done) : cudaEventQuery(st_->done);
    if (q == cudaErrorNotReady) return true;
    if (q != cudaSuccess) {
        err = std::string("dac poll: ") + cudaGetErrorString(q);
        return false;
    }
    pcm.assign(st_->pcm_pin, st_->pcm_pin + st_->pcm_n);
    st_->inflight = false;
    st_->pcm_n = 0;
    return true;
}

bool DacCuda::push_frames_async(const int32_t* codes, int num_codebooks, int n, std::string& err) {
    if (n < 1) return true;
    if (!st_) {
        err = "dac: begin_stream first";
        return false;
    }
    if (!ready_) {
        err = "dac: push_frames_async needs GPU path";
        return false;
    }
    std::vector<float> drain;
    if (st_->inflight && !poll_pcm(drain, true, err)) return false;
    std::vector<float> ignored;
    return push_frames_gpu(codes, num_codebooks, n, ignored, err);
}

bool DacCuda::push_frames(const int32_t* codes, int num_codebooks, int n, std::vector<float>& pcm, std::string& err) {
    pcm.clear();
    if (n < 1) return true;
    if (!st_) {
        err = "dac: begin_stream first";
        return false;
    }
    if (ready_) {
        if (!push_frames_async(codes, num_codebooks, n, err)) return false;
        return poll_pcm(pcm, true, err);
    }
    // Host fallback: accumulate codes and re-decode the full prefix, return only the new tail.
    if (num_codebooks != 1 + shared_->cpu_.n_residual_) {
        err = "dac: codes shape";
        return false;
    }
    st_->cpu_books = num_codebooks;
    const size_t old_T = (size_t) st_->position;
    std::vector<int32_t> next((size_t) num_codebooks * (old_T + (size_t) n));
    for (int c = 0; c < num_codebooks; ++c) {
        if (old_T > 0)
            std::memcpy(next.data() + (size_t) c * (old_T + (size_t) n),
                        st_->cpu_codes.data() + (size_t) c * old_T, old_T * sizeof(int32_t));
        std::memcpy(next.data() + (size_t) c * (old_T + (size_t) n) + old_T, codes + (size_t) c * n,
                    (size_t) n * sizeof(int32_t));
    }
    st_->cpu_codes.swap(next);
    std::vector<float> wav;
    if (!shared_->cpu_.from_indices(st_->cpu_codes.data(), num_codebooks, (int) old_T + n, wav, err)) return false;
    const size_t fs = (size_t) frame_samples();
    const size_t skip = old_T * fs;
    if (skip > wav.size()) {
        err = "dac: host stream length";
        return false;
    }
    pcm.assign(wav.begin() + (std::ptrdiff_t) skip, wav.end());
    st_->position += n;
    return true;
}

bool DacCuda::push_frames_gpu(const int32_t* codes, int num_codebooks, int n, std::vector<float>& pcm, std::string& err) {
    pcm.clear();
    if (num_codebooks != 1 + shared_->cpu_.n_residual_ || n < 1) {
        err = "dac: codes shape";
        return false;
    }
    if (!ensure_blas(err)) return false;
    Stream& S = *st_;
    S.pool.reset();
    struct TlsGuard {
        ~TlsGuard() {
            dac_detail::tls_pool = nullptr;
            dac_detail::tls_dac_stream = nullptr;
        }
    } tls_guard;
    dac_detail::tls_pool = &S.pool;
    dac_detail::tls_dac_stream = (cudaStream_t) stream_;
    auto blas = (cublasHandle_t) blas_;
    const float* dw = shared_->d_w_;
    const DacCpu& c = shared_->cpu_;
    const int pos0 = S.position;

    const size_t need_codes = (size_t) num_codebooks * (size_t) n;
    if (need_codes > S.codes_cap) {
        if (S.d_codes) cudaFree(S.d_codes);
        S.d_codes = nullptr;
        S.codes_cap = 0;
        CK(cudaMalloc(&S.d_codes, need_codes * sizeof(int32_t)));
        S.codes_cap = need_codes;
    }
    CK(dac_memcpy(S.d_codes, codes, need_codes * sizeof(int32_t), cudaMemcpyHostToDevice));

    DevBuf z;
    if (!z.alloc((size_t) c.latent_dim_ * n, err)) return false;
    dim3 cb_grd(c.latent_dim_, grid(n, 256));
    k_add_codebooks_folded<<<cb_grd, 256, 0, dac_s()>>>(shared_->d_cb_table_, S.d_codes, z.p, n, c.latent_dim_, c.semantic_size_,
                                             c.residual_size_, c.n_residual_, c.semantic_size_);
    CK(cudaGetLastError());

    DevBuf x;
    if (!x.alloc((size_t) n * kPostDim, err)) return false;
    k_cf_to_bt<<<grid(c.latent_dim_ * n), 256, 0, dac_s()>>>(z.p, x.p, c.latent_dim_, n);
    if (!run_post_stream(blas, dw, c.post_, c.post_norm_, x, n, pos0, kPostWindow, S.keys, S.values, S.cache_len,
                         S.cache_start, err))
        return false;
    if (!z.alloc((size_t) c.latent_dim_ * n, err)) return false;
    k_bt_to_cf<<<grid(c.latent_dim_ * n), 256, 0, dac_s()>>>(x.p, z.p, c.latent_dim_, n);

    int cur_T = n;
    DevBuf cur;
    cur.p = z.p;
    cur.n = z.n;
    cur.pooled = z.pooled;
    z.p = nullptr;
    z.n = 0;
    z.pooled = false;

    for (int s = 0; s < 2; ++s) {
        const auto& U = c.up_[(size_t) s];
        DevBuf up;
        if (!conv_transpose_stream(dw + U.t_w.off, dw + U.t_b.off, cur.p, kPostDim, kPostDim, cur_T, 2, 2, S.up_tr[s],
                                   up, err))
            return false;
        cur_T = (int) (up.n / (size_t) kPostDim);
        DevBuf dwc;
        if (!conv1d_stream(dw + U.dw_w.off, dw + U.dw_b.off, up.p, kPostDim, kPostDim, cur_T, 7, 1, kPostDim,
                           S.up_dw[s], dwc, err))
            return false;
        const int Tw = (int) (dwc.n / (size_t) kPostDim);
        DevBuf seq, normed, h;
        if (!seq.alloc((size_t) Tw * kPostDim, err)) return false;
        k_cf_to_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(dwc.p, seq.p, kPostDim, Tw);
        if (!normed.alloc((size_t) Tw * kPostDim, err)) return false;
        k_layer_norm<<<Tw, 256, 0, dac_s()>>>(seq.p, dw + U.norm_w.off, dw + U.norm_b.off, normed.p, Tw, kPostDim);
        if (!h.alloc((size_t) Tw * (kPostDim * 4), err)) return false;
        if (!gemm_f32(blas, normed.p, dw + U.pw1_w.off, h.p, Tw, kPostDim * 4, kPostDim, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim * 4), 256, 0, dac_s()>>>(h.p, dw + U.pw1_b.off, Tw, kPostDim * 4);
        k_gelu<<<grid((int) h.n), 256, 0, dac_s()>>>(h.p, (int) h.n);
        if (!gemm_f32(blas, h.p, dw + U.pw2_w.off, normed.p, Tw, kPostDim, kPostDim * 4, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.pw2_b.off, Tw, kPostDim);
        k_mul_gamma_bt<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.gamma.off, Tw, kPostDim);
        if (!cur.alloc((size_t) kPostDim * Tw, err)) return false;
        k_residual_cf_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(up.p, normed.p, cur.p, kPostDim, Tw);
        cur_T = Tw;
    }

    DevBuf d;
    {
        const auto& C0 = c.dec0_;
        int K = (int) C0.w.n2;
        if (!conv1d_stream(dw + C0.w.off, dw + C0.b.off, cur.p, 1024, 1536, cur_T, K, 1, 1, S.dec0, d, err))
            return false;
        cur_T = (int) (d.n / 1536u);
        cur.free();
        cur.p = d.p;
        cur.n = d.n;
        cur.pooled = d.pooled;
        d.p = nullptr;
        d.n = 0;
        d.pooled = false;
    }

    int chin = 1536;
    const int rates[4] = {8, 8, 4, 2};
    for (int bi = 0; bi < 4; ++bi) {
        basalt::core::progress_at("speak dac", 100 + bi);
        basalt::core::progress_beat();
        const auto& B = c.dec_blocks_[bi];
        const int chout = chin / 2;
        DevBuf sn;
        if (!sn.alloc((size_t) chin * cur_T, err)) return false;
        k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + B.snake_alpha.off, sn.p, chin, cur_T);
        DevBuf up;
        if (!conv_transpose_stream(dw + B.up.w.off, dw + B.up.b.off, sn.p, chin, chout, cur_T, 2 * rates[bi], rates[bi],
                                   S.dec_tr[bi], up, err))
            return false;
        cur_T = (int) (up.n / (size_t) chout);
        cur.free();
        cur.p = up.p;
        cur.n = up.n;
        cur.pooled = up.pooled;
        up.p = nullptr;
        up.pooled = false;

        for (int r = 0; r < 3; ++r) {
            const auto& U = B.ru[r];
            DevBuf y;
            if (!y.alloc(cur.n, err)) return false;
            CK(dac_memcpy(y.p, cur.p, cur.n * sizeof(float), cudaMemcpyDeviceToDevice));
            if (!sn.alloc((size_t) chout * cur_T, err)) return false;
            k_snake<<<grid(chout * cur_T), 256, 0, dac_s()>>>(cur.p, dw + U.alpha0.off, sn.p, chout, cur_T);
            DevBuf c7;
            if (!conv1d_stream(dw + U.conv7.w.off, dw + U.conv7.b.off, sn.p, chout, chout, cur_T, 7, U.conv7.dilation, 1,
                               S.dec_ru[bi][r], c7, err))
                return false;
            const int T7 = (int) (c7.n / (size_t) chout);
            if (!sn.alloc((size_t) chout * T7, err)) return false;
            k_snake<<<grid(chout * T7), 256, 0, dac_s()>>>(c7.p, dw + U.alpha1.off, sn.p, chout, T7);
            DevBuf c1;
            // 1x1: no history
            Hist dummy;
            if (!conv1d_stream(dw + U.conv1.w.off, dw + U.conv1.b.off, sn.p, chout, chout, T7, 1, 1, 1, dummy, c1, err))
                return false;
            const int T1 = (int) (c1.n / (size_t) chout);
            const int Tin = (int) (y.n / (size_t) chout);
            if (!cur.alloc((size_t) chout * T1, err)) return false;
            k_residual_trim<<<grid(chout * T1), 256, 0, dac_s()>>>(y.p, c1.p, cur.p, chout, Tin, T1);
            cur_T = T1;
        }
        chin = chout;
    }

    DevBuf snf, out1;
    if (!snf.alloc((size_t) chin * cur_T, err)) return false;
    k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + c.dec_final_alpha_.off, snf.p, chin, cur_T);
    if (!conv1d_stream(dw + c.dec_final_.w.off, dw + c.dec_final_.b.off, snf.p, chin, 1, cur_T, 7, 1, 1, S.dec_final,
                       out1, err))
        return false;
    DevBuf tanh_out;
    if (!tanh_out.alloc(out1.n, err)) return false;
    k_tanh<<<grid((int) out1.n), 256, 0, dac_s()>>>(out1.p, tanh_out.p, (int) out1.n);
    if ((int) out1.n != n * frame_samples()) {
        err = "dac stream: expected " + std::to_string(n * frame_samples()) + " samples, got " +
              std::to_string(out1.n);
        return false;
    }
    if (out1.n > S.pcm_cap) {
        if (S.pcm_pin) cudaFreeHost(S.pcm_pin);
        S.pcm_pin = nullptr;
        S.pcm_cap = 0;
        CK(cudaHostAlloc(&S.pcm_pin, out1.n * sizeof(float), cudaHostAllocDefault));
        S.pcm_cap = out1.n;
    }
    CK(dac_memcpy(S.pcm_pin, tanh_out.p, out1.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(S.done, (cudaStream_t) stream_));
    S.pcm_n = out1.n;
    S.inflight = true;
    S.position += n;
    return true;
}

}  // namespace basalt::models::fishdrama3
