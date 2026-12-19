// src/models/fishdrama3/tower_cuda.cu - Fish Drama 3 audio-codebook tower on CUDA.
#include "basalt/models/fishdrama3/tower_cuda.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace basalt::models::fishdrama3 {
namespace {

using kernels::f32_from_bf16;

struct RowList {
    int n = 0;
    int32_t row[32];
};

// Per-frame dynamic inputs for one token/slot, resident in device memory before a captured graph runs.
// Kernels read it as an array indexed by the token (blockIdx.x or blockIdx.y); single-token calls use index 0.
struct StepDyn {
    const float* hidden_src;   // backbone hidden row for this step
    int position;              // 0-based tower position of this row
    int code[16];              // per tower layer (shared + residual): embed codebook code when no d_code pointer
    int semantic;              // 1: use the codebook embed tables
    int rows_n;                // unseen codebook rows from the previous frame
    int row_idx[32];
    float temperature;
    int top_k;
    float top_p;
    int pad;
    float* cache_base;         // this slot's K/V cache: [layers][2][cap][kv_w]
    int cap;                   // positions per layer in that cache
};

#define TCK(x)                                                                                     \
    do {                                                                                           \
        const cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                                   \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

bool is_device_ptr(const void* p) {
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, p);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice;
}

__device__ __forceinline__ float bf_to_f32(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// h = one row's hidden vector; e = (embed table row `code` / `*d_code`) + (unseen ? unseen : 0);
// out = [zero_centered_rms(e, enorm) | zero_centered_rms(h, hnorm)].
__global__ void k_mix_norm(const float* hidden, const uint16_t* embed_table, const int* d_code, int code_stride,
                           int code_off, int allow_unseen, int V, const float* unseen, const StepDyn* dyns, int li,
                           const uint16_t* enorm, const uint16_t* hnorm, float* out, int D, float eps) {
    __shared__ double se[256], sh[256];
    const int b = blockIdx.x;
    const StepDyn& dyn = dyns[b];
    const int tid = threadIdx.x;
    const uint16_t* embed = nullptr;
    if (embed_table && dyn.semantic) {
        int c = d_code ? d_code[(size_t) b * code_stride + code_off] : dyn.code[li];
        if (c < 0) c = 0;
        if (c >= V) c = V - 1;
        embed = embed_table + (size_t) c * D;
    }
    const float* hrow = hidden + (size_t) b * D;
    const float* uns = (allow_unseen && dyn.rows_n > 0) ? unseen + (size_t) b * D : nullptr;
    float* orow = out + (size_t) b * 2 * (size_t) D;
    double ae = 0, ah = 0;
    for (int i = tid; i < D; i += blockDim.x) {
        float e = embed ? bf_to_f32(embed[i]) : 0.f;
        if (uns) e += uns[i];
        const float h = hrow[i];
        ae += (double) e * (double) e;
        ah += (double) h * (double) h;
    }
    se[tid] = ae;
    sh[tid] = ah;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            se[tid] += se[tid + s];
            sh[tid] += sh[tid + s];
        }
        __syncthreads();
    }
    const float scale_e = (float) (1.0 / sqrt(se[0] / (double) D + (double) eps));
    const float scale_h = (float) (1.0 / sqrt(sh[0] / (double) D + (double) eps));
    for (int i = tid; i < D; i += blockDim.x) {
        float e = embed ? bf_to_f32(embed[i]) : 0.f;
        if (uns) e += uns[i];
        const float h = hrow[i];
        orow[i] = e * scale_e * (1.0f + bf_to_f32(enorm[i]));
        orow[D + i] = h * scale_h * (1.0f + bf_to_f32(hnorm[i]));
    }
}

// One residual codebook: same top-k/top-p chain as host `sample_logits`, with the host's next uniform.
__device__ bool sample_before(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}

__global__ void k_sample_residual(const float* logits, int ldy, int n, const StepDyn* dyns, const double* uni,
                                  int uni_stride, int uni_off, int* code, int code_stride, int code_off) {
    __shared__ float score[1024];
    __shared__ int idx[1024];
    __shared__ double p[1024];
    __shared__ float red_s[1024];
    __shared__ int red_i[1024];
    __shared__ double z_sum;
    __shared__ int bad;
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    int* out_code = code + (size_t) b * code_stride + code_off;
    if (tid == 0) bad = (n < 1 || n > 1024) ? 1 : 0;
    __syncthreads();
    if (bad) {
        if (tid == 0) *out_code = -1;
        return;
    }
    const StepDyn& dyn = dyns[b];
    float temperature = dyn.temperature;
    int top_k = dyn.top_k;
    float top_p = dyn.top_p;
    temperature = fmaxf(temperature, 1e-5f);
    top_k = top_k < 1 ? 1 : top_k;
    if (top_p < 1e-6f) top_p = 1e-6f;
    if (top_p > 1.0f) top_p = 1.0f;
    const float v = tid < n ? logits[(size_t) b * ldy + tid] : 0.f;
    if (tid < n && !isfinite(v)) atomicExch(&bad, 1);
    score[tid] = tid < n ? v / temperature : -3.402823e38f;
    idx[tid] = tid;
    __syncthreads();
    if (bad) {
        if (tid == 0) *out_code = -1;
        return;
    }
    // top_k == 1 always keeps the stable-sorted rank 0, which is the lowest-index argmax.
    if (top_k == 1) {
        red_s[tid] = tid < n ? score[tid] : -3.402823e38f;
        red_i[tid] = tid;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) {
                if (sample_before(red_s[tid + s], red_i[tid + s], red_s[tid], red_i[tid])) {
                    red_s[tid] = red_s[tid + s];
                    red_i[tid] = red_i[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) *out_code = red_i[0];
        return;
    }
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int other = tid ^ j;
            const int lo = tid < other ? tid : other;
            const float slo = score[lo], shi = score[lo ^ j];
            const int ilo = idx[lo], ihi = idx[lo ^ j];
            const bool up = (lo & k) == 0;
            const bool sw = up ? sample_before(shi, ihi, slo, ilo) : sample_before(slo, ilo, shi, ihi);
            __syncthreads();
            if (sw) {
                score[tid] = tid == lo ? shi : slo;
                idx[tid] = tid == lo ? ihi : ilo;
            }
            __syncthreads();
        }
    }
    if (tid < n) p[tid] = exp((double) score[tid] - (double) score[0]);
    __syncthreads();
    if (tid == 0) {
        double z = 0;
        for (int i = 0; i < n; ++i) z += p[i];
        z_sum = z;
    }
    __syncthreads();
    if (tid < n) p[tid] /= z_sum;
    __syncthreads();
    if (tid != 0) return;
    int nk = 0;
    double cum = 0, kept_sum = 0;
    int kept_last = 0;
    for (int r = 0; r < n; ++r) {
        cum += p[r];
        if (r > 0 && (r >= top_k || cum > (double) top_p)) continue;
        kept_last = r;
        ++nk;
        kept_sum += p[r];
    }
    if (nk == 0) {
        kept_last = 0;
        nk = 1;
        kept_sum = p[0];
    }
    if (kept_sum <= 0) kept_sum = p[0];
    const double u = uni[(size_t) b * uni_stride + uni_off];
    const double target = u * kept_sum;
    double acc = 0;
    int chosen = kept_last;
    cum = 0;
    for (int r = 0; r < n; ++r) {
        cum += p[r];
        if (r > 0 && (r >= top_k || cum > (double) top_p)) continue;
        acc += p[r];
        if (target < acc) {
            chosen = r;
            break;
        }
    }
    *out_code = idx[chosen];
}

// Same mix as the host SPEAK path: text embedding, plus backbone codebook rows for a semantic frame, scaled.
__global__ void k_mix_backbone(const float* text, const uint16_t* table, RowList rows, int D, float scale, float* out) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float extra = 0.f;
        for (int j = 0; j < rows.n; ++j) extra += bf_to_f32(table[(size_t) rows.row[j] * D + i]);
        out[i] = (text[i] + extra) * scale;
    }
}

__global__ void k_zero_centered_rms(const float* x, const uint16_t* w, float* y, int D, float eps) {
    __shared__ double ss[256];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) b * D;
    float* yr = y + (size_t) b * D;
    double a = 0;
    for (int i = tid; i < D; i += blockDim.x) a += (double) xr[i] * (double) xr[i];
    ss[tid] = a;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) ss[tid] += ss[tid + s];
        __syncthreads();
    }
    const float scale = (float) (1.0 / sqrt(ss[0] / (double) D + (double) eps));
    for (int i = tid; i < D; i += blockDim.x) yr[i] = xr[i] * scale * (1.0f + bf_to_f32(w[i]));
}

// out = zero_centered_rms(x + delta, w); residual_out (optional) = x + delta.
__global__ void k_residual_rms(const float* x, const float* delta, const uint16_t* w, float* residual_out, float* out,
                               int D, float eps) {
    __shared__ double ss[256];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) b * D;
    const float* dr = delta + (size_t) b * D;
    float* rr = residual_out ? residual_out + (size_t) b * D : nullptr;
    float* orow = out + (size_t) b * D;
    double a = 0;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = xr[i] + dr[i];
        if (rr) rr[i] = v;
        a += (double) v * (double) v;
    }
    ss[tid] = a;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) ss[tid] += ss[tid + s];
        __syncthreads();
    }
    const float scale = (float) (1.0 / sqrt(ss[0] / (double) D + (double) eps));
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = xr[i] + dr[i];
        orow[i] = v * scale * (1.0f + bf_to_f32(w[i]));
    }
}

__global__ void k_unseen_rows(const uint16_t* table, const StepDyn* dyns, int D, float* out) {
    const int b = blockIdx.x;
    const StepDyn& dyn = dyns[b];
    const int n = dyn.rows_n;
    float* orow = out + (size_t) b * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < n; ++j) s += bf_to_f32(table[(size_t) dyn.row_idx[j] * D + i]);
        orow[i] = s;
    }
}

// dyns[b].hidden_src -> dst row b
__global__ void k_copy_in(const StepDyn* dyns, float* dst, int n) {
    const int b = blockIdx.x;
    const float* src = dyns[b].hidden_src;
    float* drow = dst + (size_t) b * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) drow[i] = src[i];
}

__global__ void k_silu_mul(const float* g, const float* u, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t off = (size_t) blockIdx.y * n + i;
    const float a = g[off];
    y[off] = (a / (1.0f + expf(-a))) * u[off];
}

// Per-head zero-centered RMSNorm + interleaved partial RoPE for Q and K; K heads also write the cache row.
__global__ void k_qk_norm_rope(float* qkv, const uint16_t* q_norm, const uint16_t* k_norm, int n_head, int n_kv,
                               int H, int rotary_dim, int q_w, int kv_w, int qkv_w, const StepDyn* dyns, int li,
                               float rope_base, float eps) {
    const int b = blockIdx.y;
    const StepDyn& dyn = dyns[b];
    const int position = dyn.position;
    float* cache_k = dyn.cache_base + (size_t) (li * 2) * (size_t) dyn.cap * (size_t) kv_w;
    float* cache_k_row = cache_k + (size_t) position * kv_w;
    __shared__ double ss[256];
    const int hi = blockIdx.x;
    const bool is_k = hi >= n_head;
    const int h = is_k ? hi - n_head : hi;
    if (h >= (is_k ? n_kv : n_head)) return;
    float* qkv_b = qkv + (size_t) b * qkv_w;
    float* vec = is_k ? qkv_b + 2 * q_w + h * H : qkv_b + h * H;
    const uint16_t* nw = is_k ? k_norm : q_norm;
    const int tid = threadIdx.x;
    double a = 0;
    for (int d = tid; d < H; d += blockDim.x) a += (double) vec[d] * (double) vec[d];
    ss[tid] = a;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) ss[tid] += ss[tid + s];
        __syncthreads();
    }
    const float scale = (float) (1.0 / sqrt(ss[0] / (double) H + (double) eps));
    for (int d = tid; d < H; d += blockDim.x) vec[d] = vec[d] * scale * (1.0f + bf_to_f32(nw[d]));
    __syncthreads();
    for (int p = tid; p < rotary_dim / 2; p += blockDim.x) {
        const int i = 2 * p;
        const float angle = (float) position * powf(rope_base, -(float) i / (float) rotary_dim);
        const float c = cosf(angle), s = sinf(angle);
        const float even = vec[i], odd = vec[i + 1];
        vec[i] = even * c - odd * s;
        vec[i + 1] = odd * c + even * s;
    }
    __syncthreads();
    if (is_k) {
        for (int d = tid; d < H; d += blockDim.x) cache_k_row[h * H + d] = vec[d];
    }
}

__global__ void k_copy_v(const float* src, const StepDyn* dyns, int kv_w, int qkv_w, int q_w, int li) {
    const int b = blockIdx.x;
    const StepDyn& dyn = dyns[b];
    float* cache_v = dyn.cache_base + (size_t) (li * 2 + 1) * (size_t) dyn.cap * (size_t) kv_w;
    float* dst = cache_v + (size_t) dyn.position * kv_w;
    const float* s = src + (size_t) b * qkv_w + 2 * q_w + kv_w;
    for (int i = threadIdx.x; i < kv_w; i += blockDim.x) dst[i] = s[i];
}

// Gated GQA attention for one query position. One block per (head, token); warps split the context
// positions, scores live in dynamic shared memory (end floats).
__global__ void k_attn_gated(const float* qkv, const StepDyn* dyns, int li, int n_head, int n_kv, int H, int kv_w,
                             int q_w, int qkv_w, float scale, float* out) {
    extern __shared__ float scores[];
    const int b = blockIdx.y;
    const StepDyn& dyn = dyns[b];
    const int position = dyn.position;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nthreads >> 5;
    const int groups = n_head / n_kv;
    const int kv_h = h / groups;
    const int steps = (H + 31) / 32;
    const int end = position + 1;
    const float* qkv_b = qkv + (size_t) b * qkv_w;
    const float* q = qkv_b + h * H;
    const float* gate = qkv_b + q_w + h * H;
    const float* cache_k = dyn.cache_base + (size_t) (li * 2) * (size_t) dyn.cap * (size_t) kv_w;
    const float* cache_v = cache_k + (size_t) dyn.cap * (size_t) kv_w;
    __shared__ float red[32];
    float qreg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        if (j < steps) qreg[j] = q[lane + 32 * j];

    // scores: warps stride over the context positions, two positions in flight per iteration
    const float* kbase = cache_k + (size_t) kv_h * H;
    int t = warp;
    for (; t + nwarps < end; t += 2 * nwarps) {
        const float* k0 = kbase + (size_t) t * kv_w;
        const float* k1 = kbase + (size_t) (t + nwarps) * kv_w;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < steps) {
                const int d = lane + 32 * j;
                s0 += qreg[j] * k0[d];
                s1 += qreg[j] * k1[d];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, off);
            s1 += __shfl_down_sync(0xffffffffu, s1, off);
        }
        if (lane == 0) {
            scores[t] = s0 * scale;
            scores[t + nwarps] = s1 * scale;
        }
    }
    if (t < end) {
        const float* krow = kbase + (size_t) t * kv_w;
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < steps) sum += qreg[j] * krow[lane + 32 * j];
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) scores[t] = sum * scale;
    }
    __syncthreads();

    // softmax in float, parallel across all threads
    float lmax = -3.402823e38f;
    for (int t = tid; t < end; t += nthreads) lmax = fmaxf(lmax, scores[t]);
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    if (lane == 0) red[warp] = lmax;
    __syncthreads();
    float m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float lsum = 0.f;
    for (int t = tid; t < end; t += nthreads) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        lsum += e;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    float z = 0.f;
    for (int w = 0; w < nwarps; ++w) z += red[w];
    const float inv = 1.f / z;
    for (int t = tid; t < end; t += nthreads) scores[t] *= inv;
    __syncthreads();

    // values: warps stride over the context positions too (two in flight), each lane keeps `steps`
    // output dims; the warps' partials reduce through shared memory (H <= 256, 512 threads = 16 warps).
    __shared__ float vred[16][256];
    float acc0[8], acc1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc0[j] = acc1[j] = 0.f;
    const size_t vbase = (size_t) kv_h * (size_t) H;
    t = warp;
    for (; t + nwarps < end; t += 2 * nwarps) {
        const float sc0 = scores[t], sc1 = scores[t + nwarps];
        const float* r0 = cache_v + vbase + (size_t) t * (size_t) kv_w;
        const float* r1 = cache_v + vbase + (size_t) (t + nwarps) * (size_t) kv_w;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < steps) {
                const int d = lane + 32 * j;
                acc0[j] += sc0 * r0[d];
                acc1[j] += sc1 * r1[d];
            }
        }
    }
    if (t < end) {
        const float sc = scores[t];
        const float* vrow = cache_v + vbase + (size_t) t * (size_t) kv_w;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < steps) acc0[j] += sc * vrow[lane + 32 * j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        if (d < H) vred[warp][d] = acc0[j] + acc1[j];
    }
    __syncthreads();
    for (int d = tid; d < H; d += nthreads) {
        float a = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) a += vred[w][d];
        const float sig = 1.0f / (1.0f + expf(-gate[d]));
        out[(size_t) b * q_w + h * H + d] = a * sig;
    }
}

}  // namespace

// Cross-slot tower state: one batch of activated slots runs the 13 layers as n-token GEMMs, so the
// weight blob is read once per frame instead of once per slot.
struct BatchCtx {
    float* scratch = nullptr;
    float *hidden_in = nullptr, *state_a = nullptr, *state_b = nullptr, *unseen = nullptr;
    float *cat = nullptr, *mixed = nullptr, *xn = nullptr, *qkv = nullptr, *attn = nullptr;
    float *attn_in = nullptr, *h = nullptr, *fn = nullptr, *g = nullptr, *u = nullptr;
    float *gu = nullptr, *mid = nullptr, *head = nullptr;
    float* hidden_src = nullptr;                 // device staging for rows whose hidden arrives from the host
    StepDyn* dyn_h = nullptr;                    // pinned [kMaxBatch] decode staging (fixed address -> capturable memcpy)
    StepDyn* d_dyn = nullptr;                    // device [kMaxBatch] decode copy read by the kernels
    StepDyn* pdyn_h = nullptr;                   // pinned [kMaxBatch] prefill staging (separate: prefill is async)
    StepDyn* pdyn = nullptr;                     // device [kMaxBatch] prefill copy read by the kernels
    double *h_uni = nullptr, *d_uni = nullptr;   // pinned/device [kMaxBatch][16] residual uniforms
    int *h_codes = nullptr, *d_codes = nullptr;  // pinned/device [kMaxBatch][16] sampled codes
    cudaGraphExec_t gexec[TowerCuda::kMaxBatch + 1] = {};   // captured decode frame graph per active count
    int gexec_cap[TowerCuda::kMaxBatch + 1] = {};           // attention smem capacity baked in that graph
    cudaGraphExec_t pgexec[TowerCuda::kMaxBatch + 1] = {};  // captured prefill graph per row count
    int pgexec_cap[TowerCuda::kMaxBatch + 1] = {};
    bool graph_off = false;
    cudaStream_t stream = nullptr;

    ~BatchCtx() {
        for (int i = 0; i <= TowerCuda::kMaxBatch; ++i) {
            if (gexec[i]) cudaGraphExecDestroy(gexec[i]);
            if (pgexec[i]) cudaGraphExecDestroy(pgexec[i]);
        }
        if (stream) cudaStreamDestroy(stream);
        if (scratch) cudaFree(scratch);
        if (d_dyn) cudaFree(d_dyn);
        if (dyn_h) cudaFreeHost(dyn_h);
        if (pdyn) cudaFree(pdyn);
        if (pdyn_h) cudaFreeHost(pdyn_h);
        if (d_uni) cudaFree(d_uni);
        if (h_uni) cudaFreeHost(h_uni);
        if (d_codes) cudaFree(d_codes);
        if (h_codes) cudaFreeHost(h_codes);
    }

    bool init(int D, int I, int V, int q_w, int qkv_w, std::string& err) {
        const size_t per = (size_t) 13 * D + qkv_w + q_w + (size_t) 3 * I + V;
        if (cudaMalloc((void**) &scratch, per * TowerCuda::kMaxBatch * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of device memory for batch scratch";
            return false;
        }
        size_t at = 0;
        auto alloc = [&](size_t cnt) -> float* {
            float* p = scratch + at;
            at += cnt * TowerCuda::kMaxBatch;
            return p;
        };
        hidden_in = alloc(D);
        state_a = alloc(D);
        state_b = alloc(D);
        unseen = alloc(D);
        cat = alloc(2 * D);
        mixed = alloc(D);
        xn = alloc(D);
        qkv = alloc(qkv_w);
        attn = alloc(q_w);
        attn_in = alloc(D);
        h = alloc(D);
        fn = alloc(D);
        g = alloc(I);
        u = alloc(I);
        gu = alloc(I);
        mid = alloc(D);
        head = alloc(V);
        hidden_src = alloc(D);
        while (at < per * TowerCuda::kMaxBatch) scratch[at++] = 0.f;
        const int B = TowerCuda::kMaxBatch;
        if (cudaMalloc((void**) &d_dyn, (size_t) B * sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &dyn_h, (size_t) B * sizeof(StepDyn), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &pdyn, (size_t) B * sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &pdyn_h, (size_t) B * sizeof(StepDyn), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &d_uni, (size_t) B * 16 * sizeof(double)) != cudaSuccess ||
            cudaHostAlloc((void**) &h_uni, (size_t) B * 16 * sizeof(double), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &d_codes, (size_t) B * 16 * sizeof(int)) != cudaSuccess ||
            cudaHostAlloc((void**) &h_codes, (size_t) B * 16 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of memory for batch samples";
            return false;
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: cannot create batch stream";
            return false;
        }
        return true;
    }
};

struct TowerCuda::Shared {
    const TowerWeights* w = nullptr;
    const uint8_t* host_blob = nullptr;
    uint8_t* d_blob = nullptr;
    int layers = 0;
    int D = 0, I = 0, H = 0, V = 0, q_w = 0, kv_w = 0, qkv_w = 0;
    std::unique_ptr<BatchCtx> batch;

    ~Shared() {
        batch.reset();
        if (d_blob) cudaFree(d_blob);
    }
    const uint16_t* dev(const Bf16Mat& m) const {
        const size_t off = (size_t) (reinterpret_cast<const uint8_t*>(m.data) - host_blob);
        return reinterpret_cast<const uint16_t*>(d_blob + off);
    }
};

struct TowerCuda::Impl {
    std::shared_ptr<Shared> s;
    float* d_cache = nullptr;
    float* d_scratch = nullptr;
    int cap = 0;
    float *d_hidden_in = nullptr, *d_state_a = nullptr, *d_state_b = nullptr, *d_unseen = nullptr;
    float *d_cat = nullptr, *d_mixed = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_attn = nullptr;
    float *d_attn_in = nullptr, *d_h = nullptr, *d_fn = nullptr, *d_g = nullptr, *d_u = nullptr;
    float *d_gu = nullptr, *d_mid = nullptr, *d_head = nullptr, *d_hidden_src = nullptr;
    double* d_uni = nullptr;
    int* d_codes = nullptr;
    int* h_codes = nullptr;                 // pinned host buffer for the async D2H of the residual codes
    StepDyn* dyn_h = nullptr;               // pinned host staging for StepDyn (fixed address -> capturable memcpy)
    StepDyn* d_dyn = nullptr;               // device copy read by the tower kernels
    StepDyn* pre_dyn_h = nullptr;           // pinned [cap] prefill staging, one slot per row position (rows queue async)
    StepDyn* pre_dyn = nullptr;             // device [cap] prefill copy read by the tower kernels
    double* h_uni = nullptr;                // pinned host staging for the residual uniforms
    cudaGraphExec_t gexec = nullptr;        // captured per-frame tower graph (decode path)
    cudaEvent_t done = nullptr;             // prefill/mix completion, ordered before the shared batch stream
    bool graph_off = false;                 // capture unsupported: fall back to direct launches
    std::vector<float> head_host;
    cudaStream_t stream = nullptr;

    ~Impl() {
        if (gexec) cudaGraphExecDestroy(gexec);
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
        if (d_cache) cudaFree(d_cache);
        if (d_scratch) cudaFree(d_scratch);
        if (d_uni) cudaFree(d_uni);
        if (d_codes) cudaFree(d_codes);
        if (h_codes) cudaFreeHost(h_codes);
        if (d_dyn) cudaFree(d_dyn);
        if (dyn_h) cudaFreeHost(dyn_h);
        if (pre_dyn) cudaFree(pre_dyn);
        if (pre_dyn_h) cudaFreeHost(pre_dyn_h);
        if (h_uni) cudaFreeHost(h_uni);
    }

    const uint16_t* dev(const Bf16Mat& m) const { return s->dev(m); }

    // Per-slot scratch and stream over shared weights.
    bool init(std::shared_ptr<Shared> shared, std::string& err) {
        s = std::move(shared);
        const int D = s->D, I = s->I, V = s->V, q_w = s->q_w, qkv_w = s->qkv_w;
        const size_t exact = (size_t) 13 * D + qkv_w + q_w + (size_t) 3 * I + V;
        if (cudaMalloc((void**) &d_scratch, exact * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of device memory for scratch";
            return false;
        }
        size_t at = 0;
        auto alloc = [&](size_t cnt) -> float* {
            float* p = d_scratch + at;
            at += cnt;
            return p;
        };
        d_hidden_in = alloc(D);
        d_state_a = alloc(D);
        d_state_b = alloc(D);
        d_unseen = alloc(D);
        d_cat = alloc(2 * D);
        d_mixed = alloc(D);
        d_xn = alloc(D);
        d_qkv = alloc(qkv_w);
        d_attn = alloc(q_w);
        d_attn_in = alloc(D);
        d_h = alloc(D);
        d_fn = alloc(D);
        d_g = alloc(I);
        d_u = alloc(I);
        d_gu = alloc(I);
        d_mid = alloc(D);
        d_head = alloc(V);
        d_hidden_src = alloc(D);
        head_host.assign((size_t) V, 0.f);
        if (cudaMalloc((void**) &d_uni, 16 * sizeof(double)) != cudaSuccess ||
            cudaMalloc((void**) &d_codes, 16 * sizeof(int)) != cudaSuccess ||
            cudaMallocHost((void**) &h_codes, 16 * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**) &d_dyn, sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &dyn_h, sizeof(StepDyn), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &h_uni, 16 * sizeof(double), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of memory for residual samples";
            return false;
        }
        (void) cudaFuncSetAttribute(k_attn_gated, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        (void) cudaGetLastError();
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: cannot create stream";
            return false;
        }
        return true;
    }

    // One layer over `n_tok` contiguous rows of the per-call scratch (one row for the single-slot path).
    struct LayerIO {
        int n_tok = 1;
        float *hidden_in = nullptr, *hidden_out = nullptr, *unseen = nullptr, *cat = nullptr, *mixed = nullptr;
        float *xn = nullptr, *qkv = nullptr, *attn = nullptr, *attn_in = nullptr, *h = nullptr, *fn = nullptr;
        float *g = nullptr, *u = nullptr, *gu = nullptr, *mid = nullptr;
        const StepDyn* d_dyn = nullptr;
        int smem_cap = 0;
    };

    bool run_layer(const TowerWeights& tw, const TowerLayerWeights& L, int layer_idx, LayerIO& r, int allow_unseen,
                   const int* d_code_base, int code_stride, int code_off, cudaStream_t st, std::string& err) {
        const AudioGeometry& g = tw.geo;
        const int D = s->D, I = s->I, H = s->H, V = s->V, q_w = s->q_w, kv_w = s->kv_w, qkv_w = s->qkv_w;
        const int n = r.n_tok;
        k_mix_norm<<<n, 256, 0, st>>>(r.hidden_in, dev(L.embed), d_code_base, code_stride, code_off, allow_unseen, V,
                                      r.unseen, r.d_dyn, layer_idx, dev(L.enorm), dev(L.hnorm), r.cat, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.cat, 2 * D, dev(L.eh_proj), r.mixed, D, 2 * D, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda eh_proj: ") + e.what();
            return false;
        }
        k_zero_centered_rms<<<n, 256, 0, st>>>(r.mixed, dev(L.attn_norm), r.xn, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.xn, D, dev(L.wqkv), r.qkv, qkv_w, D, qkv_w, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda wqkv: ") + e.what();
            return false;
        }
        k_qk_norm_rope<<<dim3(g.n_head + g.n_local_heads, n), 256, 0, st>>>(
            r.qkv, dev(L.q_norm), dev(L.k_norm), g.n_head, g.n_local_heads, H,
            (int) std::lround((double) H * g.rotary_percent), q_w, kv_w, qkv_w, r.d_dyn, layer_idx, g.rope_base,
            g.norm_eps);
        k_copy_v<<<n, 256, 0, st>>>(r.qkv, r.d_dyn, kv_w, qkv_w, q_w, layer_idx);
        const float scale = 1.0f / std::sqrt((float) H);
        k_attn_gated<<<dim3(g.n_head, n), 512, (size_t) (r.smem_cap + 1) * sizeof(float), st>>>(
            r.qkv, r.d_dyn, layer_idx, g.n_head, g.n_local_heads, H, kv_w, q_w, qkv_w, scale, r.attn);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.attn, q_w, dev(L.wo), r.attn_in, D, q_w, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda wo: ") + e.what();
            return false;
        }
        k_residual_rms<<<n, 256, 0, st>>>(r.mixed, r.attn_in, dev(L.ffn_norm), r.h, r.fn, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_pair(r.fn, D, dev(L.w1), r.g, I, I, dev(L.w3), r.u, I, I, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda w1/w3: ") + e.what();
            return false;
        }
        k_silu_mul<<<dim3((I + 255) / 256, n), 256, 0, st>>>(r.g, r.u, r.gu, I);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.gu, I, dev(L.w2), r.mid, D, I, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda w2: ") + e.what();
            return false;
        }
        k_residual_rms<<<n, 256, 0, st>>>(r.h, r.mid, dev(L.final_norm), nullptr, r.hidden_out, D, g.norm_eps);
        TCK(cudaGetLastError());
        return true;
    }
};

TowerCuda::TowerCuda() = default;
TowerCuda::~TowerCuda() = default;

bool TowerCuda::load(const TowerWeights& w, std::string& err) {
    ready_ = false;
    w_ = &w;
    geo_ = w.geo;
    impl_.reset();
    shared_.reset();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        (void) cudaGetLastError();
        return true;   // host fallback
    }
    auto sh = std::make_shared<Shared>();
    sh->w = &w;
    sh->host_blob = w.blob.data();
    const AudioGeometry& g = w.geo;
    sh->D = g.dim;
    sh->I = g.intermediate_size;
    sh->H = g.head_dim;
    sh->V = g.codebook_vocab;
    sh->q_w = g.n_head * g.head_dim;
    sh->kv_w = g.n_local_heads * g.head_dim;
    sh->qkv_w = 2 * sh->q_w + 2 * sh->kv_w;
    sh->layers = (int) (w.shared.size() + w.residual.size());
    if (sh->H > 256 || g.head_dim <= 0 || g.n_head <= 0 || g.n_local_heads <= 0 ||
        g.n_head % g.n_local_heads != 0) {
        err = "tower_cuda: unsupported tower head geometry";
        return false;
    }
    if (w.blob.empty() || w.blob.size() > (size_t) 4 * 1024 * 1024 * 1024) {
        err = "tower_cuda: bad weight blob";
        return false;
    }
    if (cudaMalloc((void**) &sh->d_blob, w.blob.size()) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "tower_cuda: out of device memory for tower weights";
        return false;
    }
    if (cudaMemcpy(sh->d_blob, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("tower_cuda upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    auto impl = std::make_unique<Impl>();
    if (!impl->init(sh, err)) return false;
    shared_ = std::move(sh);
    impl_ = std::move(impl);
    ready_ = true;
    return true;
}

std::unique_ptr<TowerCuda> TowerCuda::clone() const {
    auto out = std::make_unique<TowerCuda>();
    out->w_ = w_;
    out->geo_ = geo_;
    out->shared_ = shared_;
    if (ready_ && shared_ && impl_) {
        auto impl = std::make_unique<Impl>();
        std::string err;
        if (!impl->init(shared_, err)) return nullptr;
        out->impl_ = std::move(impl);
        out->ready_ = true;
    }
    return out;
}

bool TowerCuda::begin(int max_seq_len, std::string& err) {
    if (!w_) {
        err = "tower_cuda: load first";
        return false;
    }
    if (max_seq_len < 1) {
        err = "tower_cuda: max_seq_len < 1";
        return false;
    }
    if (!ready_) return cpu_.init(*w_, max_seq_len, err);
    if (max_seq_len > impl_->cap || !impl_->d_cache) {
        if (impl_->stream) cudaStreamSynchronize(impl_->stream);
        if (impl_->gexec) {                     // cache pointers are baked into the frame graph
            cudaGraphExecDestroy(impl_->gexec);
            impl_->gexec = nullptr;
        }
        if (impl_->d_cache) {
            cudaFree(impl_->d_cache);
            impl_->d_cache = nullptr;
            impl_->cap = 0;
        }
        if (impl_->pre_dyn) {
            cudaFree(impl_->pre_dyn);
            impl_->pre_dyn = nullptr;
        }
        if (impl_->pre_dyn_h) {
            cudaFreeHost(impl_->pre_dyn_h);
            impl_->pre_dyn_h = nullptr;
        }
        const size_t bytes = (size_t) shared_->layers * 2 * (size_t) max_seq_len * (size_t) shared_->kv_w * sizeof(float);
        if (cudaMalloc((void**) &impl_->d_cache, bytes) != cudaSuccess ||
            cudaMalloc((void**) &impl_->pre_dyn, (size_t) max_seq_len * sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &impl_->pre_dyn_h, (size_t) max_seq_len * sizeof(StepDyn), cudaHostAllocDefault) !=
                cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of device memory for tower K/V caches";
            return false;
        }
        impl_->cap = max_seq_len;
    }
    return true;
}

void TowerCuda::set_seed(uint64_t seed) {
    rng_.seed(seed);
    if (!ready_) cpu_.set_seed(seed);
}

bool TowerCuda::prefill_row(const float* hidden_d, int position, const Frame& prev, const Frame& next, std::string& err) {
    return ready_ ? prefill_row_gpu(hidden_d, position, prev, next, err) : cpu_.prefill_row(hidden_d, position, prev, next, err);
}

bool TowerCuda::decode_step_launch(const float* logits, int64_t vocab, const float* hidden_d, int position,
                                   const Frame& prev, const SamplingParams& sampling, const int64_t* history,
                                   int n_history, std::string& err) {
    pending_.ids.clear();
    if (!ready_) {
        Frame out;
        if (!cpu_.decode_step(logits, vocab, hidden_d, position, prev, sampling, history, n_history, out, err))
            return false;
        pending_ = std::move(out);
        return true;
    }
    return decode_step_launch_gpu(logits, vocab, hidden_d, position, prev, sampling, history, n_history, err);
}

bool TowerCuda::decode_step_collect(Frame& out, std::string& err) {
    if (!ready_) {
        out = std::move(pending_);
        pending_.ids.clear();
        return true;
    }
    return decode_step_collect_gpu(out, err);
}

bool TowerCuda::decode_step(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                            const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                            std::string& err) {
    if (!decode_step_launch(logits, vocab, hidden_d, position, prev, sampling, history, n_history, err)) return false;
    return decode_step_collect(out, err);
}

bool TowerCuda::prefill_row_gpu(const float* hidden_d, int position, const Frame& prev, const Frame& next,
                                std::string& err) {
    if (!impl_ || position < 0 || position >= impl_->cap) {
        err = "tower_cuda: position out of range";
        return false;
    }
    const AudioGeometry& g = geo_;
    if ((int) next.ids.size() != 1 + g.num_codebooks) {
        err = "tower_cuda: bad frame width";
        return false;
    }
    Impl& I = *impl_;
    const cudaStream_t stream = I.stream;
    if (!I.d_cache || !I.pre_dyn || !I.pre_dyn_h) {
        err = "tower_cuda: begin() before prefill";
        return false;
    }
    StepDyn& d = I.pre_dyn_h[position];    // per-position slot: rows queue async on the stream
    const float* hid_src = hidden_d;
    if (!is_device_ptr(hidden_d)) {     // host callers: stage the row on the device first
        TCK(cudaMemcpyAsync(I.d_hidden_src, hidden_d, (size_t) I.s->D * sizeof(float), cudaMemcpyHostToDevice, stream));
        hid_src = I.d_hidden_src;
    }
    d.hidden_src = hid_src;
    d.position = position;
    d.semantic = (next.ids[0] >= g.semantic_start_token && next.ids[0] <= g.semantic_end_token) ? 1 : 0;
    d.rows_n = 0;
    if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
        prev.ids[0] <= g.semantic_end_token) {
        for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
            const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) I.s->V - 1);
            d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * I.s->V + code);
        }
    }
    for (int li = 0; li < 16; ++li) d.code[li] = 0;
    const int c0 = (int) std::clamp(next.ids[1], (int64_t) 0, (int64_t) I.s->V - 1);
    for (size_t i = 0; i < w_->shared.size(); ++i) d.code[i] = c0;
    for (int j = 0; j < g.codebook_layers; ++j)
        d.code[w_->shared.size() + (size_t) j] = (int) std::clamp(next.ids[(size_t) (1 + j)], (int64_t) 0, (int64_t) I.s->V - 1);
    d.temperature = 0.f;
    d.top_k = 1;
    d.top_p = 1.f;
    d.cache_base = I.d_cache;
    d.cap = I.cap;
    TCK(cudaMemcpyAsync(I.pre_dyn + position, &d, sizeof(StepDyn), cudaMemcpyHostToDevice, stream));
    k_copy_in<<<1, 256, 0, stream>>>(I.pre_dyn + position, I.d_hidden_in, I.s->D);
    k_unseen_rows<<<1, 256, 0, stream>>>(I.dev(w_->codebook_embeddings), I.pre_dyn + position, I.s->D, I.d_unseen);
    Impl::LayerIO io{};
    io.n_tok = 1;
    io.d_dyn = I.pre_dyn + position;
    io.smem_cap = I.cap;
    io.hidden_in = I.d_hidden_in;
    io.hidden_out = I.d_state_a;
    io.unseen = I.d_unseen;
    io.cat = I.d_cat;
    io.mixed = I.d_mixed;
    io.xn = I.d_xn;
    io.qkv = I.d_qkv;
    io.attn = I.d_attn;
    io.attn_in = I.d_attn_in;
    io.h = I.d_h;
    io.fn = I.d_fn;
    io.g = I.d_g;
    io.u = I.d_u;
    io.gu = I.d_gu;
    io.mid = I.d_mid;
    int li = 0;
    for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
        if (!I.run_layer(*w_, w_->shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, stream, err)) return false;
        std::swap(io.hidden_in, io.hidden_out);
    }
    for (int j = 0; j < g.codebook_layers; ++j, ++li) {
        if (!I.run_layer(*w_, w_->residual[(size_t) j], li, io, 0, nullptr, 0, 0, stream, err)) return false;
        std::swap(io.hidden_in, io.hidden_out);
    }
    TCK(cudaGetLastError());
    return true;
}

bool TowerCuda::decode_step_launch_gpu(const float* logits, int64_t vocab, const float* hidden_d, int position,
                                       const Frame& prev, const SamplingParams& sampling, const int64_t* history,
                                       int n_history, std::string& err) {
    if (!impl_ || position < 0 || position >= impl_->cap) {
        err = "tower_cuda: position out of range";
        return false;
    }
    Frame& out = pending_;
    const AudioGeometry& g = geo_;
    Impl& I = *impl_;
    const cudaStream_t stream = I.stream;
    const int D = I.s->D, V = I.s->V;
    (void) D;
    (void) V;
    int64_t main_id = 0;
    if (!sample_tower_main(logits, vocab, g, sampling, rng_, history, n_history, main_id, err)) return false;
    out.ids.assign((size_t) (1 + g.num_codebooks), 0);
    out.ids[0] = main_id;
    const bool semantic = main_id >= g.semantic_start_token && main_id <= g.semantic_end_token;
    const int c0 = semantic ? (int) std::clamp(main_id - g.semantic_start_token, (int64_t) 0, (int64_t) I.s->V - 1) : 0;
    out.ids[1] = c0;

    // Per-frame dynamic inputs, uploaded once per launch as a StepDyn block.
    StepDyn& d = *I.dyn_h;
    const float* hid_src = hidden_d;
    if (!is_device_ptr(hidden_d)) {     // host callers: stage the row on the device first
        TCK(cudaMemcpyAsync(I.d_hidden_src, hidden_d, (size_t) I.s->D * sizeof(float), cudaMemcpyHostToDevice, stream));
        hid_src = I.d_hidden_src;
    }
    d.hidden_src = hid_src;
    d.position = position;
    d.semantic = semantic ? 1 : 0;
    d.rows_n = 0;
    if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
        prev.ids[0] <= g.semantic_end_token) {
        for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
            const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) I.s->V - 1);
            d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * I.s->V + code);
        }
    }
    for (int li = 0; li < 16; ++li) d.code[li] = c0;
    d.temperature = sampling.temperature;
    d.top_k = sampling.top_k;
    d.top_p = sampling.top_p;
    d.cache_base = I.d_cache;
    d.cap = I.cap;
    const int legal = std::min(g.residual_codebook, I.s->V);
    if (g.codebook_layers > 16) {
        err = "tower_cuda: too many residual layers";
        return false;
    }
    {
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (int j = 0; j < g.codebook_layers; ++j) I.h_uni[j] = uni(rng_);
    }

    // The whole frame: static pointers from this Impl are baked at capture, dynamic values ride in d_dyn / h_uni.
    auto launch_frame = [&]() -> bool {
        TCK(cudaMemcpyAsync(I.d_dyn, I.dyn_h, sizeof(StepDyn), cudaMemcpyHostToDevice, stream));
        k_copy_in<<<1, 256, 0, stream>>>(I.d_dyn, I.d_hidden_in, I.s->D);
        k_unseen_rows<<<1, 256, 0, stream>>>(I.dev(w_->codebook_embeddings), I.d_dyn, I.s->D, I.d_unseen);
        Impl::LayerIO io{};
        io.n_tok = 1;
        io.d_dyn = I.d_dyn;
        io.smem_cap = I.cap;
        io.hidden_in = I.d_hidden_in;
        io.hidden_out = I.d_state_a;
        io.unseen = I.d_unseen;
        io.cat = I.d_cat;
        io.mixed = I.d_mixed;
        io.xn = I.d_xn;
        io.qkv = I.d_qkv;
        io.attn = I.d_attn;
        io.attn_in = I.d_attn_in;
        io.h = I.d_h;
        io.fn = I.d_fn;
        io.g = I.d_g;
        io.u = I.d_u;
        io.gu = I.d_gu;
        io.mid = I.d_mid;
        int li = 0;
        for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
            if (!I.run_layer(*w_, w_->shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, stream, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
        }
        TCK(cudaMemcpyAsync(I.d_uni, I.h_uni, (size_t) g.codebook_layers * sizeof(double), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < g.codebook_layers; ++j, ++li) {
            const int* d_code = j == 0 ? nullptr : I.d_codes;
            if (!I.run_layer(*w_, w_->residual[(size_t) j], li, io, 0, d_code, 0, j - 1, stream, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
            try {
                kernels::bf16_gemv_fp32_mmvf(io.hidden_in, I.dev(w_->heads[(size_t) j]), I.d_head, I.s->D, legal,
                                             stream);
            } catch (const std::exception& e) {
                err = std::string("tower_cuda head: ") + e.what();
                return false;
            }
            k_sample_residual<<<1, 1024, 0, stream>>>(I.d_head, I.s->V, legal, I.d_dyn, I.d_uni, 0, j, I.d_codes, 0, j);
        }
        TCK(cudaMemcpyAsync(I.h_codes, I.d_codes, (size_t) g.codebook_layers * sizeof(int), cudaMemcpyDeviceToHost, stream));
        return true;                // no wait here: decode_step_collect syncs and reads h_codes
    };

    if (!I.gexec && !I.graph_off) {
        const cudaError_t be = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (be == cudaSuccess) {
            const bool okf = launch_frame();
            cudaGraph_t graph = nullptr;
            const cudaError_t ee = cudaStreamEndCapture(stream, &graph);
            if (okf && ee == cudaSuccess && graph) {
                const cudaError_t ie = cudaGraphInstantiate(&I.gexec, graph, 0);
                (void) cudaGraphDestroy(graph);
                if (ie != cudaSuccess || !I.gexec) {
                    I.gexec = nullptr;
                    I.graph_off = true;
                    std::fprintf(stderr, "[tower] frame graph instantiate failed (%s); direct launches\n",
                                 cudaGetErrorString(ie));
                    (void) cudaGetLastError();
                    return launch_frame();
                }
            } else {
                if (graph) cudaGraphDestroy(graph);
                I.graph_off = true;
                const cudaError_t ce = cudaPeekAtLastError();
                std::fprintf(stderr, "[tower] frame graph capture failed (%s); direct launches\n",
                             cudaGetErrorString(ee != cudaSuccess ? ee : ce));
                (void) cudaGetLastError();
                return launch_frame();
            }
        } else {
            I.graph_off = true;
            std::fprintf(stderr, "[tower] frame graph begin failed (%s); direct launches\n", cudaGetErrorString(be));
            (void) cudaGetLastError();
        }
    }
    if (I.gexec) {
        TCK(cudaGraphLaunch(I.gexec, stream));
        return true;
    }
    return launch_frame();
}

bool TowerCuda::decode_step_collect_gpu(Frame& out, std::string& err) {
    Impl& I = *impl_;
    const AudioGeometry& g = geo_;
    TCK(cudaStreamSynchronize(I.stream));
    out = pending_;
    for (int j = 0; j < g.codebook_layers; ++j) {
        if (I.h_codes[j] < 0) {
            err = "tower: non-finite logits";
            return false;
        }
        out.ids[(size_t) (2 + j)] = I.h_codes[j];
    }
    return true;
}

bool TowerCuda::decode_batch_launch(const TowerBatchItem* items, int n, std::string& err) {
    if (!items || n < 1 || n > kMaxBatch) {
        err = "tower_cuda: bad batch size";
        return false;
    }
    TowerCuda* first = items[0].tower;
    if (!first || !first->ready_ || !first->impl_ || !first->shared_ || !first->shared_->w) {
        err = "tower_cuda: batch needs the device tower";
        return false;
    }
    Shared& sh = *first->shared_;
    const TowerWeights& w = *sh.w;
    const AudioGeometry& g = w.geo;
    if (g.codebook_layers > 16 || (int) w.shared.size() + (int) w.residual.size() > 16) {
        err = "tower_cuda: too many tower layers";
        return false;
    }
    int max_cap = 0;
    for (int i = 0; i < n; ++i) {
        const TowerBatchItem& it = items[i];
        TowerCuda* t = it.tower;
        if (!t || t->shared_ != first->shared_ || !t->ready_ || !t->impl_ || !it.hidden_d || !it.prev ||
            !it.sampling) {
            err = "tower_cuda: batch item outside the loaded weights";
            return false;
        }
        Impl& I = *t->impl_;
        if (!I.d_cache || it.position < 0 || it.position >= I.cap) {
            err = "tower_cuda: position out of range";
            return false;
        }
        max_cap = std::max(max_cap, I.cap);
    }
    if (!sh.batch) {
        auto bc = std::make_unique<BatchCtx>();
        if (!bc->init(sh.D, sh.I, sh.V, sh.q_w, sh.qkv_w, err)) return false;
        sh.batch = std::move(bc);
    }
    BatchCtx& bc = *sh.batch;
    const int legal = std::min(g.residual_codebook, sh.V);

    // Host side: sample each slot's main token and its residual uniforms; fill its StepDyn row.
    for (int i = 0; i < n; ++i) {
        const TowerBatchItem& it = items[i];
        TowerCuda& t = *it.tower;
        Impl& I = *t.impl_;
        Frame& out = t.pending_;
        int64_t main_id = 0;
        if (!sample_tower_main(it.logits, it.vocab, g, *it.sampling, t.rng_, it.history, it.n_history, main_id, err))
            return false;
        out.ids.assign((size_t) (1 + g.num_codebooks), 0);
        out.ids[0] = main_id;
        const bool semantic = main_id >= g.semantic_start_token && main_id <= g.semantic_end_token;
        const int c0 = semantic ? (int) std::clamp(main_id - g.semantic_start_token, (int64_t) 0, (int64_t) sh.V - 1) : 0;
        out.ids[1] = c0;
        StepDyn& d = bc.dyn_h[i];
        std::memset(&d, 0, sizeof(d));
        const float* hid = it.hidden_d;
        if (!is_device_ptr(hid)) {
            hid = bc.hidden_src + (size_t) i * (size_t) sh.D;
            TCK(cudaMemcpyAsync(bc.hidden_src + (size_t) i * (size_t) sh.D, it.hidden_d,
                                (size_t) sh.D * sizeof(float), cudaMemcpyHostToDevice, bc.stream));
        }
        d.hidden_src = hid;
        d.position = it.position;
        d.semantic = semantic ? 1 : 0;
        d.rows_n = 0;
        if ((int) it.prev->ids.size() == 1 + g.num_codebooks && it.prev->ids[0] >= g.semantic_start_token &&
            it.prev->ids[0] <= g.semantic_end_token) {
            for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
                const int64_t code = std::clamp(it.prev->ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) sh.V - 1);
                d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * sh.V + code);
            }
        }
        for (int li = 0; li < 16; ++li) d.code[li] = c0;
        d.temperature = it.sampling->temperature;
        d.top_k = it.sampling->top_k;
        d.top_p = it.sampling->top_p;
        d.cache_base = I.d_cache;
        d.cap = I.cap;
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (int j = 0; j < g.codebook_layers; ++j) bc.h_uni[(size_t) i * 16 + j] = uni(t.rng_);
        // Order the shared batch stream after this slot's prefill/mix stream.
        TCK(cudaEventRecord(I.done, I.stream));
        TCK(cudaStreamWaitEvent(bc.stream, I.done, 0));
    }

    Impl& I0 = *first->impl_;
    const cudaStream_t st = bc.stream;
    auto launch_frame = [&]() -> bool {
        TCK(cudaMemcpyAsync(bc.d_dyn, bc.dyn_h, (size_t) n * sizeof(StepDyn), cudaMemcpyHostToDevice, st));
        k_copy_in<<<n, 256, 0, st>>>(bc.d_dyn, bc.hidden_in, sh.D);
        k_unseen_rows<<<n, 256, 0, st>>>(sh.dev(w.codebook_embeddings), bc.d_dyn, sh.D, bc.unseen);
        Impl::LayerIO io{};
        io.n_tok = n;
        io.d_dyn = bc.d_dyn;
        io.smem_cap = max_cap;
        io.hidden_in = bc.hidden_in;
        io.hidden_out = bc.state_a;
        io.unseen = bc.unseen;
        io.cat = bc.cat;
        io.mixed = bc.mixed;
        io.xn = bc.xn;
        io.qkv = bc.qkv;
        io.attn = bc.attn;
        io.attn_in = bc.attn_in;
        io.h = bc.h;
        io.fn = bc.fn;
        io.g = bc.g;
        io.u = bc.u;
        io.gu = bc.gu;
        io.mid = bc.mid;
        int li = 0;
        for (size_t i = 0; i < w.shared.size(); ++i, ++li) {
            if (!I0.run_layer(w, w.shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, st, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
        }
        TCK(cudaMemcpyAsync(bc.d_uni, bc.h_uni, (size_t) n * 16 * sizeof(double), cudaMemcpyHostToDevice, st));
        for (int j = 0; j < g.codebook_layers; ++j, ++li) {
            const int* d_code = j == 0 ? nullptr : bc.d_codes;
            if (!I0.run_layer(w, w.residual[(size_t) j], li, io, 0, d_code, 16, j - 1, st, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
            try {
                kernels::bf16_gemv_fp32_mmvf_multi(io.hidden_in, sh.D, sh.dev(w.heads[(size_t) j]), bc.head, sh.V, sh.D,
                                                   legal, n, st);
            } catch (const std::exception& e) {
                err = std::string("tower_cuda head: ") + e.what();
                return false;
            }
            k_sample_residual<<<n, 1024, 0, st>>>(bc.head, sh.V, legal, bc.d_dyn, bc.d_uni, 16, j, bc.d_codes, 16, j);
        }
        TCK(cudaMemcpyAsync(bc.h_codes, bc.d_codes, (size_t) n * 16 * sizeof(int), cudaMemcpyDeviceToHost, st));
        return true;                // no wait here: decode_batch_collect syncs and reads h_codes
    };

    if (!bc.graph_off) {
        if (bc.gexec[n] && bc.gexec_cap[n] < max_cap) {   // attention smem is baked into the captured graph
            cudaGraphExecDestroy(bc.gexec[n]);
            bc.gexec[n] = nullptr;
            bc.gexec_cap[n] = 0;
        }
        if (!bc.gexec[n]) {
            const cudaError_t be = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            if (be != cudaSuccess) {
                bc.graph_off = true;
                (void) cudaGetLastError();
                std::fprintf(stderr, "[tower] batch graph begin failed (%s); direct launches\n",
                             cudaGetErrorString(be));
            } else {
                const bool okf = launch_frame();
                cudaGraph_t graph = nullptr;
                const cudaError_t ee = cudaStreamEndCapture(st, &graph);
                if (!okf || ee != cudaSuccess || !graph) {
                    if (graph) cudaGraphDestroy(graph);
                    bc.graph_off = true;
                    const cudaError_t ce = cudaPeekAtLastError();
                    std::fprintf(stderr, "[tower] batch graph capture failed (%s); direct launches\n",
                                 cudaGetErrorString(ee != cudaSuccess ? ee : ce));
                    (void) cudaGetLastError();
                    if (!okf) return false;
                } else {
                    const cudaError_t ie = cudaGraphInstantiate(&bc.gexec[n], graph, 0);
                    (void) cudaGraphDestroy(graph);
                    if (ie != cudaSuccess || !bc.gexec[n]) {
                        bc.gexec[n] = nullptr;
                        bc.graph_off = true;
                        std::fprintf(stderr, "[tower] batch graph instantiate failed (%s); direct launches\n",
                                     cudaGetErrorString(ie));
                        (void) cudaGetLastError();
                    } else {
                        bc.gexec_cap[n] = max_cap;
                    }
                }
            }
        }
    }
    if (bc.gexec[n]) {
        TCK(cudaGraphLaunch(bc.gexec[n], st));
        return true;
    }
    return launch_frame();
}

bool TowerCuda::decode_batch_collect(TowerCuda* const* towers, int n, Frame* out, std::string& err) {
    if (!towers || !out || n < 1 || n > kMaxBatch || !towers[0] || !towers[0]->shared_ ||
        !towers[0]->shared_->batch) {
        err = "tower_cuda: bad batch collect";
        return false;
    }
    BatchCtx& bc = *towers[0]->shared_->batch;
    const AudioGeometry& g = towers[0]->geo_;
    TCK(cudaStreamSynchronize(bc.stream));
    for (int i = 0; i < n; ++i) {
        TowerCuda* t = towers[i];
        if (!t || t->shared_ != towers[0]->shared_) {
            err = "tower_cuda: batch collect across different weights";
            return false;
        }
        Frame f = std::move(t->pending_);
        f.ids.resize((size_t) (1 + g.num_codebooks), 0);
        for (int j = 0; j < g.codebook_layers; ++j) {
            const int c = bc.h_codes[(size_t) i * 16 + j];
            if (c < 0) {
                err = "tower: non-finite logits";
                return false;
            }
            f.ids[(size_t) (2 + j)] = c;
        }
        out[i] = std::move(f);
    }
    return true;
}

bool TowerCuda::prefill_batch(const TowerPrefillItem* items_all, int n_all, std::string& err) {
    if (!items_all || n_all < 1) {
        err = "tower_cuda: bad prefill batch";
        return false;
    }
    TowerCuda* first = items_all[0].tower;
    if (!first || !first->ready_ || !first->impl_ || !first->shared_ || !first->shared_->w) {
        err = "tower_cuda: prefill batch needs the device tower";
        return false;
    }
    Shared& sh = *first->shared_;
    const TowerWeights& w = *sh.w;
    const AudioGeometry& g = w.geo;
    if (g.codebook_layers > 16 || (int) w.shared.size() + (int) w.residual.size() > 16) {
        err = "tower_cuda: too many tower layers";
        return false;
    }
    if (!sh.batch) {
        auto bc = std::make_unique<BatchCtx>();
        if (!bc->init(sh.D, sh.I, sh.V, sh.q_w, sh.qkv_w, err)) return false;
        sh.batch = std::move(bc);
    }
    BatchCtx& bc = *sh.batch;
    Impl& I0 = *first->impl_;
    const cudaStream_t st = bc.stream;
    for (int off = 0; off < n_all; off += kMaxBatch) {
        const int n = std::min(kMaxBatch, n_all - off);
        const TowerPrefillItem* items = items_all + off;
        int max_cap = 0;
        for (int i = 0; i < n; ++i) {
            const TowerPrefillItem& it = items[i];
            TowerCuda* t = it.tower;
            if (!t || t->shared_ != first->shared_ || !t->ready_ || !t->impl_ || !it.hidden_d || !it.prev || !it.next) {
                err = "tower_cuda: prefill item outside the loaded weights";
                return false;
            }
            if ((int) it.next->ids.size() != 1 + g.num_codebooks) {
                err = "tower_cuda: bad frame width";
                return false;
            }
            Impl& I = *t->impl_;
            if (!I.d_cache || it.position < 0 || it.position >= I.cap) {
                err = "tower_cuda: position out of range";
                return false;
            }
            max_cap = std::max(max_cap, I.cap);
            StepDyn& d = bc.pdyn_h[i];
            std::memset(&d, 0, sizeof(d));
            const float* hid = it.hidden_d;
            if (!is_device_ptr(hid)) {
                hid = bc.hidden_src + (size_t) i * (size_t) sh.D;
                TCK(cudaMemcpyAsync(bc.hidden_src + (size_t) i * (size_t) sh.D, it.hidden_d,
                                    (size_t) sh.D * sizeof(float), cudaMemcpyHostToDevice, st));
            }
            d.hidden_src = hid;
            d.position = it.position;
            const Frame& next = *it.next;
            const Frame& prev = *it.prev;
            d.semantic = (next.ids[0] >= g.semantic_start_token && next.ids[0] <= g.semantic_end_token) ? 1 : 0;
            if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
                prev.ids[0] <= g.semantic_end_token) {
                for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
                    const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) sh.V - 1);
                    d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * sh.V + code);
                }
            }
            const int c0 = (int) std::clamp(next.ids[1], (int64_t) 0, (int64_t) sh.V - 1);
            for (size_t i2 = 0; i2 < w.shared.size(); ++i2) d.code[i2] = c0;
            for (int j = 0; j < g.codebook_layers; ++j)
                d.code[w.shared.size() + (size_t) j] =
                    (int) std::clamp(next.ids[(size_t) (1 + j)], (int64_t) 0, (int64_t) sh.V - 1);
            d.cache_base = I.d_cache;
            d.cap = I.cap;
        }
        auto launch = [&]() -> bool {
            TCK(cudaMemcpyAsync(bc.pdyn, bc.pdyn_h, (size_t) n * sizeof(StepDyn), cudaMemcpyHostToDevice, st));
            k_copy_in<<<n, 256, 0, st>>>(bc.pdyn, bc.hidden_in, sh.D);
            k_unseen_rows<<<n, 256, 0, st>>>(sh.dev(w.codebook_embeddings), bc.pdyn, sh.D, bc.unseen);
            Impl::LayerIO io{};
            io.n_tok = n;
            io.d_dyn = bc.pdyn;
            io.smem_cap = max_cap;
            io.hidden_in = bc.hidden_in;
            io.hidden_out = bc.state_a;
            io.unseen = bc.unseen;
            io.cat = bc.cat;
            io.mixed = bc.mixed;
            io.xn = bc.xn;
            io.qkv = bc.qkv;
            io.attn = bc.attn;
            io.attn_in = bc.attn_in;
            io.h = bc.h;
            io.fn = bc.fn;
            io.g = bc.g;
            io.u = bc.u;
            io.gu = bc.gu;
            io.mid = bc.mid;
            int li = 0;
            for (size_t i = 0; i < w.shared.size(); ++i, ++li) {
                if (!I0.run_layer(w, w.shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, st, err)) return false;
                std::swap(io.hidden_in, io.hidden_out);
            }
            for (int j = 0; j < g.codebook_layers; ++j, ++li) {
                if (!I0.run_layer(w, w.residual[(size_t) j], li, io, 0, nullptr, 0, 0, st, err)) return false;
                std::swap(io.hidden_in, io.hidden_out);
            }
            TCK(cudaGetLastError());
            return true;
        };
        if (!bc.graph_off) {
            if (bc.pgexec[n] && bc.pgexec_cap[n] < max_cap) {
                cudaGraphExecDestroy(bc.pgexec[n]);
                bc.pgexec[n] = nullptr;
                bc.pgexec_cap[n] = 0;
            }
            if (!bc.pgexec[n]) {
                const cudaError_t be = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (be != cudaSuccess) {
                    bc.graph_off = true;
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "[tower] prefill graph begin failed (%s); direct launches\n",
                                 cudaGetErrorString(be));
                } else {
                    const bool okf = launch();
                    cudaGraph_t graph = nullptr;
                    const cudaError_t ee = cudaStreamEndCapture(st, &graph);
                    if (!okf || ee != cudaSuccess || !graph) {
                        if (graph) cudaGraphDestroy(graph);
                        bc.graph_off = true;
                        const cudaError_t ce = cudaPeekAtLastError();
                        std::fprintf(stderr, "[tower] prefill graph capture failed (%s); direct launches\n",
                                     cudaGetErrorString(ee != cudaSuccess ? ee : ce));
                        (void) cudaGetLastError();
                        if (!okf) return false;
                    } else {
                        const cudaError_t ie = cudaGraphInstantiate(&bc.pgexec[n], graph, 0);
                        (void) cudaGraphDestroy(graph);
                        if (ie != cudaSuccess || !bc.pgexec[n]) {
                            bc.pgexec[n] = nullptr;
                            bc.graph_off = true;
                            std::fprintf(stderr, "[tower] prefill graph instantiate failed (%s); direct launches\n",
                                         cudaGetErrorString(ie));
                            (void) cudaGetLastError();
                        } else {
                            bc.pgexec_cap[n] = max_cap;
                        }
                    }
                }
            }
        }
        if (bc.pgexec[n]) TCK(cudaGraphLaunch(bc.pgexec[n], st));
        else if (!launch()) return false;
        if (off + n < n_all) TCK(cudaStreamSynchronize(st));   // next chunk overwrites pdyn_h
    }
    return true;
}

bool TowerCuda::mix_backbone(const float* text_d, const int64_t* ids, float* out_d, std::string& err) {
    if (!ready_ || !impl_ || !text_d || !ids || !out_d) {
        err = "tower_cuda: mix_backbone needs the device tower";
        return false;
    }
    const AudioGeometry& g = geo_;
    Impl& I = *impl_;
    RowList rows;
    const bool semantic = ids[0] >= g.semantic_start_token && ids[0] <= g.semantic_end_token;
    if (semantic && g.vq_backbone_codebooks > 0) {
        for (int c = 1; c < 1 + g.vq_backbone_codebooks && rows.n < 32; ++c) {
            const int64_t code = std::clamp(ids[1 + c], (int64_t) 0, (int64_t) I.s->V - 1);
            rows.row[rows.n++] = (int32_t) ((int64_t) c * I.s->V + code);
        }
    }
    const float scale = rows.n > 0 ? 1.0f / std::sqrt((float) (1 + rows.n)) : 1.0f;
    const uint16_t* table = rows.n > 0 ? I.dev(w_->codebook_embeddings) : nullptr;
    k_mix_backbone<<<1, 256, 0, I.stream>>>(text_d, table, rows, I.s->D, scale, out_d);
    TCK(cudaGetLastError());
    TCK(cudaStreamSynchronize(I.stream));
    return true;
}

}  // namespace basalt::models::fishdrama3
