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

// Per-frame dynamic inputs, uploaded once to device memory before a captured frame graph runs.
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
};

bool copy_hidden_in(float* dst, const float* src, int D, cudaStream_t stream, std::string& err) {
    cudaPointerAttributes attr{};
    const cudaError_t pe = cudaPointerGetAttributes(&attr, src);
    const bool on_device = pe == cudaSuccess && attr.type == cudaMemoryTypeDevice;
    if (pe != cudaSuccess) (void) cudaGetLastError();
    const cudaMemcpyKind kind = on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    const cudaError_t e = cudaMemcpyAsync(dst, src, (size_t) D * sizeof(float), kind, stream);
    if (e != cudaSuccess) {
        err = std::string("tower_cuda hidden copy: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

#define TCK(x)                                                                                     \
    do {                                                                                           \
        const cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                                   \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

__device__ __forceinline__ float bf_to_f32(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// h = one row's hidden vector; e = (embed table row `code` / `*d_code`) + (unseen ? unseen : 0);
// out = [zero_centered_rms(e, enorm) | zero_centered_rms(h, hnorm)].
__global__ void k_mix_norm(const float* hidden, const uint16_t* embed_table, const int* d_code, int allow_unseen, int V,
                           const float* unseen, const StepDyn* dyn, int li, const uint16_t* enorm,
                           const uint16_t* hnorm, float* out, int D, float eps) {
    __shared__ double se[256], sh[256];
    const int tid = threadIdx.x;
    const uint16_t* embed = nullptr;
    if (embed_table && dyn->semantic) {
        int c = d_code ? *d_code : dyn->code[li];
        if (c < 0) c = 0;
        if (c >= V) c = V - 1;
        embed = embed_table + (size_t) c * D;
    }
    const float* uns = (allow_unseen && dyn->rows_n > 0) ? unseen : nullptr;
    double ae = 0, ah = 0;
    for (int i = tid; i < D; i += blockDim.x) {
        float e = embed ? bf_to_f32(embed[i]) : 0.f;
        if (uns) e += uns[i];
        const float h = hidden[i];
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
        const float h = hidden[i];
        out[i] = e * scale_e * (1.0f + bf_to_f32(enorm[i]));
        out[D + i] = h * scale_h * (1.0f + bf_to_f32(hnorm[i]));
    }
}

// One residual codebook: same top-k/top-p chain as host `sample_logits`, with the host's next uniform.
__device__ bool sample_before(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}

__global__ void k_sample_residual(const float* logits, int n, const StepDyn* dyn, const double* uni, int* code) {
    __shared__ float score[1024];
    __shared__ int idx[1024];
    __shared__ double p[1024];
    __shared__ float red_s[1024];
    __shared__ int red_i[1024];
    __shared__ double z_sum;
    __shared__ int bad;
    const int tid = threadIdx.x;
    if (tid == 0) bad = (n < 1 || n > 1024) ? 1 : 0;
    __syncthreads();
    if (bad) {
        if (tid == 0) *code = -1;
        return;
    }
    float temperature = dyn->temperature;
    int top_k = dyn->top_k;
    float top_p = dyn->top_p;
    temperature = fmaxf(temperature, 1e-5f);
    top_k = top_k < 1 ? 1 : top_k;
    if (top_p < 1e-6f) top_p = 1e-6f;
    if (top_p > 1.0f) top_p = 1.0f;
    const float v = tid < n ? logits[tid] : 0.f;
    if (tid < n && !isfinite(v)) atomicExch(&bad, 1);
    score[tid] = tid < n ? v / temperature : -3.402823e38f;
    idx[tid] = tid;
    __syncthreads();
    if (bad) {
        if (tid == 0) *code = -1;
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
        if (tid == 0) *code = red_i[0];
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
    const double target = *uni * kept_sum;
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
    *code = idx[chosen];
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
    const int tid = threadIdx.x;
    double a = 0;
    for (int i = tid; i < D; i += blockDim.x) a += (double) x[i] * (double) x[i];
    ss[tid] = a;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) ss[tid] += ss[tid + s];
        __syncthreads();
    }
    const float scale = (float) (1.0 / sqrt(ss[0] / (double) D + (double) eps));
    for (int i = tid; i < D; i += blockDim.x) y[i] = x[i] * scale * (1.0f + bf_to_f32(w[i]));
}

// out = zero_centered_rms(x + delta, w); residual_out (optional) = x + delta.
__global__ void k_residual_rms(const float* x, const float* delta, const uint16_t* w, float* residual_out, float* out,
                               int D, float eps) {
    __shared__ double ss[256];
    const int tid = threadIdx.x;
    double a = 0;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = x[i] + delta[i];
        if (residual_out) residual_out[i] = v;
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
        const float v = x[i] + delta[i];
        out[i] = v * scale * (1.0f + bf_to_f32(w[i]));
    }
}

__global__ void k_unseen_rows(const uint16_t* table, const StepDyn* dyn, int D, float* out) {
    const int n = dyn->rows_n;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < n; ++j) s += bf_to_f32(table[(size_t) dyn->row_idx[j] * D + i]);
        out[i] = s;
    }
}

// dyn->hidden_src -> dst (one row of the backbone hidden state)
__global__ void k_copy_in(const StepDyn* dyn, float* dst, int n) {
    const float* src = dyn->hidden_src;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_silu_mul(const float* g, const float* u, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    y[i] = (a / (1.0f + expf(-a))) * u[i];
}

// Per-head zero-centered RMSNorm + interleaved partial RoPE for Q and K; K heads also write the cache row.
__global__ void k_qk_norm_rope(float* qkv, const uint16_t* q_norm, const uint16_t* k_norm, int n_head, int n_kv,
                               int H, int rotary_dim, int q_w, int kv_w, const StepDyn* dyn, float rope_base, float eps,
                               float* cache_k) {
    const int position = dyn->position;
    float* cache_k_row = cache_k + (size_t) position * kv_w;
    __shared__ double ss[256];
    const int hi = blockIdx.x;
    const bool is_k = hi >= n_head;
    const int h = is_k ? hi - n_head : hi;
    if (h >= (is_k ? n_kv : n_head)) return;
    float* vec = is_k ? qkv + 2 * q_w + h * H : qkv + h * H;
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

__global__ void k_copy_v(const float* src, float* cache_v, const StepDyn* dyn, int kv_w) {
    float* dst = cache_v + (size_t) dyn->position * kv_w;
    for (int i = threadIdx.x; i < kv_w; i += blockDim.x) dst[i] = src[i];
}

// Gated GQA attention for one query position. One block per head; warps split the context
// positions, scores live in dynamic shared memory (end floats).
__global__ void k_attn_gated(const float* qkv, const float* cache_k, const float* cache_v, const StepDyn* dyn,
                             int n_head, int n_kv, int H, int kv_w, float scale, float* out) {
    extern __shared__ float scores[];
    const int position = dyn->position;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nthreads >> 5;
    const int q_w = n_head * H;
    const int groups = n_head / n_kv;
    const int kv_h = h / groups;
    const int steps = (H + 31) / 32;
    const int end = position + 1;
    const float* q = qkv + h * H;
    const float* gate = qkv + q_w + h * H;
    __shared__ float red[32];
    float qreg[8];
    for (int j = 0; j < steps; ++j) qreg[j] = q[lane + 32 * j];

    // scores: warps stride over the context positions
    const float* kbase = cache_k + (size_t) kv_h * H;
    for (int t = warp; t < end; t += nwarps) {
        const float* krow = kbase + (size_t) t * kv_w;
        float sum = 0.f;
        for (int j = 0; j < steps; ++j) {
            const int d = lane + 32 * j;
            sum += qreg[j] * krow[d];
        }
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

    // values: one thread per output dim (H == nthreads)
    for (int d = tid; d < H; d += nthreads) {
        float a = 0.f;
        const float* vcol = cache_v + (size_t) kv_h * H + d;
        for (int t = 0; t < end; ++t) a += scores[t] * vcol[(size_t) t * kv_w];
        const float sig = 1.0f / (1.0f + expf(-gate[d]));
        out[h * H + d] = a * sig;
    }
}

}  // namespace

struct TowerCuda::Shared {
    const TowerWeights* w = nullptr;
    const uint8_t* host_blob = nullptr;
    uint8_t* d_blob = nullptr;
    int layers = 0;
    int D = 0, I = 0, H = 0, V = 0, q_w = 0, kv_w = 0, qkv_w = 0;

    ~Shared() {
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
    float *d_gu = nullptr, *d_mid = nullptr, *d_head = nullptr;
    double* d_uni = nullptr;
    int* d_codes = nullptr;
    int* h_codes = nullptr;                 // pinned host buffer for the async D2H of the residual codes
    StepDyn* dyn_h = nullptr;               // pinned host staging for StepDyn (fixed address -> capturable memcpy)
    StepDyn* d_dyn = nullptr;               // device copy read by the tower kernels
    double* h_uni = nullptr;                // pinned host staging for the residual uniforms
    cudaGraphExec_t gexec = nullptr;        // captured per-frame tower graph (decode path)
    bool graph_off = false;                 // capture unsupported: fall back to direct launches
    std::vector<float> head_host;
    cudaStream_t stream = nullptr;

    ~Impl() {
        if (gexec) cudaGraphExecDestroy(gexec);
        if (stream) cudaStreamDestroy(stream);
        if (d_cache) cudaFree(d_cache);
        if (d_scratch) cudaFree(d_scratch);
        if (d_uni) cudaFree(d_uni);
        if (d_codes) cudaFree(d_codes);
        if (h_codes) cudaFreeHost(h_codes);
        if (d_dyn) cudaFree(d_dyn);
        if (dyn_h) cudaFreeHost(dyn_h);
        if (h_uni) cudaFreeHost(h_uni);
    }

    const uint16_t* dev(const Bf16Mat& m) const { return s->dev(m); }

    // Per-slot scratch and stream over shared weights.
    bool init(std::shared_ptr<Shared> shared, std::string& err) {
        s = std::move(shared);
        const int D = s->D, I = s->I, V = s->V, q_w = s->q_w, qkv_w = s->qkv_w;
        const size_t exact = (size_t) 12 * D + qkv_w + q_w + (size_t) 3 * I + V;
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
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: cannot create stream";
            return false;
        }
        return true;
    }

    bool run_layer(const TowerWeights& tw, const TowerLayerWeights& L, int layer_idx,
                   const float* hidden_in, float* hidden_out, int allow_unseen,
                   std::string& err, const int* d_code = nullptr) {
        const AudioGeometry& g = tw.geo;
        const int D = s->D, I = s->I, H = s->H, V = s->V, q_w = s->q_w, kv_w = s->kv_w, qkv_w = s->qkv_w;
        k_mix_norm<<<1, 256, 0, stream>>>(hidden_in, dev(L.embed), d_code, allow_unseen, V, d_unseen, d_dyn, layer_idx,
                                          dev(L.enorm), dev(L.hnorm), d_cat, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf(d_cat, dev(L.eh_proj), d_mixed, 2 * D, D, stream);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda eh_proj: ") + e.what();
            return false;
        }
        k_zero_centered_rms<<<1, 256, 0, stream>>>(d_mixed, dev(L.attn_norm), d_xn, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf(d_xn, dev(L.wqkv), d_qkv, D, qkv_w, stream);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda wqkv: ") + e.what();
            return false;
        }
        float* cache_k = d_cache + (size_t) (layer_idx * 2) * (size_t) cap * kv_w;
        float* cache_v = cache_k + (size_t) cap * kv_w;
        k_qk_norm_rope<<<g.n_head + g.n_local_heads, 256, 0, stream>>>(d_qkv, dev(L.q_norm), dev(L.k_norm), g.n_head,
                                                           g.n_local_heads, H, (int) std::lround((double) H * g.rotary_percent),
                                                           q_w, kv_w, d_dyn, g.rope_base, g.norm_eps, cache_k);
        k_copy_v<<<1, 256, 0, stream>>>(d_qkv + 2 * q_w + kv_w, cache_v, d_dyn, kv_w);
        const float scale = 1.0f / std::sqrt((float) H);
        k_attn_gated<<<g.n_head, 256, (size_t) (cap + 1) * sizeof(float), stream>>>(d_qkv, cache_k, cache_v, d_dyn,
                                                                              g.n_head, g.n_local_heads, H, kv_w, scale,
                                                                              d_attn);
        try {
            kernels::bf16_gemv_fp32_mmvf(d_attn, dev(L.wo), d_attn_in, q_w, D, stream);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda wo: ") + e.what();
            return false;
        }
        k_residual_rms<<<1, 256, 0, stream>>>(d_mixed, d_attn_in, dev(L.ffn_norm), d_h, d_fn, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_pair(d_fn, D, dev(L.w1), d_g, I, I, dev(L.w3), d_u, I, I, D, 1, stream);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda w1/w3: ") + e.what();
            return false;
        }
        k_silu_mul<<<(I + 255) / 256, 256, 0, stream>>>(d_g, d_u, d_gu, I);
        try {
            kernels::bf16_gemv_fp32_mmvf(d_gu, dev(L.w2), d_mid, I, D, stream);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda w2: ") + e.what();
            return false;
        }
        k_residual_rms<<<1, 256, 0, stream>>>(d_h, d_mid, dev(L.final_norm), nullptr, hidden_out, D, g.norm_eps);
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
        const size_t bytes = (size_t) shared_->layers * 2 * (size_t) max_seq_len * (size_t) shared_->kv_w * sizeof(float);
        if (cudaMalloc((void**) &impl_->d_cache, bytes) != cudaSuccess) {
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
    StepDyn& d = *I.dyn_h;
    d.hidden_src = hidden_d;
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
    TCK(cudaMemcpyAsync(I.d_dyn, I.dyn_h, sizeof(StepDyn), cudaMemcpyHostToDevice, stream));
    k_copy_in<<<1, 256, 0, stream>>>(I.d_dyn, I.d_hidden_in, I.s->D);
    k_unseen_rows<<<1, 256, 0, stream>>>(I.dev(w_->codebook_embeddings), I.d_dyn, I.s->D, I.d_unseen);
    const float* hidden_in = I.d_hidden_in;
    float* hidden_out = I.d_state_a;
    int li = 0;
    for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
        if (!I.run_layer(*w_, w_->shared[i], li, hidden_in, hidden_out, i == 0 ? 1 : 0, err)) return false;
        hidden_in = hidden_out;
        hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
    }
    for (int j = 0; j < g.codebook_layers; ++j, ++li) {
        if (!I.run_layer(*w_, w_->residual[(size_t) j], li, hidden_in, hidden_out, 0, err)) return false;
        hidden_in = hidden_out;
        hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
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
    d.hidden_src = hidden_d;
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
        const float* hidden_in = I.d_hidden_in;
        float* hidden_out = I.d_state_a;
        int li = 0;
        for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
            if (!I.run_layer(*w_, w_->shared[i], li, hidden_in, hidden_out, i == 0 ? 1 : 0, err)) return false;
            hidden_in = hidden_out;
            hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
        }
        TCK(cudaMemcpyAsync(I.d_uni, I.h_uni, (size_t) g.codebook_layers * sizeof(double), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < g.codebook_layers; ++j, ++li) {
            const int* d_code = j == 0 ? nullptr : I.d_codes + (j - 1);
            if (!I.run_layer(*w_, w_->residual[(size_t) j], li, hidden_in, hidden_out, 0, err, d_code)) return false;
            hidden_in = hidden_out;
            hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
            try {
                kernels::bf16_gemv_fp32_mmvf(hidden_in, I.dev(w_->heads[(size_t) j]), I.d_head, I.s->D, I.s->V, stream);
            } catch (const std::exception& e) {
                err = std::string("tower_cuda head: ") + e.what();
                return false;
            }
            k_sample_residual<<<1, 1024, 0, stream>>>(I.d_head, legal, I.d_dyn, I.d_uni + j, I.d_codes + j);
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
