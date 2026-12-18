// src/models/fishdrama3/tower_cuda.cu - Fish Drama 3 audio-codebook tower on CUDA.
#include "basalt/models/fishdrama3/tower_cuda.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::models::fishdrama3 {
namespace {

using kernels::f32_from_bf16;

struct RowList {
    int n = 0;
    int32_t row[32];
};

#define TCK(x)                                                                                     \
    do {                                                                                           \
        const cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                                   \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

__device__ __forceinline__ float bf_to_f32(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// h = one row's hidden vector; e = (embed ? embed[code] : 0) + (unseen ? unseen : 0);
// out = [zero_centered_rms(e, enorm) | zero_centered_rms(h, hnorm)].
__global__ void k_mix_norm(const float* hidden, const uint16_t* embed, const float* unseen, const uint16_t* enorm,
                           const uint16_t* hnorm, float* out, int D, float eps) {
    __shared__ double se[256], sh[256];
    const int tid = threadIdx.x;
    double ae = 0, ah = 0;
    for (int i = tid; i < D; i += blockDim.x) {
        float e = embed ? bf_to_f32(embed[i]) : 0.f;
        if (unseen) e += unseen[i];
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
        if (unseen) e += unseen[i];
        const float h = hidden[i];
        out[i] = e * scale_e * (1.0f + bf_to_f32(enorm[i]));
        out[D + i] = h * scale_h * (1.0f + bf_to_f32(hnorm[i]));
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

__global__ void k_unseen_rows(const uint16_t* table, RowList rows, int D, float* out) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < rows.n; ++j) s += bf_to_f32(table[(size_t) rows.row[j] * D + i]);
        out[i] = s;
    }
}

__global__ void k_silu_mul(const float* g, const float* u, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    y[i] = (a / (1.0f + expf(-a))) * u[i];
}

// Per-head zero-centered RMSNorm + interleaved partial RoPE for Q and K; K heads also write the cache row.
__global__ void k_qk_norm_rope(float* qkv, const uint16_t* q_norm, const uint16_t* k_norm, int n_head, int n_kv,
                               int H, int rotary_dim, int q_w, int kv_w, int position, float rope_base, float eps,
                               float* cache_k_row) {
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

__global__ void k_copy_v(const float* src, float* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// Gated GQA attention for one query position. One warp per head; scores in dynamic shared memory
// (end floats) so the softmax order matches the host reference.
__global__ void k_attn_gated(const float* qkv, const float* cache_k, const float* cache_v, int position, int n_head,
                             int n_kv, int H, int kv_w, float scale, float* out) {
    extern __shared__ float scores[];
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int q_w = n_head * H;
    const int groups = n_head / n_kv;
    const int kv_h = h / groups;
    const int steps = (H + 31) / 32;
    const int end = position + 1;
    const float* q = qkv + h * H;
    const float* gate = qkv + q_w + h * H;
    __shared__ double lane_dot[32];
    float qreg[8];
    for (int j = 0; j < steps; ++j) qreg[j] = q[lane + 32 * j];
    for (int t = 0; t < end; ++t) {
        const float* krow = cache_k + (size_t) t * kv_w + kv_h * H;
        double sum = 0;
        for (int j = 0; j < steps; ++j) {
            const int d = lane + 32 * j;
            sum += (double) qreg[j] * (double) krow[d];
        }
        lane_dot[lane] = sum;
        __syncwarp();
        if (lane == 0) {
            double dot = 0;
            for (int l = 0; l < 32; ++l) dot += lane_dot[l];
            scores[t] = (float) (dot * (double) scale);
        }
        __syncwarp();
    }
    if (lane == 0) {
        float m = scores[0];
        for (int t = 1; t < end; ++t) m = fmaxf(m, scores[t]);
        double z = 0;
        for (int t = 0; t < end; ++t) {
            scores[t] = expf(scores[t] - m);
            z += scores[t];
        }
        const float inv = (float) (1.0 / z);
        for (int t = 0; t < end; ++t) scores[t] *= inv;
    }
    __syncwarp();
    for (int j = 0; j < steps; ++j) {
        const int d = lane + 32 * j;
        float a = 0.f;
        for (int t = 0; t < end; ++t) {
            const float* vrow = cache_v + (size_t) t * kv_w + kv_h * H;
            a += scores[t] * vrow[d];
        }
        const float sig = 1.0f / (1.0f + expf(-gate[d]));
        out[h * H + d] = a * sig;
    }
}

}  // namespace

struct TowerCuda::Impl {
    const TowerWeights* w = nullptr;
    const uint8_t* host_blob = nullptr;
    uint8_t* d_blob = nullptr;
    float* d_cache = nullptr;
    float* d_scratch = nullptr;
    int cap = 0;
    int layers = 0;
    int D = 0, I = 0, H = 0, V = 0, q_w = 0, kv_w = 0, qkv_w = 0;
    float *d_hidden_in = nullptr, *d_state_a = nullptr, *d_state_b = nullptr, *d_unseen = nullptr;
    float *d_cat = nullptr, *d_mixed = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_attn = nullptr;
    float *d_attn_in = nullptr, *d_h = nullptr, *d_fn = nullptr, *d_g = nullptr, *d_u = nullptr;
    float *d_gu = nullptr, *d_mid = nullptr, *d_head = nullptr;
    std::vector<float> head_host;
    cudaStream_t stream = nullptr;

    ~Impl() {
        if (stream) cudaStreamDestroy(stream);
        if (d_blob) cudaFree(d_blob);
        if (d_cache) cudaFree(d_cache);
        if (d_scratch) cudaFree(d_scratch);
    }

    const uint16_t* dev(const Bf16Mat& m) const {
        const size_t off = (size_t) (reinterpret_cast<const uint8_t*>(m.data) - host_blob);
        return reinterpret_cast<const uint16_t*>(d_blob + off);
    }

    bool run_layer(const TowerWeights& tw, const TowerLayerWeights& L, int layer_idx, int position,
                   const float* hidden_in, float* hidden_out, bool semantic, int code, const float* unseen,
                   std::string& err) {
        const AudioGeometry& g = tw.geo;
        const uint16_t* embed = semantic ? dev(L.embed) + (size_t) std::clamp(code, 0, V - 1) * D : nullptr;
        k_mix_norm<<<1, 256, 0, stream>>>(hidden_in, embed, unseen, dev(L.enorm), dev(L.hnorm), d_cat, D, g.norm_eps);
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
        float* krow = cache_k + (size_t) position * kv_w;
        float* vrow = cache_v + (size_t) position * kv_w;
        k_qk_norm_rope<<<g.n_head + g.n_local_heads, 256, 0, stream>>>(d_qkv, dev(L.q_norm), dev(L.k_norm), g.n_head,
                                                           g.n_local_heads, H, (int) std::lround((double) H * g.rotary_percent),
                                                           q_w, kv_w, position, g.rope_base, g.norm_eps, krow);
        k_copy_v<<<1, 256, 0, stream>>>(d_qkv + 2 * q_w + kv_w, vrow, kv_w);
        const float scale = 1.0f / std::sqrt((float) H);
        k_attn_gated<<<g.n_head, 32, (size_t) (position + 1) * sizeof(float), stream>>>(d_qkv, cache_k, cache_v, position,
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
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        (void) cudaGetLastError();
        return true;   // host fallback
    }
    auto impl = std::make_unique<Impl>();
    impl->w = &w;
    impl->host_blob = w.blob.data();
    const AudioGeometry& g = w.geo;
    impl->D = g.dim;
    impl->I = g.intermediate_size;
    impl->H = g.head_dim;
    impl->V = g.codebook_vocab;
    impl->q_w = g.n_head * g.head_dim;
    impl->kv_w = g.n_local_heads * g.head_dim;
    impl->qkv_w = 2 * impl->q_w + 2 * impl->kv_w;
    impl->layers = (int) (w.shared.size() + w.residual.size());
    if (impl->H > 256 || g.head_dim <= 0 || g.n_head <= 0 || g.n_local_heads <= 0 ||
        g.n_head % g.n_local_heads != 0) {
        err = "tower_cuda: unsupported tower head geometry";
        return false;
    }
    if (w.blob.empty() || w.blob.size() > (size_t) 4 * 1024 * 1024 * 1024) {
        err = "tower_cuda: bad weight blob";
        return false;
    }
    if (cudaMalloc((void**) &impl->d_blob, w.blob.size()) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "tower_cuda: out of device memory for tower weights";
        return false;
    }
    if (cudaMemcpy(impl->d_blob, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("tower_cuda upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int D = impl->D, I = impl->I, V = impl->V, q_w = impl->q_w, qkv_w = impl->qkv_w;
    // hidden_in, state_a, state_b, unseen, cat(2D), mixed, xn, attn_in, h, fn, mid = 12 * D;
    // plus qkv, attn, g, u, gu (3 * I), head.
    const size_t exact = (size_t) 12 * D + qkv_w + q_w + (size_t) 3 * I + V;
    if (cudaMalloc((void**) &impl->d_scratch, exact * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "tower_cuda: out of device memory for scratch";
        return false;
    }
    size_t at = 0;
    auto alloc = [&](size_t cnt) -> float* {
        float* p = impl->d_scratch + at;
        at += cnt;
        return p;
    };
    impl->d_hidden_in = alloc(D);
    impl->d_state_a = alloc(D);
    impl->d_state_b = alloc(D);
    impl->d_unseen = alloc(D);
    impl->d_cat = alloc(2 * D);
    impl->d_mixed = alloc(D);
    impl->d_xn = alloc(D);
    impl->d_qkv = alloc(qkv_w);
    impl->d_attn = alloc(q_w);
    impl->d_attn_in = alloc(D);
    impl->d_h = alloc(D);
    impl->d_fn = alloc(D);
    impl->d_g = alloc(I);
    impl->d_u = alloc(I);
    impl->d_gu = alloc(I);
    impl->d_mid = alloc(D);
    impl->d_head = alloc(V);
    impl->head_host.assign((size_t) V, 0.f);
    (void) cudaFuncSetAttribute(k_attn_gated, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    (void) cudaGetLastError();
    if (cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "tower_cuda: cannot create stream";
        return false;
    }
    impl_ = std::move(impl);
    ready_ = true;
    return true;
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
        if (impl_->d_cache) {
            cudaFree(impl_->d_cache);
            impl_->d_cache = nullptr;
            impl_->cap = 0;
        }
        const size_t bytes = (size_t) impl_->layers * 2 * (size_t) max_seq_len * (size_t) impl_->kv_w * sizeof(float);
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

bool TowerCuda::decode_step(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                            const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                            std::string& err) {
    if (!ready_)
        return cpu_.decode_step(logits, vocab, hidden_d, position, prev, sampling, history, n_history, out, err);
    return decode_step_gpu(logits, vocab, hidden_d, position, prev, sampling, history, n_history, out, err);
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
    TCK(cudaMemcpyAsync(I.d_hidden_in, hidden_d, (size_t) I.D * sizeof(float), cudaMemcpyHostToDevice, stream));
    RowList rows;
    if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
        prev.ids[0] <= g.semantic_end_token) {
        for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && rows.n < 32; ++k) {
            const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) I.V - 1);
            rows.row[rows.n++] = (int32_t) ((int64_t) k * I.V + code);
        }
    }
    if (rows.n > 0) {
        const uint16_t* cb = I.dev(w_->codebook_embeddings);
        k_unseen_rows<<<1, 256, 0, stream>>>(cb, rows, I.D, I.d_unseen);
    }
    const bool semantic = next.ids[0] >= g.semantic_start_token && next.ids[0] <= g.semantic_end_token;
    const int c0 = (int) std::clamp(next.ids[1], (int64_t) 0, (int64_t) I.V - 1);
    const float* hidden_in = I.d_hidden_in;
    float* hidden_out = I.d_state_a;
    int li = 0;
    for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
        if (!I.run_layer(*w_, w_->shared[i], li, position, hidden_in, hidden_out, semantic, c0,
                         i == 0 && rows.n > 0 ? I.d_unseen : nullptr, err))
            return false;
        hidden_in = hidden_out;
        hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
    }
    for (int j = 0; j < g.codebook_layers; ++j, ++li) {
        const int code = (int) std::clamp(next.ids[(size_t) (1 + j)], (int64_t) 0, (int64_t) I.V - 1);
        if (!I.run_layer(*w_, w_->residual[(size_t) j], li, position, hidden_in, hidden_out, semantic, code, nullptr,
                         err))
            return false;
        hidden_in = hidden_out;
        hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
    }
    TCK(cudaGetLastError());
    return true;
}

bool TowerCuda::decode_step_gpu(const float* logits, int64_t vocab, const float* hidden_d, int position,
                                const Frame& prev, const SamplingParams& sampling, const int64_t* history,
                                int n_history, Frame& out, std::string& err) {
    if (!impl_ || position < 0 || position >= impl_->cap) {
        err = "tower_cuda: position out of range";
        return false;
    }
    const AudioGeometry& g = geo_;
    Impl& I = *impl_;
    const cudaStream_t stream = I.stream;
    int64_t main_id = 0;
    if (!sample_tower_main(logits, vocab, g, sampling, rng_, history, n_history, main_id, err)) return false;
    out.ids.assign((size_t) (1 + g.num_codebooks), 0);
    out.ids[0] = main_id;
    const bool semantic = main_id >= g.semantic_start_token && main_id <= g.semantic_end_token;
    const int c0 = semantic ? (int) std::clamp(main_id - g.semantic_start_token, (int64_t) 0, (int64_t) I.V - 1) : 0;
    out.ids[1] = c0;

    TCK(cudaMemcpyAsync(I.d_hidden_in, hidden_d, (size_t) I.D * sizeof(float), cudaMemcpyHostToDevice, stream));
    RowList rows;
    if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
        prev.ids[0] <= g.semantic_end_token) {
        for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && rows.n < 32; ++k) {
            const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) I.V - 1);
            rows.row[rows.n++] = (int32_t) ((int64_t) k * I.V + code);
        }
    }
    if (rows.n > 0) {
        const uint16_t* cb = I.dev(w_->codebook_embeddings);
        k_unseen_rows<<<1, 256, 0, stream>>>(cb, rows, I.D, I.d_unseen);
    }

    const float* hidden_in = I.d_hidden_in;
    float* hidden_out = I.d_state_a;
    int li = 0;
    for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
        if (!I.run_layer(*w_, w_->shared[i], li, position, hidden_in, hidden_out, semantic, c0,
                         i == 0 && rows.n > 0 ? I.d_unseen : nullptr, err))
            return false;
        hidden_in = hidden_out;
        hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
    }
    int prev_code = c0;
    const int legal = std::min(g.residual_codebook, I.V);
    for (int j = 0; j < g.codebook_layers; ++j, ++li) {
        if (!I.run_layer(*w_, w_->residual[(size_t) j], li, position, hidden_in, hidden_out, semantic, prev_code,
                         nullptr, err))
            return false;
        hidden_in = hidden_out;
        hidden_out = hidden_out == I.d_state_a ? I.d_state_b : I.d_state_a;
        try {
            kernels::bf16_gemv_fp32_mmvf(hidden_in, I.dev(w_->heads[(size_t) j]), I.d_head, I.D, I.V, stream);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda head: ") + e.what();
            return false;
        }
        TCK(cudaMemcpyAsync(I.head_host.data(), I.d_head, (size_t) I.V * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TCK(cudaStreamSynchronize(stream));
        int code = 0;
        if (!sample_tower_residual(I.head_host.data(), legal, sampling, rng_, code, err)) return false;
        out.ids[(size_t) (2 + j)] = code;
        prev_code = code;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
