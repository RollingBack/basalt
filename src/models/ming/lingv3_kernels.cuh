// src/models/ming/lingv3_kernels.cuh - LingV3-tts (Ming-3.0-tts-tiny) CUDA kernels, weight structs and the
// torch CPU MT19937 normal stream.
#pragma once

#include <vector>

namespace basalt::models::ming {

constexpr int kLingH = 1536, kLingLayers = 24, kLingHeads = 16, kLingHeadDim = 128;
constexpr int kLingKvLora = 512, kLingQLora = 256, kLingQkRope = 64, kLingQkNope = 128, kLingVHead = 128;
constexpr int kLingProjection = kLingHeads * kLingHeadDim;               // 2048
constexpr int kLingKdaState = kLingHeads * kLingHeadDim * kLingHeadDim;  // 16*128*128
constexpr int kLingConvCache = kLingProjection * 4;                      // [C,4] per q/k/v
constexpr int kLingKdaStride = kLingKdaState + 3 * kLingConvCache;
constexpr int kLingMlaHeads = 6;

struct LingKdaW {
    const float *q_w = nullptr, *k_w = nullptr, *v_w = nullptr, *o_w = nullptr;
    const float *f_w = nullptr, *g_w = nullptr, *b_w = nullptr;
    const float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    const float *o_norm = nullptr, *A_log = nullptr, *dt_bias = nullptr;
};

struct LingMlaW {
    const float *q_a_w = nullptr, *q_a_norm = nullptr, *q_b_w = nullptr;
    const float *kv_a_w = nullptr, *kv_a_norm = nullptr, *kv_b_w = nullptr;
    const float *g_w = nullptr, *dense_w = nullptr;
};

struct LingExpertW {
    const float *gate_w = nullptr, *up_w = nullptr, *down_w = nullptr;
};

struct LingLayerW {
    bool mla = false, dense_mlp = false;
    const float *in_norm = nullptr, *post_norm = nullptr;
    LingKdaW kda;
    LingMlaW mla_w;
    const float *mlp_gate = nullptr, *mlp_up = nullptr, *mlp_down = nullptr;
    const float *moe_gate = nullptr;
    std::vector<float> moe_expert_bias;
    const float *shared_gate = nullptr, *shared_up = nullptr, *shared_down = nullptr;
    std::vector<LingExpertW> experts;
};

struct LingModelW {
    int H = kLingH, layers_n = kLingLayers, heads = kLingHeads, head_dim = kLingHeadDim;
    int n_experts = 128, top_k = 8, n_group = 8, topk_group = 4, moe_inter = 512, shared_inter = 512;
    int first_dense = 1, layer_group = 4;
    float routed_scale = 2.5f, lower_bound = -5.0f, eps = 1e-6f, rope_theta = 10000.0f;
    const float* embed = nullptr;
    const float* final_norm = nullptr;
    std::vector<LingLayerW> layers;
};

struct LingState {
    int max_seq = 0;
    Buf kda, mla_k, mla_v;
    bool ensure(int max_s, std::string& err) {
        max_seq = max_s;
        const size_t kda_bytes = (size_t) 18 * kLingKdaStride * 4;
        const size_t k_bytes = (size_t) kLingMlaHeads * max_s * 16 * 192 * 4;
        const size_t v_bytes = (size_t) kLingMlaHeads * max_s * 16 * 128 * 4;
        if (kda_bytes > kda.bytes) {
            if (!kda.ensure(kda_bytes, err)) return false;
        }
        if (k_bytes > mla_k.bytes && !mla_k.ensure(k_bytes, err)) return false;
        if (v_bytes > mla_v.bytes && !mla_v.ensure(v_bytes, err)) return false;
        return true;
    }
};

// torch.randn on the CPU: CPUGeneratorImpl's at::mt19937 + Box-Muller double pairs (digits<double> = 53),
// cast to float on return.
struct TorchCpuRng {
    uint32_t s[624];
    int left = 1;
    int next = 0;
    double cached = 0.0;
    bool has_cached = false;

    void seed(uint64_t sd) {
        s[0] = (uint32_t) (sd & 0xffffffffu);
        for (int j = 1; j < 624; ++j)
            s[j] = 1812433253u * (s[j - 1] ^ (s[j - 1] >> 30)) + (uint32_t) j;
        left = 1;
        next = 0;
        has_cached = false;
    }
    void twist() {
        left = 624;
        next = 0;
        for (int j = 0; j < 227; ++j) {
            const uint32_t y = (s[j] & 0x80000000u) | (s[j + 1] & 0x7fffffffu);
            s[j] = s[j + 397] ^ (y >> 1) ^ ((s[j + 1] & 1u) ? 0x9908b0dfu : 0u);
        }
        for (int j = 227; j < 623; ++j) {
            const uint32_t y = (s[j] & 0x80000000u) | (s[j + 1] & 0x7fffffffu);
            s[j] = s[j - 227] ^ (y >> 1) ^ ((s[j + 1] & 1u) ? 0x9908b0dfu : 0u);
        }
        const uint32_t y = (s[623] & 0x80000000u) | (s[0] & 0x7fffffffu);
        s[623] = s[396] ^ (y >> 1) ^ ((s[0] & 1u) ? 0x9908b0dfu : 0u);
    }
    uint32_t raw() {
        if (--left == 0) twist();
        uint32_t y = s[next++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        return y;
    }
    uint64_t raw64() {
        const uint64_t hi = raw();
        const uint64_t lo = raw();
        return (hi << 32) | lo;
    }
    double uniform() {
        return (double) (raw64() & ((1ull << 53) - 1)) / (double) (1ull << 53);
    }
    float normal() {
        if (has_cached) {
            has_cached = false;
            return (float) cached;
        }
        const double u1 = uniform();
        const double u2 = uniform();
        const double r = sqrt(-2.0 * log1p(-u2));
        const double theta = 2.0 * kPi * u1;
        cached = r * sin(theta);
        has_cached = true;
        return (float) (r * cos(theta));
    }
    float uniform_f32() {
        // at::uniform_real_distribution<float>: random() & ((1<<24)-1) / 2^24, rounded to float.
        return (float) ((double) (raw() & 0xffffffu) * (1.0 / 16777216.0));
    }
    // normal_fill_16: data[0..7] are u1, data[8..15] are u2; output cos in [0..7], sin in [8..15].
    static void normal_fill_16(float* data) {
        for (int j = 0; j < 8; ++j) {
            const double u1 = 1.0 - (double) data[j];
            const double u2 = (double) data[j + 8];
            const double radius = sqrt(-2.0 * log(u1));
            const double theta = 2.0 * kPi * u2;
            const float c = (float) (radius * cos(theta));
            const float s = (float) (radius * sin(theta));
            data[j] = c;
            data[j + 8] = s;
        }
    }
    void fill_normal(float* out, int n) {
        // torch normal_kernel CPU: contiguous float tensors of >= 16 values use the vectorized 16-block path.
        if (n < 16) {
            for (int i = 0; i < n; ++i) out[i] = normal();
            return;
        }
        for (int i = 0; i < n; ++i) out[i] = uniform_f32();
        for (int i = 0; i <= n - 16; i += 16) normal_fill_16(out + i);
        if (n % 16 != 0) {
            for (int i = 0; i < 16; ++i) out[n - 16 + i] = uniform_f32();
            normal_fill_16(out + n - 16);
        }
    }
};

__global__ void k_ling_bf16_round_inplace_f32(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = bf16_round_f(x[i]);
}

__global__ void k_ling_short_conv_f32(const float* x, const float* w, float* cache, float* y, int T, int C) {
    const int c = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = cache[c * 4 + 0], h1 = cache[c * 4 + 1], h2 = cache[c * 4 + 2], h3 = cache[c * 4 + 3];
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float xv = x[(size_t) t * C + c];
        h0 = h1; h1 = h2; h2 = h3; h3 = xv;
        const float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
        y[(size_t) t * C + c] = bf16_round_f(v / (1.f + expf(-v)));
    }
    cache[c * 4 + 0] = h0; cache[c * 4 + 1] = h1; cache[c * 4 + 2] = h2; cache[c * 4 + 3] = h3;
}

__global__ void k_ling_rmsnorm_bf16_f32(const float* x, const float* w, float* y, int rows, int dim, float eps) {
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
    for (int i = tid; i < dim; i += blockDim.x) {
        const float h = bf16_round_f(xr[i] * inv);
        yr[i] = bf16_round_f(w[i] * h);
    }
}

__global__ void k_ling_swiglu_bf16_f32(float* gate, const float* up, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float s = bf16_round_f(g / (1.f + expf(-g)));
        gate[i] = bf16_round_f(s * up[i]);
    }
}

__global__ void k_ling_kda_f32(const float* q, const float* k, const float* v, const float* fraw,
                               const float* gout, const float* beta_logits, const float* A_log,
                               const float* dt_bias, float* state, float* out, int T, int lower_bound) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127, one per V column (and one per K index in the shared loads)
    __shared__ float qs[128], ks[128], ds[128], nvs[128], redq[128], redk[128];
    float* S = state + (size_t) h * 128 * 128;
    const float asig = expf(A_log[h]);
    const float scale = rsqrtf(128.0f);
    for (int t = 0; t < T; ++t) {
        const size_t base = (size_t) t * 2048 + (size_t) h * 128;
        qs[tid] = q[base + tid];
        ks[tid] = k[base + tid];
        redq[tid] = qs[tid] * qs[tid];
        redk[tid] = ks[tid] * ks[tid];
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) { redq[tid] += redq[tid + s]; redk[tid] += redk[tid + s]; }
            __syncthreads();
        }
        const float lq = rsqrtf(redq[0] + 1e-6f);
        const float lk = rsqrtf(redk[0] + 1e-6f);
        qs[tid] = bf16_round_f(qs[tid] * lq);
        ks[tid] = bf16_round_f(ks[tid] * lk);
        const float inner = asig * (fraw[base + tid] + dt_bias[(size_t) h * 128 + tid]);
        const float gate = (float) lower_bound * (1.f / (1.f + expf(-inner)));
        ds[tid] = expf(gate);
        const float beta = 1.f / (1.f + expf(-beta_logits[(size_t) t * 16 + h]));
        __syncthreads();
        float pred = 0.f;
        for (int kk = 0; kk < 128; ++kk) {
            const size_t idx = (size_t) kk * 128 + tid;
            const float s = S[idx] * ds[kk];
            S[idx] = s;
            pred += ks[kk] * s;
        }
        nvs[tid] = beta * (v[base + tid] - pred);
        __syncthreads();
        float acc = 0.f;
        for (int kk = 0; kk < 128; ++kk) {
            const size_t idx = (size_t) kk * 128 + tid;
            const float s = S[idx] + ks[kk] * nvs[tid];
            S[idx] = s;
            acc += (qs[kk] * scale) * s;
        }
        out[base + tid] = bf16_round_f(acc);
        __syncthreads();
    }
}

__global__ void k_ling_o_norm_gate_f32(const float* x, const float* gate, const float* weight, float* y, int rows) {
    const int row = blockIdx.x;  // row = token*16 + head
    const int tid = threadIdx.x;
    __shared__ float red[128];
    const float* xr = x + (size_t) row * 128;
    const float* gr = gate + (size_t) row * 128;
    const float v = xr[tid];
    red[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / 128.f + 1e-6f);
    const float g = 1.f / (1.f + expf(-gr[tid]));
    y[(size_t) row * 128 + tid] = bf16_round_f(v * inv * weight[tid] * g);
}

__global__ void k_ling_split_kv_a_f32(const float* kv_a, float* kpass, float* krot, int T) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) T * 576;
    if (idx >= total) return;
    const int t = (int) (idx / 576);
    const int d = (int) (idx % 576);
    if (d < 512) kpass[(size_t) t * 512 + d] = kv_a[idx];
    else krot[(size_t) t * 64 + (d - 512)] = kv_a[idx];
}

__global__ void k_ling_rope_rot_f32(float* x, int T, int n_heads, int token_stride, int head_stride, int offset,
                                    int start_pos, float theta) {
    const int th = blockIdx.x;
    const int t = th / n_heads;
    const int h = th % n_heads;
    if (t >= T) return;
    const int j = threadIdx.x;  // 0..31
    float* base = x + (size_t) t * token_stride + (size_t) h * head_stride + offset;
    const float inv_freq = powf(theta, -2.0f * (float) j / 64.0f);
    const float ang = (float) (start_pos + t) * inv_freq;
    const float c = cosf(ang), s = sinf(ang);
    const float a = base[2 * j], b = base[2 * j + 1];
    base[2 * j] = bf16_round_f(a * c - b * s);
    base[2 * j + 1] = bf16_round_f(a * s + b * c);
}

__global__ void k_ling_store_mla_kv_f32(const float* kv_b, const float* krot, float* kc, float* vc, int T,
                                        int start_pos) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) T * 16 * 128;
    if (idx >= total) return;
    const int d = (int) (idx % 128);
    const size_t rh = idx / 128;
    const int h = (int) (rh % 16);
    const int t = (int) (rh / 16);
    const size_t seq = (size_t) (start_pos + t);
    const float* src = kv_b + (size_t) t * 4096 + (size_t) h * 256;
    float* krow = kc + (seq * 16 + (size_t) h) * 192;
    float* vrow = vc + (seq * 16 + (size_t) h) * 128;
    krow[d] = src[d];
    if (d < 64) krow[128 + d] = krot[(size_t) t * 64 + d];
    vrow[d] = src[128 + d];
}

__global__ void k_ling_mla_attn_f32(const float* q, const float* kc, const float* vc, float* out, int T,
                                    int start_pos, float scale) {
    extern __shared__ float sc[];
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = start_pos + row;
    const float* qr = q + ((size_t) row * 16 + (size_t) head) * 192;
    for (int kk = tid; kk <= pos; kk += blockDim.x) {
        const float* kr = kc + ((size_t) kk * 16 + (size_t) head) * 192;
        float s = 0.f;
        for (int d = 0; d < 192; ++d) s += qr[d] * kr[d];
        sc[kk] = s * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -INFINITY;
        for (int kk = 0; kk <= pos; ++kk) mx = fmaxf(mx, sc[kk]);
        float sum = 0.f;
        for (int kk = 0; kk <= pos; ++kk) { sc[kk] = expf(sc[kk] - mx); sum += sc[kk]; }
        const float inv = 1.f / sum;
        for (int kk = 0; kk <= pos; ++kk) sc[kk] *= inv;
    }
    __syncthreads();
    if (tid < 128) {
        float acc = 0.f;
        for (int kk = 0; kk <= pos; ++kk) {
            const float* vr = vc + ((size_t) kk * 16 + (size_t) head) * 128;
            acc += sc[kk] * vr[tid];
        }
        out[((size_t) row * 16 + (size_t) head) * 128 + tid] = bf16_round_f(acc);
    }
}

__global__ void k_ling_mla_head_gate_f32(float* attn, const float* gate_logits, int T) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) T * 2048;
    if (idx >= total) return;
    const int t = (int) (idx / 2048);
    const int h = (int) ((idx % 2048) / 128);
    const float g = bf16_round_f(1.f / (1.f + expf(-gate_logits[(size_t) t * 16 + h])));
    attn[idx] = bf16_round_f(attn[idx] * g);
}

__global__ void k_ling_gather_rows_f32(const float* x, const int32_t* tok, float* out, int n, int H) {
    const int r = blockIdx.y;
    if (r >= n) return;
    const int id = tok[r];
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < H; d += blockDim.x * gridDim.x)
        out[(size_t) r * H + d] = x[(size_t) id * H + d];
}

__global__ void k_ling_scatter_add_rows_f32(float* out, const float* y, const int32_t* tok, const float* w, int n,
                                            int H) {
    const int r = blockIdx.y;
    if (r >= n) return;
    const int id = tok[r];
    const float wt = w[r];
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < H; d += blockDim.x * gridDim.x)
        out[(size_t) id * H + d] += wt * y[(size_t) r * H + d];
}

__global__ void k_flow_step_tiny_f32(const float* pair, float* y, float cfg, float dt, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float pred = pair[i];
    const float nullp = pair[n + i];
    // Python bf16 CFG: pred_uncond + cfg_scale * (pred_cond - pred_uncond), then the float32 Euler step.
    const float diff = bf16_round_f(pred - nullp);
    const float scaled = bf16_round_f(cfg * diff);
    const float guided = bf16_round_f(nullp + scaled);
    y[i] += dt * guided;
}

}  // namespace basalt::models::ming
