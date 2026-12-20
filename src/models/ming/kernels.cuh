namespace basalt::models::ming {
namespace {

constexpr int kLlmLayers = 24, kHidden = 896, kFf = 4864, kHeads = 14, kKv = 2, kHd = 64;
constexpr int kLatentDim = 64, kPatch = 4, kHop = 882, kSampleRate = 44100;
constexpr int kMaxCache = 512;
constexpr int kFlowSteps = 10;
constexpr double kPi = 3.14159265358979323846;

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
        if (!p) { err = "ming: cudaMalloc failed"; return false; }
        bytes = got;
        return true;
    }
    float* f() const { return reinterpret_cast<float*>(p); }
    uint16_t* u16() const { return reinterpret_cast<uint16_t*>(p); }
    uint8_t* u8() const { return reinterpret_cast<uint8_t*>(p); }
    void swap(Buf& o) { std::swap(p, o.p); std::swap(bytes, o.bytes); }
};

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

__device__ __forceinline__ float bf16_round_f(float v) {
    uint32_t bits = __float_as_uint(v);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    return __uint_as_float(bits);
}

__global__ void k_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = bf2f(src[i]);
}

__global__ void k_copy_f32(const float* src, float* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_add_f32(float* a, const float* b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        a[i] += b[i];
}

__global__ void k_add_bias_f32(float* y, const float* b, int rows, int cols) {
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

__global__ void k_swiglu_f32(float* gate, const float* up, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        gate[i] = (g / (1.f + expf(-g))) * up[i];
    }
}

__global__ void k_silu_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = v / (1.f + expf(-v));
    }
}

__global__ void k_gelu_tanh_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float k = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.f + tanhf(k));
    }
}

__global__ void k_rope_neox_f32(float* x, int rows, int heads, int head_dim, int start_pos, float theta) {
    const int rh = blockIdx.x;
    const int r = rh / heads;
    const int pos = start_pos + r;
    const int half = head_dim / 2;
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

// x_transformers interleaved RoPE: within each head, adjacent pairs (2j, 2j+1), base 10000.
__global__ void k_rope_interleaved_f32(float* x, int rows, int heads, int head_dim, int seq) {
    const int rh = blockIdx.x;
    const int r = rh / heads;
    const int pos = r % seq;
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

// Full attention for the DiT blocks (no mask, no KV cache): q/k/v/out [B*S, heads*head_dim].
__global__ void k_attn_full_f32(const float* q, const float* k, const float* v, float* out, int B, int S, int heads,
                                int head_dim) {
    const int bh = blockIdx.x;
    const int s = blockIdx.y;
    const int b = bh / heads;
    const int h = bh % heads;
    const int dim = heads * head_dim;
    const float* qr = q + (size_t) (b * S + s) * dim + (size_t) h * head_dim;
    extern __shared__ float sc[];
    const float scale = 1.0f / sqrtf((float) head_dim);
    for (int kk = threadIdx.x; kk < S; kk += blockDim.x) {
        const float* kr = k + (size_t) (b * S + kk) * dim + (size_t) h * head_dim;
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        sc[kk] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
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
        for (int kk = 0; kk < S; ++kk) {
            sum += sc[kk] * v[(size_t) (b * S + kk) * dim + (size_t) h * head_dim + d];
        }
        orow[d] = sum;
    }
}

__global__ void k_gather_embed_f32(const float* table, const int32_t* ids, float* out, int n_ids, int dim) {
    const int r = blockIdx.x;
    const int id = r < n_ids ? ids[r] : 0;
    for (int d = blockIdx.y * blockDim.x + threadIdx.x; d < dim; d += blockDim.x * gridDim.y)
        out[(size_t) r * dim + d] = (id >= 0) ? table[(size_t) id * dim + d] : 0.f;
}

__global__ void k_upsample_x4_f32(const float* x, float* y, int T, int C) {
    const int Tup = T * 4;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) Tup * C) return;
    const int j = (int) (idx / (size_t) C);
    const int c = (int) (idx % (size_t) C);
    const float t_max = (float) (T - 1);
    float src = ((float) j + 0.5f) / 4.0f - 0.5f;
    if (src < 0.f) src = 0.f;
    if (src > t_max) src = t_max;
    const int i0 = (int) floorf(src);
    const int i1 = i0 + 1 < T ? i0 + 1 : T - 1;
    const float frac = src - (float) i0;
    y[idx] = x[(size_t) i0 * C + c] * (1.f - frac) + x[(size_t) i1 * C + c] * frac;
}

__global__ void k_assemble_flow_x(const float* t_emb, const float* c_emb, const float* x_hist, const float* x_now,
                                  float* x, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) 6 * H) return;
    const int row = (int) (idx / (size_t) H);
    const int d = (int) (idx % (size_t) H);
    const int b = row / 3;
    const int tok = row % 3;
    if (tok == 0) x[idx] = t_emb[d] + c_emb[(size_t) b * H + d];
    else if (tok == 1) x[idx] = x_hist[(size_t) b * H + d];
    else x[idx] = x_now[(size_t) b * H + d];
}

__global__ void k_pack_agg_input(const float* cls_row, const float* xe, float* x, int B, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) B * 2 * H) return;
    const int row = (int) (idx / (size_t) H);
    const int d = (int) (idx % (size_t) H);
    const int b = row / 2;
    x[idx] = (row % 2 == 0) ? cls_row[d] : xe[(size_t) b * H + d];
}

__global__ void k_extract_even_rows(const float* x, float* out, int B, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) B * H) return;
    const int b = (int) (idx / (size_t) H);
    const int d = (int) (idx % (size_t) H);
    out[idx] = x[(size_t) (b * 2) * H + d];
}

__global__ void k_flow_step_f32(const float* pair, float* y, float cfg, float dt, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float pred = pair[i];
    const float nullp = pair[n + i];
    float guided = bf16_round_f(pred - nullp);
    guided = bf16_round_f(guided * cfg);
    guided = bf16_round_f(guided + pred);
    guided = bf16_round_f(guided * dt);
    y[i] = bf16_round_f(y[i] + guided);
}

__global__ void k_pair_from_rows(const float* x, float* pair, int row_dim, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    pair[i] = x[(size_t) 2 * row_dim + i];
    pair[n + i] = x[(size_t) 5 * row_dim + i];
}

__global__ void k_set_zero_f32(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = 0.f;
}

// ---------------------------------------------------------------- host helpers

struct TensorF {
    float* p = nullptr;
    std::vector<int64_t> shape;
};

struct QwenLayerW {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    const float *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *k_b = nullptr, *v_w = nullptr, *v_b = nullptr,
                *o_w = nullptr;
    const float *gate_w = nullptr, *up_w = nullptr, *down_w = nullptr;
};

struct QwenModelW {
    int n_layers = 0, H = 0, FF = 0, NH = 0, NKV = 0, HD = 0;
    float eps = 1e-6f, theta = 1e6f;
    int window = 0;
    std::vector<QwenLayerW> layers;
    const float* final_norm = nullptr;
    const float* embed = nullptr;
};

struct LayerScratch {
    int cap_rows = 0, H = 0, FF = 0;
    Buf cur, norm, q, k, v, attn, gate, up, down;
    bool ensure(int rows, int h, int ff, std::string& err) {
        if (cap_rows >= rows && H == h && FF == ff) return true;
        cap_rows = rows; H = h; FF = ff;
        return cur.ensure((size_t) rows * h * 4, err) && norm.ensure((size_t) rows * h * 4, err) &&
               q.ensure((size_t) rows * h * 4, err) && k.ensure((size_t) rows * h * 4, err) &&
               v.ensure((size_t) rows * h * 4, err) && attn.ensure((size_t) rows * h * 4, err) &&
               gate.ensure((size_t) rows * ff * 4, err) && up.ensure((size_t) rows * ff * 4, err) &&
               down.ensure((size_t) rows * h * 4, err);
    }
};

struct DitBlockW {
    const float *norm1 = nullptr, *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *k_b = nullptr, *v_w = nullptr,
                *v_b = nullptr, *o_w = nullptr, *o_b = nullptr, *norm2 = nullptr, *ff1_w = nullptr, *ff1_b = nullptr,
                *ff2_w = nullptr, *ff2_b = nullptr;
};

struct DitStackW {
    int depth = 0, H = 0, FF = 0, NH = 0, HD = 0, out_dim = 0;
    float eps = 1e-6f;
    std::vector<DitBlockW> blocks;
    const float *final_norm = nullptr, *final_w = nullptr, *final_b = nullptr;
};

struct FlowW {
    DitStackW dit;
    const float *t0_w = nullptr, *t0_b = nullptr, *t2_w = nullptr, *t2_b = nullptr;
    const float *x_w = nullptr, *x_b = nullptr, *c_w = nullptr, *c_b = nullptr;
};

struct AggregatorW {
    DitStackW dit;
    const float *word = nullptr, *x_w = nullptr, *x_b = nullptr;
};

struct AudioVaeW {
    QwenModelW enc, enc_agg, dec;
    const float *enc_fc1_w = nullptr, *enc_fc2_w = nullptr, *enc_fc2_b = nullptr, *enc_fc3_w = nullptr,
                *enc_fc3_b = nullptr, *enc_cls = nullptr;
    const float *dec_fc1_w = nullptr, *dec_fc1_b = nullptr, *dec_head_w = nullptr, *dec_head_b = nullptr;
    std::vector<float> window;
};

struct FlowBufs {
    Buf t_emb_all, t_emb_sin, t_emb_h, c2, c_emb, h2, x_hist, y2, x_now, x, pair, y_state, tmp, x_scale, x_shift,
        cls, word_row;
    bool ensure(int H, int FF, std::string& err) {
        return t_emb_all.ensure((size_t) kFlowSteps * H * 4, err) &&
               t_emb_sin.ensure((size_t) kFlowSteps * 256 * 4, err) &&
               t_emb_h.ensure((size_t) kFlowSteps * H * 4, err) &&
               c2.ensure((size_t) 2 * 896 * 4, err) && c_emb.ensure((size_t) 2 * H * 4, err) &&
               h2.ensure((size_t) 2 * 64 * 4, err) && x_hist.ensure((size_t) 2 * H * 4, err) &&
               y2.ensure((size_t) 2 * 64 * 4, err) && x_now.ensure((size_t) 2 * H * 4, err) &&
               x.ensure((size_t) 6 * H * 4, err) && pair.ensure((size_t) 2 * 64 * 4, err) &&
               y_state.ensure((size_t) 64 * 4, err) && tmp.ensure((size_t) 6 * 64 * 4, err);
    }
};

struct DitBufs {
    Buf cur, norm, q, k, v, attn, gate, act, out, tmp;
    bool ensure(int rows, int H, int FF, int out_dim, std::string& err) {
        return cur.ensure((size_t) rows * H * 4, err) && norm.ensure((size_t) rows * H * 4, err) &&
               q.ensure((size_t) rows * H * 4, err) && k.ensure((size_t) rows * H * 4, err) &&
               v.ensure((size_t) rows * H * 4, err) && attn.ensure((size_t) rows * H * 4, err) &&
               gate.ensure((size_t) rows * FF * 4, err) && act.ensure((size_t) rows * FF * 4, err) &&
               out.ensure((size_t) rows * out_dim * 4, err) && tmp.ensure((size_t) rows * H * 4, err);
    }
};

inline float host_bf16_round(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    std::memcpy(&v, &bits, 4);
    return v;
}

// ---- torch CUDA Philox stream (Ming AR noise), port of torch_philox.rs
uint32_t philox_mul_hi_lo(uint32_t lhs, uint32_t rhs, uint32_t& lo) {
    const uint64_t p = (uint64_t) lhs * (uint64_t) rhs;
    lo = (uint32_t) p;
    return (uint32_t) (p >> 32);
}
std::array<uint32_t, 4> philox_round(const std::array<uint32_t, 4>& c, uint32_t k0, uint32_t k1) {
    uint32_t lo0, lo1;
    const uint32_t hi0 = philox_mul_hi_lo(0xD2511F53u, c[0], lo0);
    const uint32_t hi1 = philox_mul_hi_lo(0xCD9E8D57u, c[2], lo1);
    return {hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0};
}
std::array<uint32_t, 4> philox_4x32_10(std::array<uint32_t, 4> c, uint32_t k0, uint32_t k1) {
    for (int i = 0; i < 10; ++i) {
        c = philox_round(c, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}
uint64_t tensor_iterator_stride(uint64_t total) {
    constexpr uint64_t kBlock = 256;
    const uint64_t grid = std::max<uint64_t>(1, (total + kBlock - 1) / kBlock);
    const uint64_t blocks_per_sm = 2048 / 256;
    const uint64_t cap = 188ull * blocks_per_sm;
    return kBlock * std::max<uint64_t>(1, std::min(grid, cap));
}
uint64_t offset_blocks_increment(uint64_t total) {
    const uint64_t stride = tensor_iterator_stride(total);
    return (total - 1) / (stride * 4) + 1;
}
void fill_philox_randn(float* out, uint64_t total, uint64_t seed, uint64_t offset, bool round_bf16) {
    if (total == 0) return;
    const uint64_t stride = tensor_iterator_stride(total);
    const uint64_t loop_count = (total + stride * 4 - 1) / (stride * 4);
    const float inv = 2.3283064365386963e-10f;
    const float inv_2pi = 1.4629180792671596e-9f;
    auto bm = [&](uint32_t u0, uint32_t u1, float& a, float& b) {
        const float r_in = (float) u0 * inv + inv * 0.5f;
        const float ang = (float) u1 * inv_2pi + inv_2pi * 0.5f;
        const float radius = sqrtf(-2.0f * logf(r_in));
        a = radius * sinf(ang);
        b = radius * cosf(ang);
        if (round_bf16) { a = host_bf16_round(a); b = host_bf16_round(b); }
    };
    for (uint64_t seq = 0; seq < stride; ++seq) {
        for (uint64_t loop = 0; loop < loop_count; ++loop) {
            const uint64_t first = loop * 4 * stride + seq;
            if (first >= total) continue;
            const uint64_t off = offset + loop;
            const std::array<uint32_t, 4> cnt = {(uint32_t) off, (uint32_t) (off >> 32), (uint32_t) seq,
                                                 (uint32_t) (seq >> 32)};
            const auto rnd = philox_4x32_10(cnt, (uint32_t) seed, (uint32_t) (seed >> 32));
            float n0, n1, n2, n3;
            bm(rnd[0], rnd[1], n0, n1);
            bm(rnd[2], rnd[3], n2, n3);
            out[first] = n0;
            if (first + stride < total) out[first + stride] = n1;
            if (first + 2 * stride < total) out[first + 2 * stride] = n2;
            if (first + 3 * stride < total) out[first + 3 * stride] = n3;
        }
    }
}
std::vector<float> ming_noise_stream(uint64_t seed, int steps, uint64_t offset_start = 0) {
    std::vector<float> out((size_t) steps * 64);
    uint64_t offset = offset_start;
    std::vector<float> tmp(10 * 64);
    for (int s = 0; s < steps; ++s) {
        fill_philox_randn(out.data() + (size_t) s * 64, 64, seed, offset, true);
        offset += offset_blocks_increment(64);
        fill_philox_randn(tmp.data(), 640, seed, offset, true);
        offset += offset_blocks_increment(640);
    }
    return out;
}

// ---- radix-2 complex FFT and Bluestein plan for the 3528-point ISTFT
void fft_radix2(std::vector<std::complex<float>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * kPi / (double) len;
        const std::complex<float> wlen((float) std::cos(ang), (float) std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<float> w(1.f, 0.f);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<float> u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        for (auto& x : a) x /= (float) n;
    }
}

struct Fft3528 {
    int N = 3528, M = 8192;
    std::vector<std::complex<float>> chirp, b_fft;
    Fft3528() {
        chirp.resize((size_t) N);
        for (int i = 0; i < N; ++i) {
            const double ang = kPi * (double) ((long long) i * i % (2 * N)) / (double) N;
            chirp[(size_t) i] = std::complex<float>((float) std::cos(ang), (float) std::sin(ang));
        }
        std::vector<std::complex<float>> b((size_t) M, {0.f, 0.f});
        b[0] = std::conj(chirp[0]);
        for (int i = 1; i < N; ++i) {
            const auto c = std::conj(chirp[(size_t) i]);
            b[(size_t) i] = c;
            b[(size_t) (M - i)] = c;
        }
        fft_radix2(b, false);
        b_fft = std::move(b);
    }
    // positive-exponent inverse DFT of length N, real part.
    void idft(const std::vector<std::complex<float>>& X, std::vector<float>& out_real) const {
        std::vector<std::complex<float>> a((size_t) M, {0.f, 0.f});
        for (int k = 0; k < N; ++k) a[(size_t) k] = X[(size_t) k] * chirp[(size_t) k];
        fft_radix2(a, false);
        for (int k = 0; k < M; ++k) a[(size_t) k] *= b_fft[(size_t) k];
        fft_radix2(a, true);
        out_real.resize((size_t) N);
        for (int n = 0; n < N; ++n) out_real[(size_t) n] = (a[(size_t) n] * chirp[(size_t) n] / (float) N).real();
    }
};
const Fft3528& fft3528() {
    static Fft3528 f;
    return f;
}

std::string lower_str(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

std::string capitalize_lang(const std::string& v) {
    if (v.empty()) return v;
    std::string s = v;
    s[0] = (char) std::toupper((unsigned char) s[0]);
    return s;
}

std::string language_instruction(const std::string& hint) {
    const std::string k = lower_str(hint);
    std::string name;
    if (k.empty() || k == "auto") return {};
    if (k == "zh" || k == "zh-cn" || k == "chinese" || k == "yue" || k == "zh-yue" || k == "cantonese") name = "Chinese";
    else if (k == "en" || k == "english") name = "English";
    else if (k == "ja" || k == "japanese") name = "Japanese";
    else if (k == "ko" || k == "korean") name = "Korean";
    else if (k == "de" || k == "german") name = "German";
    else if (k == "fr" || k == "french") name = "French";
    else if (k == "es" || k == "spanish") name = "Spanish";
    else name = capitalize_lang(hint);
    return "Target language: " + name + ".\n";
}

std::string json_quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    out += '"';
    return out;
}

std::string structured_caption(const std::string& style, const std::string& ip) {
    auto q = [](const std::string& v) { return v.empty() ? std::string("null") : json_quote(v); };
    return "{\"audio_sequence\": [{\"id\": 1, \"speaker\": \"speaker_1\", \"dialect\": null, \"style\": " +
           q(style) + ", \"speed\": null, \"pitch\": null, \"volume\": null, \"emotion\": null, \"BGM\": "
           "{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, "
           "\"ip\": " + q(ip) + "}]}";
}

void trim_trailing_silence(std::vector<float>& pcm, int sr) {
    const int frame = sr / 10;
    const int tail = sr * 3 / 10;
    if (frame <= 0 || (int) pcm.size() < frame) {
        if ((int) pcm.size() > tail) pcm.resize((size_t) tail);
        return;
    }
    const int nframes = ((int) pcm.size() - frame) / frame + 1;
    const int usable = nframes * frame;
    int index = nframes - 1;
    while (index >= 0) {
        double acc = 0.0;
        const float* p = pcm.data() + (size_t) index * frame;
        for (int i = 0; i < frame; ++i) acc += std::fabs(p[i]);
        if (acc / frame > 1e-3) break;
        --index;
    }
    const int keep = index < 0 ? tail : index * frame + frame + tail;
    if (keep < (int) pcm.size()) pcm.resize((size_t) std::max(0, keep));
    (void) usable;
}


__global__ void k_bias_ct_f32(float* y, const float* b, int C, int T) {
    const int c = blockIdx.y;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += blockDim.x * gridDim.x)
        y[(size_t) c * T + t] += b[c];
}

__global__ void k_bn_relu_ct_f32(const float* x, const float* w, const float* b, const float* mean,
                                 const float* var, float* y, int C, int T, float eps, int relu) {
    const size_t n = (size_t) C * T;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / (size_t) T);
        float v = (x[i] - mean[c]) * rsqrtf(var[c] + eps) * w[c] + b[c];
        if (relu && v < 0.f) v = 0.f;
        y[i] = v;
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
        float sum = b[oc];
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

__global__ void k_relu_inplace_f32(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        if (x[i] < 0.f) x[i] = 0.f;
}

__global__ void k_sigmoid_inplace_f32(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = 1.f / (1.f + expf(-x[i]));
}

// 1D convolution channels-first: x [Cin,T], w [Cout,Cin,K], y [Cout,Tout].
__global__ void k_conv1d_ct_f32(const float* x, int Cin, int T, const float* w, const float* b, float* y,
                                int Cout, int K, int pad, int stride, int dilation) {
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
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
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
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    mean = red[0] / (double) T;
    double var = 0.0;
    for (int t = tid; t < T; t += blockDim.x) {
        const double d = (double) x[(size_t) c * T + t] - mean;
        var += d * d;
    }
    red[tid] = var;
    __syncthreads();
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    if (tid == 0) {
        stats[c] = (float) mean;
        stats[C + c] = (float) sqrt(red[0] / (double) (T > 1 ? T - 1 : 1));
    }
}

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
    for (int sh = blockDim.x >> 1; sh > 0; sh >>= 1) {
        if (tid < sh) red[tid] += red[tid + sh];
        __syncthreads();
    }
    // Reference ONNX Runtime AveragePool (ceil_mode, kernel 100) divides a partial tail by the full kernel size.
    if (tid == 0) seg[(size_t) c * Nseg + s] = (float) (red[0] / 100.0);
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

__global__ void k_tdnn_conv5_f32(const float* x, int Cin, int T, const float* w, const float* b, float* y,
                                 int Cout) {
    const int Tout = (T + 4 - 5) / 2 + 1;
    const size_t total = (size_t) Cout * Tout;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx % (size_t) Tout);
        const int co = (int) (idx / (size_t) Tout);
        float sum = b[co];
        for (int ci = 0; ci < Cin; ++ci) {
            for (int k = 0; k < 5; ++k) {
                const int ti = t * 2 + k - 2;
                if (ti < 0 || ti >= T) continue;
                sum += w[(((size_t) co * Cin + ci) * 5 + k)] * x[(size_t) ci * T + ti];
            }
        }
        y[idx] = sum;
    }
}

__global__ void k_pack_patch_cls_f32(const float* h, const float* cls, float* out, int F, int n_patch, int H) {
    const size_t total = (size_t) n_patch * (kPatch + 1) * H;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int d = (int) (idx % (size_t) H);
        const size_t r = idx / (size_t) H;
        const int row = (int) (r % (kPatch + 1));
        const int p = (int) (r / (kPatch + 1));
        if (row < kPatch) {
            const int f = p * kPatch + row;
            out[idx] = (f < F) ? h[(size_t) f * H + d] : 0.f;
        } else {
            out[idx] = cls[d];
        }
    }
}

__global__ void k_extract_stride_rows_f32(const float* x, float* out, int rows, int stride, int row_index, int H) {
    const size_t n = (size_t) rows * H;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) H);
        const int d = (int) (i % (size_t) H);
        out[i] = x[(size_t) (r * stride + row_index) * H + d];
    }
}

__global__ void k_posterior_f32(const float* h, const float* noise, float* out, int P, int D) {
    const size_t n = (size_t) P * D;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int p = (int) (i / (size_t) D);
        const int d = (int) (i % (size_t) D);
        const float mean = h[(size_t) p * 2 * D + d];
        const float scale = h[(size_t) p * 2 * D + D + d];
        const float sp = scale > 20.f ? scale : log1pf(expf(scale));
        out[i] = mean + (sp + 1e-4f) * noise[(size_t) d * P + p];
    }
}


// torchaudio.functional.resample (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99, float32).
std::vector<float> resample_audio(const float* pcm, int n, int sr_in, int sr_out) {
    if (n <= 0) return {};
    if (sr_in == sr_out) return std::vector<float>(pcm, pcm + n);
    if (sr_in <= 0 || sr_out <= 0) return {};
    const int g = std::gcd(sr_in, sr_out);
    const int o = sr_in / g, nn = sr_out / g;
    const float lpw = 6.0f, rolloff = 0.99f;
    const float base_freq = (float) std::min(o, nn) * rolloff;
    const int width = (int) std::ceil((double) lpw * (double) o / (double) base_freq);
    const int K = 2 * width + o;
    std::vector<float> kernel((size_t) nn * (size_t) K);
    for (int k = 0; k < nn; ++k) {
        const float kpos = -(float) k / (float) nn;
        float* row = kernel.data() + (size_t) k * (size_t) K;
        for (int ji = 0; ji < K; ++ji) {
            const float idx = (float) (-width + ji) / (float) o;
            float t = (kpos + idx) * base_freq;
            if (t < -lpw) t = -lpw;
            if (t > lpw) t = lpw;
            const float w = std::cos(t * 3.14159265358979323846f / lpw / 2.0f);
            const float window = w * w;
            const float tp = t * 3.14159265358979323846f;
            const float sinc = tp == 0.0f ? 1.0f : std::sin(tp) / tp;
            row[ji] = sinc * window * (base_freq / (float) o);
        }
    }
    const size_t target_len = (size_t) std::ceil((double) nn * (double) n / (double) o);
    const int out_len_conv = n / o + 1;
    std::vector<float> out;
    out.reserve(target_len);
    for (int m = 0; m < out_len_conv && out.size() < target_len; ++m) {
        const int base_idx = m * o - width;
        for (int k = 0; k < nn && out.size() < target_len; ++k) {
            const float* row = kernel.data() + (size_t) k * (size_t) K;
            float acc = 0.f;
            for (int ji = 0; ji < K; ++ji) {
                const int p = base_idx + ji;
                if (p >= 0 && p < n) acc += row[ji] * pcm[p];
            }
            out.push_back(acc);
        }
    }
    out.resize(target_len, 0.f);
    return out;
}

// Kaldi fbank (torchaudio compliance.kaldi.fbank: 80 mels, 16 kHz, frame 25 ms, shift 10 ms, dither 0).
void kaldi_fbank(const std::vector<float>& mono, std::vector<float>& feat, int& n_frames) {
    constexpr int SR = 16000, FRAME = 400, SHIFT = 160, FFT = 512, MEL = 80;
    constexpr int HALF = FFT / 2;
    const int n = (int) mono.size();
    n_frames = n < FRAME ? 1 : 1 + (n - FRAME) / SHIFT;
    feat.assign((size_t) n_frames * MEL, 0.f);
    std::vector<float> window(FRAME);
    for (int i = 0; i < FRAME; ++i) {
        const float h = 0.5f - 0.5f * cosf(2.f * (float) kPi * (float) i / (float) (FRAME - 1));
        window[(size_t) i] = powf(h, 0.85f);
    }
    auto mel = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
    const double mel_low = mel(20.0), mel_high = mel(SR / 2.0);
    const double delta = (mel_high - mel_low) / (double) (MEL + 1);
    std::vector<std::vector<std::pair<int, float>>> filters((size_t) MEL);
    const double bin_width = (double) SR / (double) FFT;
    for (int m = 0; m < MEL; ++m) {
        const double left = mel_low + m * delta, center = mel_low + (m + 1) * delta, right = mel_low + (m + 2) * delta;
        for (int k = 0; k < HALF; ++k) {
            const double mk = mel(bin_width * k);
            const double up = (mk - left) / (center - left), down = (right - mk) / (right - center);
            const double w = std::max(0.0, std::min(up, down));
            if (w != 0.0) filters[(size_t) m].push_back({k, (float) w});
        }
    }
    std::vector<std::complex<float>> buf((size_t) FFT);
    std::vector<float> frame((size_t) FFT);
    for (int t = 0; t < n_frames; ++t) {
        const int start = t * SHIFT;
        std::fill(frame.begin(), frame.end(), 0.f);
        const int take = std::min(FRAME, std::max(0, n - start));
        for (int i = 0; i < take; ++i) frame[(size_t) i] = mono[(size_t) (start + i)];
        float mean = 0.f;
        for (int i = 0; i < FRAME; ++i) mean += frame[(size_t) i];
        mean /= (float) FRAME;
        for (int i = 0; i < FRAME; ++i) frame[(size_t) i] -= mean;
        float prev = frame[0];
        for (int i = 0; i < FRAME; ++i) {
            const float cur = frame[(size_t) i];
            frame[(size_t) i] = cur - 0.97f * prev;
            prev = cur;
        }
        for (int i = 0; i < FRAME; ++i) frame[(size_t) i] *= window[(size_t) i];
        for (int i = 0; i < FFT; ++i) buf[(size_t) i] = std::complex<float>(frame[(size_t) i], 0.f);
        fft_radix2(buf, false);
        for (int m = 0; m < MEL; ++m) {
            float acc = 0.f;
            for (const auto& [k, w] : filters[(size_t) m]) acc += std::norm(buf[(size_t) k]) * w;
            feat[(size_t) t * MEL + (size_t) m] = logf(std::max(acc, std::numeric_limits<float>::epsilon()));
        }
    }
    for (int m = 0; m < MEL; ++m) {
        double mean = 0.0;
        for (int t = 0; t < n_frames; ++t) mean += feat[(size_t) t * MEL + (size_t) m];
        mean /= (double) n_frames;
        for (int t = 0; t < n_frames; ++t) feat[(size_t) t * MEL + (size_t) m] -= (float) mean;
    }
}

}  // namespace

}  // namespace basalt::models::ming
