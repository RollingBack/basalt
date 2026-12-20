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
