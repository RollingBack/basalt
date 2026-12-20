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
