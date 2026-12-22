// src/models/cosyvoice2/flow_cuda.cu - CosyVoice2 CausalMaskedDiffWithXvec on CUDA.
// Stage order, weight names and tensor layouts follow flow.cpp. Pack weights are uploaded once per call;
// activations stay in reusable device buffers and all linear projections use cuBLAS F32 GEMM.
#include "model.hpp"
#include "cuda_kernels.cuh"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int MEL = 80, E = 512, SPK = 192, ENC_FF = 2048, ENC_LAYERS = 6, UP_LAYERS = 4;
constexpr int EST_C = 256, EST_FF = 1024, TIME = 1024;

inline bool flow_kernel_error(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("flow_cuda: kernel launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

struct FlowCudaContext {
    cudaStream_t stream = nullptr;
    cudaStream_t old_stream = nullptr;
    cublasHandle_t handle = nullptr;

    bool init(std::string& err) {
        old_stream = tls_cuda_stream_slot();
        CK_CUDA(cudaStreamCreate(&stream));
        tls_cuda_stream_slot() = stream;
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            err = "flow_cuda: cublas create failed";
            return false;
        }
        return true;
    }
    ~FlowCudaContext() {
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        tls_cuda_stream_slot() = old_stream;
    }
};

// Rewind only the allocation stack. Buf destruction is deferred until the whole forward call,
// avoiding DevicePool's synchronization on every temporary tensor.
struct FlowArena {
    std::vector<std::unique_ptr<Buf>> blocks;
    std::vector<int> free_blocks;
    std::vector<int> used;

    void* raw(size_t bytes, std::string& err) {
        if (bytes == 0) return nullptr;
        for (size_t fi = free_blocks.size(); fi-- > 0;) {
            const int index = free_blocks[fi];
            if (blocks[index]->bytes < bytes) continue;
            free_blocks.erase(free_blocks.begin() + (std::ptrdiff_t) fi);
            used.push_back(index);
            return blocks[index]->p;
        }
        auto block = std::make_unique<Buf>();
        if (!block->ensure(bytes, err)) return nullptr;
        const int index = (int) blocks.size();
        blocks.push_back(std::move(block));
        used.push_back(index);
        return blocks.back()->p;
    }
    float* alloc(size_t n, std::string& err) { return static_cast<float*>(raw(n * sizeof(float), err)); }
    size_t mark() const { return used.size(); }
    void rewind(size_t mark_) {
        while (used.size() > mark_) {
            free_blocks.push_back(used.back());
            used.pop_back();
        }
    }
    struct Scope {
        FlowArena& arena;
        size_t mark;
        explicit Scope(FlowArena& a) : arena(a), mark(a.mark()) {}
        ~Scope() { arena.rewind(mark); }
    };
};

struct FlowDeviceWeights {
    std::unordered_map<std::string, std::unique_ptr<Buf>> blocks;

    const float* get(Model& m, const std::string& name, size_t n, cudaStream_t stream, std::string& err) {
        auto found = blocks.find(name);
        if (found != blocks.end()) return found->second->f();
        const float* src = m.w(name);
        if (!src) {
            err = "flow: missing " + name;
            return nullptr;
        }
        auto block = std::make_unique<Buf>();
        if (!block->ensure(n * sizeof(float), err)) return nullptr;
        if (cudaMemcpyAsync(block->f(), src, n * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "flow_cuda: weight upload failed: " + name;
            return nullptr;
        }
        const float* result = block->f();
        blocks.emplace(name, std::move(block));
        return result;
    }
};

bool flow_linear(Model& m, FlowDeviceWeights& weights, cublasHandle_t handle, cudaStream_t stream, const float* x,
                 const std::string& wname, const std::string& bname, float* y, int rows, int k, int n,
                 std::string& err) {
    const float* w = weights.get(m, wname, (size_t) n * k, stream, err);
    if (!w) return false;
    const float* b = nullptr;
    if (!bname.empty()) {
        b = weights.get(m, bname, n, stream, err);
        if (!b) return false;
    }
    if (!linear_f32(handle, x, w, y, rows, k, n, stream, err)) return false;
    if (b && rows > 0) {
        constexpr int threads = 128;
        const dim3 grid((n + threads - 1) / threads, rows);
        k_add_bias_f32<<<grid, threads, 0, stream>>>(y, b, rows, n);
    }
    return flow_kernel_error(err);
}

bool flow_layernorm(Model& m, FlowDeviceWeights& weights, cudaStream_t stream, const float* x,
                    const std::string& gname, const std::string& bname, float* y, int rows, int dim, float eps,
                    std::string& err) {
    const float* g = weights.get(m, gname, dim, stream, err);
    if (!g) return false;
    const float* b = weights.get(m, bname, dim, stream, err);
    if (!b) return false;
    if (rows > 0) k_layernorm_f32<<<rows, 128, 0, stream>>>(x, g, b, y, rows, dim, eps);
    return flow_kernel_error(err);
}

void flow_act(cudaStream_t stream, float* x, int64_t n, int act) {
    if (n <= 0) return;
    constexpr int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_act_f32<<<blocks, threads, 0, stream>>>(x, n, act);
}

__global__ void k_flow_add_inplace_f32(float* x, const float* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) x[i] += y[i];
}

__global__ void k_flow_normalize_f32(const float* x, float* y, int n) {
    __shared__ double sums[256];
    double sum = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += (double) x[i] * (double) x[i];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sums[threadIdx.x] += sums[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.f / sqrtf((float) sums[0] + 1e-12f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv;
}

__global__ void k_flow_token_embed_f32(float* y, const float* table, const int32_t* prompt, const int32_t* gen,
                                       int P, int N, int width) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) N * width;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / width);
        const int id = t < P ? prompt[t] : gen[t - P];
        y[i] = table[(size_t) id * width + (int) (i % width)];
    }
}

__global__ void k_flow_rel_pos_f32(float* y, int L, int width) {
    const int pairs = width / 2;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) (2 * L - 1) * pairs;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / pairs), p = (int) (i % pairs);
        const float mult = -(float) (log(10000.0) / width);
        int n;
        float sgn;
        if (r < L) {
            n = L - 1 - r;
            sgn = 1.f;
        } else {
            n = r - L + 1;
            sgn = -1.f;
        }
        const float div = expf((float) (2 * p) * mult);
        const float ang = (float) n * div;
        y[(size_t) r * width + 2 * p] = sgn * sinf(ang);
        y[(size_t) r * width + 2 * p + 1] = cosf(ang);
    }
}

__global__ void k_flow_scale_f32(const float* x, float* y, int64_t n, float scale) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) y[i] = x[i] * scale;
}

__global__ void k_flow_prepad_f32(const float* x, float* y, int N, int width, int right) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) width * (N + right);
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % (N + right)), c = (int) (i / (N + right));
        y[i] = t < N ? x[(size_t) t * width + c] : 0.f;
    }
}

__global__ void k_flow_causal_residual_f32(const float* x, const float* w, const float* b, const float* residual,
                                           float* y, int N, int width) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) N * width;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % N), c = (int) (i / N);
        float acc = b[c];
        for (int ci = 0; ci < width; ++ci) {
            const float* wp = w + ((size_t) c * width + ci) * 3;
            for (int k = 0; k < 3; ++k) {
                const int at = t + k - 2;
                if (at >= 0) acc += x[(size_t) ci * N + at] * wp[k];
            }
        }
        y[(size_t) t * width + c] = acc + residual[(size_t) t * width + c];
    }
}

__global__ void k_flow_conv_to_time_f32(const float* x, float* y, int T, int width) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) T * width;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / width), c = (int) (i % width);
        y[i] = x[(size_t) c * T + t];
    }
}

__global__ void k_flow_up_pad_f32(const float* x, float* y, int N, int width) {
    const int H = 2 * N;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) width * (H + 4);
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % (H + 4)), c = (int) (i / (H + 4));
        const int at = t - 4;
        y[i] = at >= 0 ? x[(size_t) (at / 2) * width + c] : 0.f;
    }
}

// ESPnet relative-position attention. Q/K/V/P are [L,E], with eight heads of 64 channels.
__global__ void k_flow_rel_attention_f32(const float* q, const float* k, const float* v, const float* p,
                                         const float* pu, const float* pv, float* out, int L) {
    const int index = blockIdx.x;
    if (index >= 8 * L) return;
    const int h = index / L, t = index % L;
    const int d0 = h * 64;
    extern __shared__ float scores[];
    __shared__ float red[256];
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        const float* qp = q + (size_t) t * E + d0;
        const float* kp = k + (size_t) j * E + d0;
        float content = 0.f;
        for (int d = 0; d < 64; ++d) content += (qp[d] + pu[d0 + d]) * kp[d];

        const int flat_v = t * (2 * L - 1) + j;
        const int a = flat_v / L, c = flat_v % L;
        const int flat_p = (a + 1) * L + c;
        const int t0 = flat_p / (2 * L), last0 = flat_p % (2 * L);
        float positional = 0.f;
        if (last0 != 0) {
            const int r = last0 - 1;
            const float* pp = p + (size_t) r * E + d0;
            const float* qt = q + (size_t) t0 * E + d0;
            for (int d = 0; d < 64; ++d) positional += (qt[d] + pv[d0 + d]) * pp[d];
        }
        const float score = (content + positional) * 0.125f;
        scores[j] = score;
        mx = fmaxf(mx, score);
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
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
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
    for (int d = threadIdx.x; d < 64; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < L; ++j)
            acc += scores[j] * inv * v[(size_t) j * E + d0 + d];
        out[(size_t) t * E + d0 + d] = acc;
    }
}

__global__ void k_flow_time_emb_f32(float* y, float t) {
    const int64_t n = 2 * 160;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int b = (int) (i / 160), p = (int) (i % 160);
        const float mult = logf(10000.f) / 159.f;
        const float freq = expf(-(float) p * mult);
        const float a = 1000.f * t * freq;
        y[(size_t) b * 320 + p] = sinf(a);
        y[(size_t) b * 320 + 160 + p] = cosf(a);
    }
}

__global__ void k_flow_pack_f32(float* y, const float* x, const float* mu, const float* spks, const float* cond,
                                int H) {
    const int B = 2;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * 320 * H;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int tt = (int) (i % H), c = (int) ((i / H) % 320), b = (int) (i / ((int64_t) H * 320));
        const float* src;
        int sc = c;
        if (c < 80) src = x + (size_t) b * 80 * H;
        else if (c < 160) {
            src = mu + (size_t) b * 80 * H;
            sc = c - 80;
        } else if (c < 240) {
            src = spks + (size_t) b * 80;
            sc = c - 160;
        } else {
            src = cond + (size_t) b * 80 * H;
            sc = c - 240;
        }
        y[i] = (c >= 160 && c < 240) ? src[sc] : src[(size_t) sc * H + tt];
    }
}

__global__ void k_flow_causal_conv_bias_f32(const float* x, const float* w, const float* bias, float* y, int B,
                                            int Cin, int Cout, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * Cout * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % T), co = (int) ((i / T) % Cout), batch = (int) (i / ((int64_t) T * Cout));
        float acc = bias[co];
        for (int ci = 0; ci < Cin; ++ci) {
            const float* wp = w + ((size_t) co * Cin + ci) * 3;
            for (int k = 0; k < 3; ++k) {
                const int at = t + k - 2;
                if (at >= 0) acc += x[((size_t) batch * Cin + ci) * T + at] * wp[k];
            }
        }
        y[i] = acc;
    }
}

__global__ void k_flow_ct_to_bt_f32(const float* x, float* y, int B, int C, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * T * C;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % C), t = (int) ((i / C) % T), b = (int) (i / ((int64_t) T * C));
        y[i] = x[((size_t) b * C + c) * T + t];
    }
}

__global__ void k_flow_bt_to_ct_mish_f32(const float* x, float* y, int B, int C, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * C * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % T), c = (int) ((i / T) % C), b = (int) (i / ((int64_t) T * C));
        const float v = x[((size_t) b * T + t) * C + c];
        y[i] = v * tanhf(logf(1.f + expf(v)));
    }
}

__global__ void k_flow_mish_time_f32(const float* src, float* dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const float v = src[i];
        dst[i] = v * tanhf(logf(1.f + expf(v)));
    }
}

__global__ void k_flow_add_time_f32(float* h, const float* mlp, int B, int C, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * C * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) ((i / T) % C), b = (int) (i / ((int64_t) T * C));
        h[i] += mlp[(size_t) b * C + c];
    }
}

__global__ void k_flow_residual_conv_f32(const float* x, const float* h, const float* w, const float* b, float* y,
                                         int B, int Cin, int Cout, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * Cout * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % T), co = (int) ((i / T) % Cout), batch = (int) (i / ((int64_t) T * Cout));
        float acc = b[co];
        for (int ci = 0; ci < Cin; ++ci)
            acc += x[((size_t) batch * Cin + ci) * T + t] * w[(size_t) co * Cin + ci];
        y[i] = h[i] + acc;
    }
}

__global__ void k_flow_time_to_channel_f32(const float* x, float* y, int B, int C, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * C * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % T), c = (int) ((i / T) % C), b = (int) (i / ((int64_t) T * C));
        y[i] = x[((size_t) b * T + t) * C + c];
    }
}

__global__ void k_flow_qkv_heads_f32(const float* q, const float* k, const float* v, float* qh, float* kh, float* vh,
                                     int B, int L) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * L * E;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % E), t = (int) ((i / E) % L), b = (int) (i / ((int64_t) L * E));
        const int h = c / 64, d = c % 64;
        const size_t dst = ((size_t) (b * 8 + h) * L + t) * 64 + d;
        qh[dst] = q[i];
        kh[dst] = k[i];
        vh[dst] = v[i];
    }
}

__global__ void k_flow_heads_time_f32(const float* x, float* y, int B, int L) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * L * E;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % E), t = (int) ((i / E) % L), b = (int) (i / ((int64_t) L * E));
        const int h = c / 64, d = c % 64;
        y[i] = x[((size_t) (b * 8 + h) * L + t) * 64 + d];
    }
}

__global__ void k_flow_pack_up_f32(float* y, const float* mid, const float* skip, int B, int C, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * 2 * C * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % T), c = (int) ((i / T) % (2 * C)), b = (int) (i / ((int64_t) T * 2 * C));
        const float* src = c < C ? mid : skip;
        const int sc = c < C ? c : c - C;
        y[i] = src[((size_t) b * C + sc) * T + t];
    }
}

__global__ void k_flow_final_proj_f32(const float* x, const float* w, const float* b, float* y, int B, int C, int T) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) B * MEL * T;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % T), c = (int) ((i / T) % MEL), batch = (int) (i / ((int64_t) T * MEL));
        float acc = b[c];
        for (int ci = 0; ci < C; ++ci)
            acc += x[((size_t) batch * C + ci) * T + t] * w[(size_t) c * C + ci];
        y[i] = acc;
    }
}

__global__ void k_flow_cfg_inputs_f32(const float* x, const float* mu, const float* cond, const float* spks,
                                      float* xi, float* mui, float* ci, float* spki, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        xi[i] = x[i];
        xi[n + i] = x[i];
        mui[i] = mu[i];
        mui[n + i] = 0.f;
        ci[i] = cond[i];
        ci[n + i] = 0.f;
        if (i < MEL) {
            spki[i] = spks[i];
            spki[MEL + i] = 0.f;
        }
    }
}

__global__ void k_flow_euler_f32(float* x, const float* dphi, float dt, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const float d = 1.7f * dphi[i] - 0.7f * dphi[n + i];
        x[i] += dt * d;
    }
}

__global__ void k_flow_noise_f32(float* x, const float* noise, int H) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) MEL * H;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % H), c = (int) (i / H);
        x[i] = noise[(size_t) c * 15000 + t];
    }
}

__global__ void k_flow_mu_cond_f32(const float* h80, const float* prompt, float* mu, float* cond, int H, int M1) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) H * MEL;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / MEL), c = (int) (i % MEL);
        mu[(size_t) c * H + t] = h80[i];
        cond[(size_t) c * H + t] = t < M1 ? prompt[(size_t) t * MEL + c] : 0.f;
    }
}

__global__ void k_flow_slice_mel_f32(float* y, const float* x, int H, int M1) {
    const int G = H - M1;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) MEL * G;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % G), c = (int) (i / G);
        y[i] = x[(size_t) c * H + t + M1];
    }
}

bool flow_causal_conv(Model& m, FlowDeviceWeights& weights, cudaStream_t stream, const float* x, float* y, int B,
                      int Cin, int Cout, int T, const std::string& prefix, std::string& err) {
    const float* w = weights.get(m, prefix + ".weight", (size_t) Cout * Cin * 3, stream, err);
    if (!w) return false;
    const float* b = weights.get(m, prefix + ".bias", Cout, stream, err);
    if (!b) return false;
    const int64_t n = (int64_t) B * Cout * T;
    constexpr int threads = 256;
    k_flow_causal_conv_bias_f32<<<(int) ((n + threads - 1) / threads), threads, 0, stream>>>(x, w, b, y, B, Cin,
                                                                                              Cout, T);
    return flow_kernel_error(err);
}

bool flow_causal_block(Model& m, FlowDeviceWeights& weights, cudaStream_t stream, FlowArena& arena, const float* x,
                       float* y, int B, int Cin, int Cout, int T, const std::string& prefix, std::string& err) {
    FlowArena::Scope scope(arena);
    float* conv = arena.alloc((size_t) B * Cout * T, err);
    float* ln = arena.alloc((size_t) B * T * Cout, err);
    if (!conv || !ln) return false;
    if (!flow_causal_conv(m, weights, stream, x, conv, B, Cin, Cout, T, prefix + ".0", err)) return false;
    const int64_t n = (int64_t) B * T * Cout;
    constexpr int threads = 256;
    k_flow_ct_to_bt_f32<<<(int) ((n + threads - 1) / threads), threads, 0, stream>>>(conv, ln, B, Cout, T);
    if (!flow_kernel_error(err) ||
        !flow_layernorm(m, weights, stream, ln, prefix + ".2.weight", prefix + ".2.bias", ln, B * T, Cout, 1e-5f,
                        err)) return false;
    const int64_t out_n = (int64_t) B * Cout * T;
    k_flow_bt_to_ct_mish_f32<<<(int) ((out_n + threads - 1) / threads), threads, 0, stream>>>(ln, y, B, Cout, T);
    return flow_kernel_error(err);
}

bool flow_conformer(Model& m, FlowDeviceWeights& weights, cublasHandle_t handle, cudaStream_t stream, FlowArena& arena,
                    const std::string& prefix, float* x, int L, const float* pos_emb, std::string& err) {
    FlowArena::Scope scope(arena);
    float* ln = arena.alloc((size_t) L * E, err);
    float* q = arena.alloc((size_t) L * E, err);
    float* k = arena.alloc((size_t) L * E, err);
    float* v = arena.alloc((size_t) L * E, err);
    float* p = arena.alloc((size_t) (2 * L - 1) * E, err);
    float* ctx = arena.alloc((size_t) L * E, err);
    float* ao = arena.alloc((size_t) L * E, err);
    float* ln2 = arena.alloc((size_t) L * E, err);
    float* ff = arena.alloc((size_t) L * ENC_FF, err);
    float* fo = arena.alloc((size_t) L * E, err);
    if (!ln || !q || !k || !v || !p || !ctx || !ao || !ln2 || !ff || !fo) return false;

    if (!flow_layernorm(m, weights, stream, x, prefix + ".norm_mha.weight", prefix + ".norm_mha.bias", ln, L, E,
                        1e-12f, err) ||
        !flow_linear(m, weights, handle, stream, ln, prefix + ".self_attn.linear_q.weight",
                     prefix + ".self_attn.linear_q.bias", q, L, E, E, err) ||
        !flow_linear(m, weights, handle, stream, ln, prefix + ".self_attn.linear_k.weight",
                     prefix + ".self_attn.linear_k.bias", k, L, E, E, err) ||
        !flow_linear(m, weights, handle, stream, ln, prefix + ".self_attn.linear_v.weight",
                     prefix + ".self_attn.linear_v.bias", v, L, E, E, err)) return false;
    const float* pu = weights.get(m, prefix + ".self_attn.pos_bias_u", E, stream, err);
    const float* pv = weights.get(m, prefix + ".self_attn.pos_bias_v", E, stream, err);
    if (!pu || !pv ||
        !flow_linear(m, weights, handle, stream, pos_emb, prefix + ".self_attn.linear_pos.weight", "", p, 2 * L - 1,
                     E, E, err)) return false;
    k_flow_rel_attention_f32<<<8 * L, 256, (size_t) L * sizeof(float), stream>>>(q, k, v, p, pu, pv, ctx, L);
    if (!flow_kernel_error(err) ||
        !flow_linear(m, weights, handle, stream, ctx, prefix + ".self_attn.linear_out.weight",
                     prefix + ".self_attn.linear_out.bias", ao, L, E, E, err)) return false;
    const int64_t n = (int64_t) L * E;
    constexpr int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_flow_add_inplace_f32<<<blocks, threads, 0, stream>>>(x, ao, n);
    if (!flow_kernel_error(err) ||
        !flow_layernorm(m, weights, stream, x, prefix + ".norm_ff.weight", prefix + ".norm_ff.bias", ln2, L, E,
                        1e-12f, err) ||
        !flow_linear(m, weights, handle, stream, ln2, prefix + ".feed_forward.w_1.weight",
                     prefix + ".feed_forward.w_1.bias", ff, L, E, ENC_FF, err)) return false;
    flow_act(stream, ff, (int64_t) L * ENC_FF, 6);
    if (!flow_kernel_error(err) ||
        !flow_linear(m, weights, handle, stream, ff, prefix + ".feed_forward.w_2.weight",
                     prefix + ".feed_forward.w_2.bias", fo, L, ENC_FF, E, err)) return false;
    k_flow_add_inplace_f32<<<blocks, threads, 0, stream>>>(x, fo, n);
    return flow_kernel_error(err);
}

bool flow_transformer(Model& m, FlowDeviceWeights& weights, cublasHandle_t handle, cudaStream_t stream,
                      FlowArena& arena, const std::string& prefix, float* x, int B, int L, std::string& err) {
    FlowArena::Scope scope(arena);
    const int rows = B * L;
    float* ln = arena.alloc((size_t) rows * EST_C, err);
    float* q = arena.alloc((size_t) rows * E, err);
    float* k = arena.alloc((size_t) rows * E, err);
    float* v = arena.alloc((size_t) rows * E, err);
    float* qh = arena.alloc((size_t) rows * E, err);
    float* kh = arena.alloc((size_t) rows * E, err);
    float* vh = arena.alloc((size_t) rows * E, err);
    float* att_h = arena.alloc((size_t) rows * E, err);
    float* att = arena.alloc((size_t) rows * E, err);
    float* ao = arena.alloc((size_t) rows * EST_C, err);
    float* ln3 = arena.alloc((size_t) rows * EST_C, err);
    float* ff = arena.alloc((size_t) rows * EST_FF, err);
    float* fo = arena.alloc((size_t) rows * EST_C, err);
    if (!ln || !q || !k || !v || !qh || !kh || !vh || !att_h || !att || !ao || !ln3 || !ff || !fo) return false;

    if (!flow_layernorm(m, weights, stream, x, prefix + ".norm1.weight", prefix + ".norm1.bias", ln, rows, EST_C,
                        1e-5f, err) ||
        !flow_linear(m, weights, handle, stream, ln, prefix + ".attn1.to_q.weight", "", q, rows, EST_C, E, err) ||
        !flow_linear(m, weights, handle, stream, ln, prefix + ".attn1.to_k.weight", "", k, rows, EST_C, E, err) ||
        !flow_linear(m, weights, handle, stream, ln, prefix + ".attn1.to_v.weight", "", v, rows, EST_C, E, err))
        return false;
    const int64_t n = (int64_t) rows * E;
    constexpr int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_flow_qkv_heads_f32<<<blocks, threads, 0, stream>>>(q, k, v, qh, kh, vh, B, L);
    k_attention_f32<<<B * 8 * L, 128, (size_t) L * sizeof(float), stream>>>(qh, kh, vh, nullptr, att_h, B, 8, L, 64,
                                                                             0.125f);
    k_flow_heads_time_f32<<<blocks, threads, 0, stream>>>(att_h, att, B, L);
    if (!flow_kernel_error(err) ||
        !flow_linear(m, weights, handle, stream, att, prefix + ".attn1.to_out.0.weight",
                     prefix + ".attn1.to_out.0.bias", ao, rows, E, EST_C, err)) return false;
    k_flow_add_inplace_f32<<<blocks, threads, 0, stream>>>(x, ao, (int64_t) rows * EST_C);
    if (!flow_kernel_error(err) ||
        !flow_layernorm(m, weights, stream, x, prefix + ".norm3.weight", prefix + ".norm3.bias", ln3, rows, EST_C,
                        1e-5f, err) ||
        !flow_linear(m, weights, handle, stream, ln3, prefix + ".ff.net.0.proj.weight",
                     prefix + ".ff.net.0.proj.bias", ff, rows, EST_C, EST_FF, err)) return false;
    flow_act(stream, ff, (int64_t) rows * EST_FF, 8);
    if (!flow_linear(m, weights, handle, stream, ff, prefix + ".ff.net.2.weight", prefix + ".ff.net.2.bias", fo,
                     rows, EST_FF, EST_C, err)) return false;
    const int out_blocks = (int) (((int64_t) rows * EST_C + threads - 1) / threads);
    k_flow_add_inplace_f32<<<out_blocks, threads, 0, stream>>>(x, fo, (int64_t) rows * EST_C);
    return flow_kernel_error(err);
}

bool flow_resnet(Model& m, FlowDeviceWeights& weights, cublasHandle_t handle, cudaStream_t stream, FlowArena& arena,
                 const float* x, float* y, int B, int Cin, int Cout, int T, const float* time_emb,
                 const std::string& R, std::string& err) {
    FlowArena::Scope scope(arena);
    float* h1 = arena.alloc((size_t) B * Cout * T, err);
    float* h2 = arena.alloc((size_t) B * Cout * T, err);
    float* mi = arena.alloc((size_t) B * TIME, err);
    float* mlp = arena.alloc((size_t) B * Cout, err);
    if (!h1 || !h2 || !mi || !mlp) return false;
    if (!flow_causal_block(m, weights, stream, arena, x, h1, B, Cin, Cout, T, R + ".block1.block", err)) return false;
    const int64_t tn = (int64_t) B * TIME;
    constexpr int threads = 256;
    k_flow_mish_time_f32<<<(int) ((tn + threads - 1) / threads), threads, 0, stream>>>(time_emb, mi, tn);
    if (!flow_kernel_error(err) ||
        !flow_linear(m, weights, handle, stream, mi, R + ".mlp.1.weight", R + ".mlp.1.bias", mlp, B, TIME, Cout,
                     err)) return false;
    const int64_t hn = (int64_t) B * Cout * T;
    const int blocks = (int) ((hn + threads - 1) / threads);
    k_flow_add_time_f32<<<blocks, threads, 0, stream>>>(h1, mlp, B, Cout, T);
    if (!flow_kernel_error(err) ||
        !flow_causal_block(m, weights, stream, arena, h1, h2, B, Cout, Cout, T, R + ".block2.block", err)) return false;
    const float* rw = weights.get(m, R + ".res_conv.weight", (size_t) Cout * Cin, stream, err);
    if (!rw) return false;
    const float* rb = weights.get(m, R + ".res_conv.bias", Cout, stream, err);
    if (!rb) return false;
    k_flow_residual_conv_f32<<<blocks, threads, 0, stream>>>(x, h2, rw, rb, y, B, Cin, Cout, T);
    return flow_kernel_error(err);
}

bool flow_transformer_sequence(Model& m, FlowDeviceWeights& weights, cublasHandle_t handle, cudaStream_t stream,
                               FlowArena& arena, float* channel, float* xt, int B, int C, int T,
                               const std::string& prefix, int count, std::string& err) {
    const int64_t n = (int64_t) B * C * T;
    constexpr int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    for (int j = 0; j < count; ++j) {
        k_flow_ct_to_bt_f32<<<blocks, threads, 0, stream>>>(channel, xt, B, C, T);
        if (!flow_kernel_error(err) ||
            !flow_transformer(m, weights, handle, stream, arena, prefix + std::to_string(j), xt, B, T, err)) return false;
        k_flow_time_to_channel_f32<<<blocks, threads, 0, stream>>>(xt, channel, B, C, T);
        if (!flow_kernel_error(err)) return false;
    }
    return true;
}

bool flow_estimator(Model& m, FlowDeviceWeights& weights, cublasHandle_t handle, cudaStream_t stream, FlowArena& arena,
                    const float* x_in, const float* mu_in, const float* spks_in, const float* cond_in, float t, int H,
                    float* out, std::string& err) {
    constexpr int B = 2;
    FlowArena::Scope scope(arena);
    float* te = arena.alloc(B * 320, err);
    float* tm = arena.alloc(B * TIME, err);
    float* tm2 = arena.alloc(B * TIME, err);
    float* packed = arena.alloc((size_t) B * 320 * H, err);
    float* skip = arena.alloc((size_t) B * EST_C * H, err);
    float* mid = arena.alloc((size_t) B * EST_C * H, err);
    float* next = arena.alloc((size_t) B * EST_C * H, err);
    float* xt = arena.alloc((size_t) B * H * EST_C, err);
    float* up_in = arena.alloc((size_t) B * 2 * EST_C * H, err);
    float* up = arena.alloc((size_t) B * EST_C * H, err);
    float* uf = arena.alloc((size_t) B * EST_C * H, err);
    float* fin = arena.alloc((size_t) B * EST_C * H, err);
    if (!te || !tm || !tm2 || !packed || !skip || !mid || !next || !xt || !up_in || !up || !uf || !fin) return false;

    constexpr int threads = 256;
    k_flow_time_emb_f32<<<(320 * B + threads - 1) / threads, threads, 0, stream>>>(te, t);
    if (!flow_kernel_error(err) ||
        !flow_linear(m, weights, handle, stream, te, "flow.decoder.estimator.time_mlp.linear_1.weight",
                     "flow.decoder.estimator.time_mlp.linear_1.bias", tm, B, 320, TIME, err)) return false;
    flow_act(stream, tm, B * TIME, 6);
    if (!flow_linear(m, weights, handle, stream, tm, "flow.decoder.estimator.time_mlp.linear_2.weight",
                     "flow.decoder.estimator.time_mlp.linear_2.bias", tm2, B, TIME, TIME, err)) return false;
    const int64_t pack_n = (int64_t) B * 320 * H;
    k_flow_pack_f32<<<(int) ((pack_n + threads - 1) / threads), threads, 0, stream>>>(packed, x_in, mu_in, spks_in,
                                                                                       cond_in, H);
    if (!flow_kernel_error(err) ||
        !flow_resnet(m, weights, handle, stream, arena, packed, skip, B, 320, EST_C, H, tm2,
                     "flow.decoder.estimator.down_blocks.0.0", err) ||
        !flow_transformer_sequence(m, weights, handle, stream, arena, skip, xt, B, EST_C, H,
                                   "flow.decoder.estimator.down_blocks.0.1.", 4, err) ||
        !flow_causal_conv(m, weights, stream, skip, mid, B, EST_C, EST_C, H,
                          "flow.decoder.estimator.down_blocks.0.2", err)) return false;

    for (int i = 0; i < 12; ++i) {
        const std::string R = "flow.decoder.estimator.mid_blocks." + std::to_string(i) + ".0";
        if (!flow_resnet(m, weights, handle, stream, arena, mid, next, B, EST_C, EST_C, H, tm2, R, err) ||
            !flow_transformer_sequence(m, weights, handle, stream, arena, next, xt, B, EST_C, H,
                                       "flow.decoder.estimator.mid_blocks." + std::to_string(i) + ".1.", 4, err))
            return false;
        std::swap(mid, next);
    }

    const int64_t up_n = (int64_t) B * 2 * EST_C * H;
    k_flow_pack_up_f32<<<(int) ((up_n + threads - 1) / threads), threads, 0, stream>>>(up_in, mid, skip, B, EST_C, H);
    if (!flow_kernel_error(err) ||
        !flow_resnet(m, weights, handle, stream, arena, up_in, up, B, 2 * EST_C, EST_C, H, tm2,
                     "flow.decoder.estimator.up_blocks.0.0", err) ||
        !flow_transformer_sequence(m, weights, handle, stream, arena, up, xt, B, EST_C, H,
                                   "flow.decoder.estimator.up_blocks.0.1.", 4, err) ||
        !flow_causal_conv(m, weights, stream, up, uf, B, EST_C, EST_C, H,
                          "flow.decoder.estimator.up_blocks.0.2", err) ||
        !flow_causal_block(m, weights, stream, arena, uf, fin, B, EST_C, EST_C, H,
                           "flow.decoder.estimator.final_block.block", err)) return false;
    const float* pw = weights.get(m, "flow.decoder.estimator.final_proj.weight", (size_t) MEL * EST_C, stream, err);
    if (!pw) return false;
    const float* pb = weights.get(m, "flow.decoder.estimator.final_proj.bias", MEL, stream, err);
    if (!pb) return false;
    const int64_t out_n = (int64_t) B * MEL * H;
    k_flow_final_proj_f32<<<(int) ((out_n + threads - 1) / threads), threads, 0, stream>>>(fin, pw, pb, out, B, EST_C,
                                                                                            H);
    return flow_kernel_error(err);
}

bool flow_conv1d(Model& m, FlowDeviceWeights& weights, cudaStream_t stream, const float* x, float* y, int Cin, int Cout,
                 int Lin, int K, int pad_l, const std::string& prefix, std::string& err) {
    const float* w = weights.get(m, prefix + ".weight", (size_t) Cout * Cin * K, stream, err);
    if (!w) return false;
    const float* b = weights.get(m, prefix + ".bias", Cout, stream, err);
    if (!b) return false;
    const int Lout = Lin + pad_l - (K - 1);
    const int64_t n = (int64_t) Cout * Lout;
    constexpr int threads = 256;
    k_conv1d_f32<<<(int) ((n + threads - 1) / threads), threads, 0, stream>>>(x, w, b, y, Cin, Cout, Lin, K, 1, 1,
                                                                               pad_l, 1);
    return flow_kernel_error(err);
}

bool flow_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t stream, std::string& err) {
    if (bytes == 0) return true;
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "flow_cuda: host-to-device copy failed";
        return false;
    }
    return true;
}

bool flow_copy_d2h(void* dst, const void* src, size_t bytes, cudaStream_t stream, std::string& err) {
    if (bytes == 0) return true;
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "flow_cuda: device-to-host copy failed";
        return false;
    }
    return true;
}

// Both attention kernels keep one score per key in dynamic shared memory and carry 256 static reduction
// floats. Set their kernel-wide limit once to the smaller of the validated flow geometry and the device
// opt-in bound, so concurrent slots with different sequence lengths cannot overwrite each other.
int flow_attention_limit(std::string& err) {
    static int limit = -1;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (limit >= 0) return limit;
    int device = 0, max_shared = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "flow_cuda: device query failed"; return 0; }
    if (cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
        err = "flow_cuda: shared-memory query failed";
        return 0;
    }
    const int dynamic = max_shared - 256 * (int) sizeof(float);
    if (dynamic < (int) sizeof(float)) { err = "flow_cuda: no shared memory for attention scores"; return 0; }
    const int candidate = std::min(15000, dynamic / (int) sizeof(float));
    const int bytes = candidate * (int) sizeof(float);
    if (cudaFuncSetAttribute(k_flow_rel_attention_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
        cudaSuccess) {
        err = "flow_cuda: relative-attention shared-memory opt-in failed";
        return 0;
    }
    if (cudaFuncSetAttribute(k_attention_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
        err = "flow_cuda: attention shared-memory opt-in failed";
        return 0;
    }
    limit = candidate;
    return limit;
}

}  // namespace

bool flow_forward_cuda(Model& m, const float* spk192, const int32_t* prompt_tokens, int P,
                       const int32_t* gen_tokens, int G, const float* prompt_feat, int M1, FlowResult& out,
                       std::string& err) {
    const int N = P + G, H = 2 * N;
    const int attention_limit = flow_attention_limit(err);
    if (attention_limit <= 0) return false;
    if (N <= 0 || M1 < 0 || M1 > H || H > attention_limit) {
        err = "flow_cuda: invalid flow input shape or baked-noise geometry";
        return false;
    }
    FlowCudaContext context;
    if (!context.init(err)) return false;
    FlowDeviceWeights weights;
    FlowArena arena;
    cudaStream_t stream = context.stream;

    float* spk_dev = static_cast<float*>(arena.raw(SPK * sizeof(float), err));
    int32_t* prompt_dev = static_cast<int32_t*>(arena.raw((size_t) P * sizeof(int32_t), err));
    int32_t* gen_dev = static_cast<int32_t*>(arena.raw((size_t) G * sizeof(int32_t), err));
    float* prompt_dev_feat = static_cast<float*>(arena.raw((size_t) M1 * MEL * sizeof(float), err));
    if (!spk_dev || (P > 0 && !prompt_dev) || (G > 0 && !gen_dev) || (M1 > 0 && !prompt_dev_feat)) return false;
    if (!flow_copy_h2d(spk_dev, spk192, SPK * sizeof(float), stream, err) ||
        !flow_copy_h2d(prompt_dev, prompt_tokens, (size_t) P * sizeof(int32_t), stream, err) ||
        !flow_copy_h2d(gen_dev, gen_tokens, (size_t) G * sizeof(int32_t), stream, err) ||
        !flow_copy_h2d(prompt_dev_feat, prompt_feat, (size_t) M1 * MEL * sizeof(float), stream, err)) return false;

    float* spk_norm = arena.alloc(SPK, err);
    float* spks = arena.alloc(MEL, err);
    if (!spk_norm || !spks) return false;
    k_flow_normalize_f32<<<1, 256, 0, stream>>>(spk_dev, spk_norm, SPK);
    if (!flow_kernel_error(err) ||
        !flow_linear(m, weights, context.handle, stream, spk_norm, "flow.spk_embed_affine_layer.weight",
                     "flow.spk_embed_affine_layer.bias", spks, 1, SPK, MEL, err)) return false;
    out.spk80.resize(MEL);
    if (!flow_copy_d2h(out.spk80.data(), spks, MEL * sizeof(float), stream, err)) return false;

    const auto embedding_shape = m.shape("flow.input_embedding.weight");
    if (embedding_shape.size() != 2 || embedding_shape[1] != E || embedding_shape[0] <= 0) {
        err = "flow: missing flow.input_embedding.weight";
        return false;
    }
    const float* input_embedding = weights.get(m, "flow.input_embedding.weight",
                                                (size_t) embedding_shape[0] * E, stream, err);
    float* tok = arena.alloc((size_t) N * E, err);
    if (!input_embedding || !tok) return false;
    const int64_t token_n = (int64_t) N * E;
    constexpr int threads = 256;
    k_flow_token_embed_f32<<<(int) ((token_n + threads - 1) / threads), threads, 0, stream>>>(
        tok, input_embedding, prompt_dev, gen_dev, P, N, E);
    if (!flow_kernel_error(err)) return false;
    out.tok_emb.resize((size_t) N * E);
    if (!flow_copy_d2h(out.tok_emb.data(), tok, (size_t) N * E * sizeof(float), stream, err)) return false;

    // embed.out and the token-rate positional table.
    float* xs = arena.alloc((size_t) H * E, err);
    if (!xs) return false;
    {
        FlowArena::Scope scope(arena);
        float* ln = arena.alloc((size_t) N * E, err);
        if (!ln ||
            !flow_linear(m, weights, context.handle, stream, tok, "flow.encoder.embed.out.0.weight",
                         "flow.encoder.embed.out.0.bias", xs, N, E, E, err) ||
            !flow_layernorm(m, weights, stream, xs, "flow.encoder.embed.out.1.weight",
                            "flow.encoder.embed.out.1.bias", ln, N, E, 1e-5f, err)) return false;
        k_flow_scale_f32<<<(int) ((token_n + threads - 1) / threads), threads, 0, stream>>>(
            ln, xs, token_n, sqrtf((float) E));
        if (!flow_kernel_error(err)) return false;
    }
    float* pos_tok = arena.alloc((size_t) (2 * N - 1) * E, err);
    if (!pos_tok) return false;
    const int64_t pos_tok_n = (int64_t) (2 * N - 1) * (E / 2);
    k_flow_rel_pos_f32<<<(int) ((pos_tok_n + threads - 1) / threads), threads, 0, stream>>>(pos_tok, N, E);
    if (!flow_kernel_error(err)) return false;
    out.enc_input.resize((size_t) N * E);
    if (!flow_copy_d2h(out.enc_input.data(), xs, (size_t) N * E * sizeof(float), stream, err)) return false;

    // pre_lookahead: right pad, conv k4, LeakyReLU, causal conv k3 and residual.
    float* back = arena.alloc((size_t) N * E, err);
    if (!back) return false;
    {
        FlowArena::Scope scope(arena);
        float* ct = arena.alloc((size_t) E * (N + 3), err);
        float* cv = arena.alloc((size_t) E * N, err);
        if (!ct || !cv) return false;
        const int64_t ct_n = (int64_t) E * (N + 3), cv_n = (int64_t) E * N;
        k_flow_prepad_f32<<<(int) ((ct_n + threads - 1) / threads), threads, 0, stream>>>(xs, ct, N, E, 3);
        if (!flow_kernel_error(err) ||
            !flow_conv1d(m, weights, stream, ct, cv, E, E, N + 3, 4, 0,
                         "flow.encoder.pre_lookahead_layer.conv1", err)) return false;
        flow_act(stream, cv, cv_n, 2);
        const float* c2w = weights.get(m, "flow.encoder.pre_lookahead_layer.conv2.weight", (size_t) E * E * 3, stream,
                                       err);
        const float* c2b = weights.get(m, "flow.encoder.pre_lookahead_layer.conv2.bias", E, stream, err);
        if (!c2w || !c2b) return false;
        k_flow_causal_residual_f32<<<(int) ((cv_n + threads - 1) / threads), threads, 0, stream>>>(
            cv, c2w, c2b, xs, back, N, E);
        if (!flow_kernel_error(err)) return false;
    }
    xs = back;

    for (int i = 0; i < ENC_LAYERS; ++i) {
        if (!flow_conformer(m, weights, context.handle, stream, arena, "flow.encoder.encoders." + std::to_string(i), xs,
                            N, pos_tok, err)) return false;
    }
    out.enc_tok.resize((size_t) N * E);
    if (!flow_copy_d2h(out.enc_tok.data(), xs, (size_t) N * E * sizeof(float), stream, err)) return false;

    // nearest-neighbor x2 upsample, left pad 4 and conv k5.
    float* back2 = arena.alloc((size_t) H * E, err);
    if (!back2) return false;
    {
        FlowArena::Scope scope(arena);
        float* up = arena.alloc((size_t) E * (H + 4), err);
        float* uv = arena.alloc((size_t) E * H, err);
        if (!up || !uv) return false;
        const int64_t up_n = (int64_t) E * (H + 4);
        k_flow_up_pad_f32<<<(int) ((up_n + threads - 1) / threads), threads, 0, stream>>>(xs, up, N, E);
        if (!flow_kernel_error(err) ||
            !flow_conv1d(m, weights, stream, up, uv, E, E, H + 4, 5, 0, "flow.encoder.up_layer.conv", err)) return false;
        const int64_t out_n = (int64_t) H * E;
        k_flow_conv_to_time_f32<<<(int) ((out_n + threads - 1) / threads), threads, 0, stream>>>(uv, back2, H, E);
        if (!flow_kernel_error(err)) return false;
    }
    xs = back2;

    // up_embed.out and the mel-rate positional table.
    float* up_xs = arena.alloc((size_t) H * E, err);
    if (!up_xs) return false;
    {
        FlowArena::Scope scope(arena);
        float* uout = arena.alloc((size_t) H * E, err);
        float* uln = arena.alloc((size_t) H * E, err);
        if (!uout || !uln ||
            !flow_linear(m, weights, context.handle, stream, xs, "flow.encoder.up_embed.out.0.weight",
                         "flow.encoder.up_embed.out.0.bias", uout, H, E, E, err) ||
            !flow_layernorm(m, weights, stream, uout, "flow.encoder.up_embed.out.1.weight",
                            "flow.encoder.up_embed.out.1.bias", uln, H, E, 1e-5f, err)) return false;
        const int64_t n = (int64_t) H * E;
        k_flow_scale_f32<<<(int) ((n + threads - 1) / threads), threads, 0, stream>>>(
            uln, up_xs, n, sqrtf((float) E));
        if (!flow_kernel_error(err)) return false;
    }
    xs = up_xs;
    float* pos_mel = arena.alloc((size_t) (2 * H - 1) * E, err);
    if (!pos_mel) return false;
    const int64_t pos_mel_n = (int64_t) (2 * H - 1) * (E / 2);
    k_flow_rel_pos_f32<<<(int) ((pos_mel_n + threads - 1) / threads), threads, 0, stream>>>(pos_mel, H, E);
    if (!flow_kernel_error(err)) return false;
    for (int i = 0; i < UP_LAYERS; ++i) {
        if (!flow_conformer(m, weights, context.handle, stream, arena, "flow.encoder.up_encoders." + std::to_string(i),
                            xs, H, pos_mel, err)) return false;
    }
    float* enc_h = arena.alloc((size_t) H * E, err);
    if (!enc_h ||
        !flow_layernorm(m, weights, stream, xs, "flow.encoder.after_norm.weight", "flow.encoder.after_norm.bias", enc_h,
                        H, E, 1e-5f, err)) return false;
    out.enc_h.resize((size_t) H * E);
    if (!flow_copy_d2h(out.enc_h.data(), enc_h, (size_t) H * E * sizeof(float), stream, err)) return false;

    // encoder_proj -> mu [MEL,H], and cond with prompt features in the first M1 frames.
    float* mu = arena.alloc((size_t) MEL * H, err);
    float* cond = arena.alloc((size_t) MEL * H, err);
    if (!mu || !cond) return false;
    {
        FlowArena::Scope scope(arena);
        float* h80 = arena.alloc((size_t) H * MEL, err);
        if (!h80 ||
            !flow_linear(m, weights, context.handle, stream, enc_h, "flow.encoder_proj.weight",
                         "flow.encoder_proj.bias", h80, H, E, MEL, err)) return false;
        const int64_t n = (int64_t) H * MEL;
        k_flow_mu_cond_f32<<<(int) ((n + threads - 1) / threads), threads, 0, stream>>>(
            h80, prompt_dev_feat, mu, cond, H, M1);
        if (!flow_kernel_error(err)) return false;
    }
    out.mu.resize((size_t) MEL * H);
    out.cond.resize((size_t) MEL * H);
    if (!flow_copy_d2h(out.mu.data(), mu, (size_t) MEL * H * sizeof(float), stream, err) ||
        !flow_copy_d2h(out.cond.data(), cond, (size_t) MEL * H * sizeof(float), stream, err)) return false;

    // Fixed baked noise and the cosine Euler schedule.
    const float* noise = weights.get(m, "bake.cfm_noise", (size_t) MEL * 15000, stream, err);
    float* x = arena.alloc((size_t) MEL * H, err);
    if (!noise || !x) return false;
    const int64_t mel_h = (int64_t) MEL * H;
    k_flow_noise_f32<<<(int) ((mel_h + threads - 1) / threads), threads, 0, stream>>>(x, noise, H);
    if (!flow_kernel_error(err)) return false;
    out.x0.resize((size_t) MEL * H);
    if (!flow_copy_d2h(out.x0.data(), x, (size_t) MEL * H * sizeof(float), stream, err)) return false;
    float tspan[11];
    for (int i = 0; i <= 10; ++i) {
        const float u = (float) i / 10.f;
        tspan[i] = 1.f - cosf(u * 0.5f * kCudaPi);
    }
    out.tspan.assign(tspan, tspan + 11);
    out.steps.assign(11 * (size_t) MEL * H, 0.f);
    if (!flow_copy_d2h(out.steps.data(), x, (size_t) MEL * H * sizeof(float), stream, err)) return false;

    float* x_in = arena.alloc(2 * (size_t) MEL * H, err);
    float* mu_in = arena.alloc(2 * (size_t) MEL * H, err);
    float* cond_in = arena.alloc(2 * (size_t) MEL * H, err);
    float* spks_in = arena.alloc(2 * (size_t) MEL, err);
    float* dphi = arena.alloc(2 * (size_t) MEL * H, err);
    if (!x_in || !mu_in || !cond_in || !spks_in || !dphi) return false;
    float t = tspan[0], dt = tspan[1] - tspan[0];
    for (int step = 1; step <= 10; ++step) {
        k_flow_cfg_inputs_f32<<<(int) ((mel_h + threads - 1) / threads), threads, 0, stream>>>(
            x, mu, cond, spks, x_in, mu_in, cond_in, spks_in, mel_h);
        if (!flow_kernel_error(err) ||
            !flow_estimator(m, weights, context.handle, stream, arena, x_in, mu_in, spks_in, cond_in, t, H, dphi, err))
            return false;
        k_flow_euler_f32<<<(int) ((mel_h + threads - 1) / threads), threads, 0, stream>>>(x, dphi, dt, mel_h);
        if (!flow_kernel_error(err)) return false;
        t += dt;
        if (!flow_copy_d2h(out.steps.data() + (size_t) step * MEL * H, x, (size_t) MEL * H * sizeof(float), stream,
                           err)) return false;
        if (step < 10) dt = tspan[step + 1] - t;
    }

    const int generated = H - M1;
    float* mel = generated > 0 ? arena.alloc((size_t) MEL * generated, err) : nullptr;
    if (generated > 0 && !mel) return false;
    if (generated > 0) {
        const int64_t n = (int64_t) MEL * generated;
        k_flow_slice_mel_f32<<<(int) ((n + threads - 1) / threads), threads, 0, stream>>>(mel, x, H, M1);
        if (!flow_kernel_error(err)) return false;
    }
    out.mel.resize((size_t) MEL * generated);
    if (!flow_copy_d2h(out.mel.data(), mel, (size_t) MEL * generated * sizeof(float), stream, err)) return false;
    CK_CUDA(cudaStreamSynchronize(stream));
    return true;
}

}  // namespace basalt::models::cosyvoice2
