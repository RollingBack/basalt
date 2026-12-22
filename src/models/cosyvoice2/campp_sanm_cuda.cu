// src/models/cosyvoice2/campp_sanm_cuda.cu - CUDA CAM++ speaker encoder and SANM speech tokenizer.
// The host frontends and weight names are shared with the CPU references; activations and network math stay on device.
#include "model.hpp"
#include "cuda_kernels.cuh"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::cosyvoice2 {
namespace {

constexpr float kCampEps = 1e-5f;
constexpr float kSanmEps = 1e-5f;
constexpr int kSanmD = 1280, kSanmHeads = 20, kSanmHd = 64, kSanmFF = 5120, kSanmFsq = 8;

inline unsigned blocks_1d(int64_t n) {
    const int64_t b = (n + 255) / 256;
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>(b, 65535));
}

inline bool launch_ok(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("cosyvoice2_cuda: kernel launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

struct CudaContext {
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;

    bool init(std::string& err) {
        CK_CUDA(cudaStreamCreate(&stream));
        tls_cuda_stream_slot() = stream;
        CB_CUDA(cublasCreate(&handle));
        CB_CUDA(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        return true;
    }
    ~CudaContext() {
        if (stream) cudaStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        tls_cuda_stream_slot() = nullptr;
    }
};

// Lazily uploaded, per-call device weights. The host pack remains the owner of the source bytes.
struct WeightBank {
    Model& m;
    cudaStream_t stream;
    std::string label;
    std::string& err;
    std::unordered_map<std::string, float*> allocations;

    WeightBank(Model& model, cudaStream_t s, const char* tag, std::string& e)
        : m(model), stream(s), label(tag), err(e) {}
    ~WeightBank() {
        for (auto& it : allocations) cudaFree(it.second);
    }

    float* get(const std::string& name, bool transposed = false) {
        const std::string key = std::string(transposed ? "wn:" : "w:") + name;
        const auto cached = allocations.find(key);
        if (cached != allocations.end()) return cached->second;
        const TensorInfo* info = m.info(name);
        if (!info || info->type != "F32" || info->bytes == 0 || info->bytes % sizeof(float) != 0) {
            err = label + ": missing " + name;
            return nullptr;
        }
        const float* src = transposed ? m.wn(name, err) : m.w(name);
        if (!src) {
            err = label + ": missing " + name;
            return nullptr;
        }
        const size_t n = (size_t) (info->bytes / sizeof(float));
        float* dst = nullptr;
        if (cudaMalloc((void**) &dst, n * sizeof(float)) != cudaSuccess) {
            err = label + ": cudaMalloc weight failed for " + name;
            return nullptr;
        }
        allocations.emplace(key, dst);
        if (cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = label + ": weight upload failed for " + name;
            return nullptr;
        }
        return dst;
    }
};

__global__ void k_fbank_chw_cuda(const float* src, float* dst, int frames) {
    const int64_t n = (int64_t) 80 * frames;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i % frames), f = (int) (i / frames);
        dst[i] = src[(size_t) t * 80 + f];
    }
}

__global__ void k_bn_ct_cuda(const float* x, const float* gamma, const float* beta, const float* mean,
                             const float* var, float* y, int C, int64_t S, int relu, float eps) {
    const int64_t n = (int64_t) C * S;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / S);
        const float inv = rsqrtf(var[c] + eps);
        const float v = (x[i] - mean[c]) * inv * (gamma ? gamma[c] : 1.f) + (beta ? beta[c] : 0.f);
        y[i] = relu ? fmaxf(0.f, v) : v;
    }
}

__global__ void k_add_bias_ct_cuda(float* y, const float* b, int C, int L) {
    const int64_t n = (int64_t) C * L;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        y[i] += b[(int) (i / L)];
    }
}

__global__ void k_conv2d_cuda(const float* x, int Cin, int Hin, int Win, const float* w, const float* b, float* y,
                              int Cout, int Hout, int Wout, int K, int sh, int sw, int pad) {
    const int64_t total = (int64_t) Cout * Hout * Wout;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int ow = (int) (idx % Wout);
        const int64_t t1 = idx / Wout;
        const int oh = (int) (t1 % Hout), oc = (int) (t1 / Hout);
        float acc = b ? b[oc] : 0.f;
        for (int ci = 0; ci < Cin; ++ci) {
            for (int kh = 0; kh < K; ++kh) {
                const int ih = oh * sh - pad + kh;
                if (ih < 0 || ih >= Hin) continue;
                for (int kw = 0; kw < K; ++kw) {
                    const int iw = ow * sw - pad + kw;
                    if (iw < 0 || iw >= Win) continue;
                    acc += x[((size_t) ci * Hin + ih) * Win + iw] *
                           w[(((size_t) oc * Cin + ci) * K + kh) * K + kw];
                }
            }
        }
        y[((size_t) oc * Hout + oh) * Wout + ow] = acc;
    }
}

__global__ void k_sum_relu_cuda(const float* a, const float* b, float* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) y[i] = fmaxf(0.f, a[i] + b[i]);
}

__global__ void k_cam_mean_cuda(const float* x, float* mean, int C, int L) {
    const int c = blockIdx.x;
    __shared__ double red[256];
    double sum = 0.0;
    for (int t = threadIdx.x; t < L; t += blockDim.x) sum += (double) x[(size_t) c * L + t];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) mean[c] = (float) (red[0] / (double) L);
}

__global__ void k_cam_pool_cuda(const float* x, float* pool, int C, int L, int P) {
    const int idx = blockIdx.x;
    if (idx >= C * P) return;
    const int c = idx / P, p = idx % P;
    const int start = p * 100, end = start + 100 < L ? start + 100 : L;
    __shared__ double red[256];
    double sum = 0.0;
    for (int t = start + threadIdx.x; t < end; t += blockDim.x) sum += (double) x[(size_t) c * L + t];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    // The ONNX reference zero-pads the partial ceil-mode window and divides by the full kernel size.
    if (threadIdx.x == 0) pool[(size_t) c * P + p] = (float) (red[0] / 100.0);
}

__global__ void k_cam_ctx_cuda(const float* mean, const float* pool, float* ctx, int C, int L, int P) {
    const int64_t n = (int64_t) C * L;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / L), t = (int) (i % L);
        ctx[i] = mean[c] + pool[(size_t) c * P + t / 100];
    }
}

__global__ void k_cam_concat_cuda(const float* x, const float* local, const float* gate, float* y, int C, int L) {
    const int64_t n = (int64_t) (C + 32) * L;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i / L), t = (int) (i % L);
        y[i] = c < C ? x[i] : local[(size_t) (c - C) * L + t] * gate[(size_t) (c - C) * L + t];
    }
}

__global__ void k_cam_stats_cuda(const float* x, float* stats, int C, int L) {
    const int c = blockIdx.x;
    __shared__ double red[256];
    double sum = 0.0;
    for (int t = threadIdx.x; t < L; t += blockDim.x) sum += (double) x[(size_t) c * L + t];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const double mean = red[0] / (double) L;
    __syncthreads();
    double var = 0.0;
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        const double d = (double) x[(size_t) c * L + t] - mean;
        var += d * d;
    }
    red[threadIdx.x] = var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        var = red[0];
        var = var / (double) L * (double) L / (double) (L - 1);
        stats[c] = (float) mean;
        stats[C + c] = sqrtf((float) var);
    }
}

__global__ void k_rt_to_ct_cuda(const float* x, float* y, int rows, int D) {
    const int64_t n = (int64_t) rows * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / D), c = (int) (i % D);
        y[(size_t) c * rows + t] = x[i];
    }
}

__global__ void k_ct_to_rt_cuda(const float* x, float* y, int rows, int D) {
    const int64_t n = (int64_t) rows * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / D), c = (int) (i % D);
        y[i] = x[(size_t) c * rows + t];
    }
}

__global__ void k_fsmn_residual_cuda(const float* fsmn, const float* v, float* r, int rows, int D) {
    const int64_t n = (int64_t) rows * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / D), c = (int) (i % D);
        r[i] = fsmn[(size_t) c * rows + t] + v[i];
    }
}

__global__ void k_sanm_rope_cuda(const float* q, const float* k, const float* v, const float* cos_t,
                                 const float* sin_t, float* qh, float* kh, float* vh, int T, int D) {
    const int64_t n = (int64_t) kSanmHeads * T * kSanmHd;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int d = (int) (idx % kSanmHd);
        const int t = (int) ((idx / kSanmHd) % T);
        const int h = (int) (idx / ((int64_t) kSanmHd * T));
        const int c = h * kSanmHd + d;
        const float cv = cos_t[(size_t) t * kSanmHd + d];
        const float sv = sin_t[(size_t) t * kSanmHd + d];
        const int rd = d < kSanmHd / 2 ? d + kSanmHd / 2 : d - kSanmHd / 2;
        const float qv = q[(size_t) t * D + c], kv = k[(size_t) t * D + c];
        const float qrot = d < kSanmHd / 2 ? -q[(size_t) t * D + h * kSanmHd + rd]
                                           : q[(size_t) t * D + h * kSanmHd + rd];
        const float krot = d < kSanmHd / 2 ? -k[(size_t) t * D + h * kSanmHd + rd]
                                           : k[(size_t) t * D + h * kSanmHd + rd];
        qh[idx] = qv * cv + qrot * sv;
        kh[idx] = kv * cv + krot * sv;
        vh[idx] = v[(size_t) t * D + c];
    }
}

__global__ void k_attn_flatten_cuda(const float* attn, float* out, int T, int D) {
    const int64_t n = (int64_t) T * D;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / D), c = (int) (i % D);
        const int h = c / kSanmHd, d = c % kSanmHd;
        out[i] = attn[((size_t) h * T + t) * kSanmHd + d];
    }
}

__global__ void k_x_attn_cuda(const float* x, const float* ao, const float* r, float* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) y[i] = x[i] + ao[i] + r[i];
}

__global__ void k_x_ffn_cuda(const float* x, const float* z, float* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) y[i] = x[i] + z[i];
}

__global__ void k_fsq_cuda(const float* z, int32_t* tokens, int rows) {
    const int t = blockIdx.x;
    if (t >= rows) return;
    int32_t id = 0, mul = 1;
    for (int j = 0; j < kSanmFsq; ++j) {
        const float a = 0.999f * tanhf(z[(size_t) t * kSanmFsq + j]);
        const int digit = (int) nearbyintf(a) + 1;
        id += digit * mul;
        mul *= 3;
    }
    tokens[t] = id;
}

inline bool act_cuda(float* x, int64_t n, Act act, cudaStream_t stream, std::string& err) {
    if (n <= 0) return true;
    k_act_f32<<<blocks_1d(n), 256, 0, stream>>>(x, n, (int) act);
    return launch_ok(err);
}

inline bool bn_cuda(const float* x, const float* gamma, const float* beta, const float* mean, const float* var,
                    float* y, int C, int64_t S, bool relu, cudaStream_t stream, std::string& err) {
    const int64_t n = (int64_t) C * S;
    k_bn_ct_cuda<<<blocks_1d(n), 256, 0, stream>>>(x, gamma, beta, mean, var, y, C, S, relu ? 1 : 0, kCampEps);
    return launch_ok(err);
}

// All conv1d calls in the two references use symmetric padding.
inline bool conv1d_cuda(const float* x, const float* w, const float* b, float* y, int Cin, int Cout, int Lin, int K,
                        int groups, int stride, int pad, int dilation, cudaStream_t stream, std::string& err) {
    const int Lout = (Lin + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
    k_conv1d_f32<<<blocks_1d((int64_t) Cout * Lout), 256, 0, stream>>>(
        x, w, b, y, Cin, Cout, Lin, K, groups, stride, pad, dilation);
    return launch_ok(err);
}

inline bool conv2d_cuda(const float* x, const float* w, const float* b, float* y, int Cin, int H, int W, int Cout,
                        int K, int sh, int sw, int pad, cudaStream_t stream, std::string& err) {
    const int Ho = (H + 2 * pad - K) / sh + 1, Wo = (W + 2 * pad - K) / sw + 1;
    k_conv2d_cuda<<<blocks_1d((int64_t) Cout * Ho * Wo), 256, 0, stream>>>(
        x, Cin, H, W, w, b, y, Cout, Ho, Wo, K, sh, sw, pad);
    return launch_ok(err);
}

// X [Cin,L] and Y [Cout,L] are channel-major; W is [Cout,Cin]. This is the cuBLAS form of a 1x1 conv1d.
inline bool conv1x1_ct_cuda(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int Cin,
                            int Cout, int L, cudaStream_t stream, std::string& err) {
    CB_CUDA(cublasSetStream(handle, stream));
    const float alpha = 1.f, beta = 0.f;
    CB_CUDA(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, L, Cout, Cin, &alpha, x, L, w, Cin, &beta, y, L));
    if (b) {
        k_add_bias_ct_cuda<<<blocks_1d((int64_t) Cout * L), 256, 0, stream>>>(y, b, Cout, L);
        if (!launch_ok(err)) return false;
    }
    return true;
}

inline bool linear_row_cuda(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int M,
                            int K, int N, cudaStream_t stream, std::string& err) {
    if (!linear_f32(handle, x, w, y, M, K, N, stream, err)) return false;
    if (b) {
        dim3 grid((unsigned) ((N + 255) / 256), (unsigned) M);
        k_add_bias_f32<<<grid, 256, 0, stream>>>(y, b, M, N);
        if (!launch_ok(err)) return false;
    }
    return true;
}

std::string onnx_conv(int id) { return "campp.onnx::Conv_" + std::to_string(id); }
std::string sanm_bn(int block, const char* leaf) {
    return "sanm.blocks." + std::to_string(block) + "." + leaf;
}

struct CamBuffers {
    Buf in, x, y, c1, c2, sc, h, next, u, bottleneck, local, ctx, gh, gate, mean, pool, stats, emb, out;
};

struct SanmBuffers {
    Buf in, c1, c2, x, xn, xa, ln, q, k, v, vt, fsmn, r, qh, kh, vh, attn, oflat, ao, u, z, tok;
};

bool cam_resnet_block(WeightBank& wb, CamBuffers& b, cudaStream_t stream, int C, int H, int W, int w_conv1,
                      int w_conv2, int w_short, int stride_h, std::string& err) {
    const float* w1 = wb.get(onnx_conv(w_conv1));
    const float* b1 = wb.get(onnx_conv(w_conv1 + 1));
    const float* w2 = wb.get(onnx_conv(w_conv2));
    const float* b2 = wb.get(onnx_conv(w_conv2 + 1));
    const float* ws = w_short >= 0 ? wb.get(onnx_conv(w_short)) : nullptr;
    const float* bs = w_short >= 0 ? wb.get(onnx_conv(w_short + 1)) : nullptr;
    if (!w1 || !b1 || !w2 || !b2 || (w_short >= 0 && (!ws || !bs))) {
        err = "campp_cuda: missing ResNet conv";
        return false;
    }
    if (w_short < 0 && stride_h != 1) {
        err = "campp_cuda: invalid identity ResNet shortcut";
        return false;
    }
    const int Ho = (H + 2 - 3) / stride_h + 1;
    if (!conv2d_cuda(b.x.f(), w1, b1, b.c1.f(), C, H, W, C, 3, stride_h, 1, 1, stream, err) ||
        !act_cuda(b.c1.f(), (int64_t) C * Ho * W, Act::Relu, stream, err) ||
        !conv2d_cuda(b.c1.f(), w2, b2, b.c2.f(), C, Ho, W, C, 3, 1, 1, 1, stream, err)) return false;
    if (ws && !conv2d_cuda(b.x.f(), ws, bs, b.sc.f(), C, H, W, C, 1, stride_h, 1, 0, stream, err)) return false;
    const float* shortcut = ws ? b.sc.f() : b.x.f();
    k_sum_relu_cuda<<<blocks_1d((int64_t) C * Ho * W), 256, 0, stream>>>(
        b.c2.f(), shortcut, b.y.f(), (int64_t) C * Ho * W);
    if (!launch_ok(err)) return false;
    b.x.swap(b.y);
    return true;
}

bool cam_projection(WeightBank& wb, CamBuffers& b, cublasHandle_t handle, cudaStream_t stream, const std::string& bn_base,
                    const std::string& weight_name, const std::string& bias_name, int C, int Cout, int L,
                    bool relu_after, std::string& err) {
    const float* gamma = wb.get(bn_base + ".weight");
    const float* beta = wb.get(bn_base + ".bias");
    const float* mean = wb.get(bn_base + ".running_mean");
    const float* var = wb.get(bn_base + ".running_var");
    const float* w = wb.get(weight_name);
    const float* bias = bias_name.empty() ? nullptr : wb.get(bias_name);
    if (!gamma || !beta || !mean || !var || !w || (!bias_name.empty() && !bias)) {
        err = "campp_cuda: missing transit projection";
        return false;
    }
    if (!bn_cuda(b.h.f(), gamma, beta, mean, var, b.u.f(), C, L, true, stream, err) ||
        !conv1x1_ct_cuda(handle, b.u.f(), w, bias, b.next.f(), C, Cout, L, stream, err)) return false;
    if (relu_after && !act_cuda(b.next.f(), (int64_t) Cout * L, Act::Relu, stream, err)) return false;
    b.h.swap(b.next);
    return true;
}

bool cam_layer(WeightBank& wb, CamBuffers& b, cublasHandle_t handle, cudaStream_t stream, int block, int j, int C,
               int L, std::string& err) {
    const std::string base = "campp.xvector.block" + std::to_string(block) + ".tdnnd" + std::to_string(j);
    const float* gamma = wb.get(base + ".nonlinear1.batchnorm.weight");
    const float* beta = wb.get(base + ".nonlinear1.batchnorm.bias");
    const float* mean = wb.get(base + ".nonlinear1.batchnorm.running_mean");
    const float* var = wb.get(base + ".nonlinear1.batchnorm.running_var");
    const int base_id = block == 1 ? 4462 : (block == 2 ? 4498 : 4570);
    const float* w1 = wb.get(onnx_conv(base_id + 3 * (j - 1)));
    const float* b1 = wb.get(onnx_conv(base_id + 3 * (j - 1) + 1));
    const float* wl = wb.get(base + ".cam_layer.linear_local.weight");
    const float* wg1 = wb.get(base + ".cam_layer.linear1.weight");
    const float* bg1 = wb.get(base + ".cam_layer.linear1.bias");
    const float* wg2 = wb.get(base + ".cam_layer.linear2.weight");
    const float* bg2 = wb.get(base + ".cam_layer.linear2.bias");
    if (!gamma || !beta || !mean || !var || !w1 || !b1 || !wl || !wg1 || !bg1 || !wg2 || !bg2) {
        err = "campp_cuda: missing CAM layer " + base;
        return false;
    }
    if (!bn_cuda(b.h.f(), gamma, beta, mean, var, b.u.f(), C, L, true, stream, err) ||
        !conv1x1_ct_cuda(handle, b.u.f(), w1, b1, b.bottleneck.f(), C, 128, L, stream, err) ||
        !act_cuda(b.bottleneck.f(), (int64_t) 128 * L, Act::Relu, stream, err)) return false;
    const int dil = block == 1 ? 1 : 2;
    if (!conv1d_cuda(b.bottleneck.f(), wl, nullptr, b.local.f(), 128, 32, L, 3, 1, 1, dil, dil, stream, err)) return false;

    const int P = (L + 99) / 100;
    k_cam_mean_cuda<<<128, 256, 0, stream>>>(b.bottleneck.f(), b.mean.f(), 128, L);
    k_cam_pool_cuda<<<128 * P, 256, 0, stream>>>(b.bottleneck.f(), b.pool.f(), 128, L, P);
    k_cam_ctx_cuda<<<blocks_1d((int64_t) 128 * L), 256, 0, stream>>>(
        b.mean.f(), b.pool.f(), b.ctx.f(), 128, L, P);
    if (!launch_ok(err)) return false;
    if (!conv1x1_ct_cuda(handle, b.ctx.f(), wg1, bg1, b.gh.f(), 128, 64, L, stream, err) ||
        !act_cuda(b.gh.f(), (int64_t) 64 * L, Act::Relu, stream, err) ||
        !conv1x1_ct_cuda(handle, b.gh.f(), wg2, bg2, b.gate.f(), 64, 32, L, stream, err) ||
        !act_cuda(b.gate.f(), (int64_t) 32 * L, Act::Sigmoid, stream, err)) return false;
    k_cam_concat_cuda<<<blocks_1d((int64_t) (C + 32) * L), 256, 0, stream>>>(
        b.h.f(), b.local.f(), b.gate.f(), b.next.f(), C, L);
    if (!launch_ok(err)) return false;
    b.h.swap(b.next);
    return true;
}

}  // namespace

bool campp_forward_cuda(Model& m, const float* fbank, int frames, std::vector<float>& embedding, std::string& err) {
    err.clear();
    if (frames <= 0) {
        err = "campp: empty fbank";
        return false;
    }
    if (frames < 3) {
        err = "campp_cuda: at least 3 fbank frames required for sample statistics";
        return false;
    }
    CudaContext ctx;
    if (!ctx.init(err)) return false;
    WeightBank wb(m, ctx.stream, "campp_cuda", err);
    CamBuffers b;
    const int L = (frames - 1) / 2 + 1;
    const int P = (L + 99) / 100;
    const size_t max2 = (size_t) 32 * 80 * frames * sizeof(float);
    const size_t max1 = (size_t) 1024 * L * sizeof(float);
    if (!b.in.ensure((size_t) 80 * frames * sizeof(float), err) || !b.x.ensure(max2, err) || !b.y.ensure(max2, err) ||
        !b.c1.ensure(max2, err) || !b.c2.ensure(max2, err) || !b.sc.ensure(max2, err) ||
        !b.h.ensure(max1, err) || !b.next.ensure(max1, err) || !b.u.ensure(max1, err) ||
        !b.bottleneck.ensure((size_t) 128 * L * sizeof(float), err) ||
        !b.local.ensure((size_t) 32 * L * sizeof(float), err) ||
        !b.ctx.ensure((size_t) 128 * L * sizeof(float), err) ||
        !b.gh.ensure((size_t) 64 * L * sizeof(float), err) ||
        !b.gate.ensure((size_t) 32 * L * sizeof(float), err) || !b.mean.ensure(128 * sizeof(float), err) ||
        !b.pool.ensure((size_t) 128 * P * sizeof(float), err) || !b.stats.ensure(1024 * sizeof(float), err) ||
        !b.emb.ensure(192 * sizeof(float), err) || !b.out.ensure(192 * sizeof(float), err)) return false;

    CK_CUDA(cudaMemcpyAsync(b.in.f(), fbank, (size_t) frames * 80 * sizeof(float), cudaMemcpyHostToDevice, ctx.stream));
    k_fbank_chw_cuda<<<blocks_1d((int64_t) 80 * frames), 256, 0, ctx.stream>>>(b.in.f(), b.x.f(), frames);
    if (!launch_ok(err)) return false;

    const float* hw = wb.get(onnx_conv(4423)), *hb = wb.get(onnx_conv(4424));
    if (!hw || !hb) {
        err = "campp_cuda: missing head conv";
        return false;
    }
    if (!conv2d_cuda(b.x.f(), hw, hb, b.y.f(), 1, 80, frames, 32, 3, 1, 1, 1, ctx.stream, err) ||
        !act_cuda(b.y.f(), (int64_t) 32 * 80 * frames, Act::Relu, ctx.stream, err)) return false;
    b.x.swap(b.y);

    struct Res { int c1, c2, sc, sh; };
    const Res blocks[4] = {{4426, 4429, 4432, 2}, {4435, 4438, -1, 1},
                           {4441, 4444, 4447, 2}, {4450, 4453, -1, 1}};
    int H = 80, W = frames;
    for (const Res& r : blocks) {
        if (!cam_resnet_block(wb, b, ctx.stream, 32, H, W, r.c1, r.c2, r.sc, r.sh, err)) return false;
        H = (H + 2 - 3) / r.sh + 1;
    }
    const int Ho = (H + 2 - 3) / 2 + 1;
    const float* fw = wb.get(onnx_conv(4456)), *fb = wb.get(onnx_conv(4457));
    if (!fw || !fb) {
        err = "campp_cuda: missing final head conv";
        return false;
    }
    if (!conv2d_cuda(b.x.f(), fw, fb, b.y.f(), 32, H, W, 32, 3, 2, 1, 1, ctx.stream, err) ||
        !act_cuda(b.y.f(), (int64_t) 32 * Ho * W, Act::Relu, ctx.stream, err)) return false;
    b.x.swap(b.y);

    const int T = W;
    const float* tdw = wb.get(onnx_conv(4459)), *tdb = wb.get(onnx_conv(4460));
    if (!tdw || !tdb) {
        err = "campp_cuda: missing initial TDNN";
        return false;
    }
    if (!conv1d_cuda(b.x.f(), tdw, tdb, b.h.f(), 320, 128, T, 5, 1, 2, 2, 1, ctx.stream, err) ||
        !act_cuda(b.h.f(), (int64_t) 128 * L, Act::Relu, ctx.stream, err)) return false;

    const int counts[3] = {12, 24, 16};
    int C = 128;
    for (int block = 1; block <= 3; ++block) {
        if (block > 1) {
            const std::string tbase = "campp.xvector.transit" + std::to_string(block - 1);
            const int Cin = C, Cout = block == 2 ? 256 : 512;
            if (!cam_projection(wb, b, ctx.handle, ctx.stream, tbase + ".nonlinear.batchnorm",
                                tbase + ".linear.weight", "", Cin, Cout, L, false, err)) return false;
            C = Cout;
        }
        for (int j = 1; j <= counts[block - 1]; ++j) {
            if (!cam_layer(wb, b, ctx.handle, ctx.stream, block, j, C, L, err)) return false;
            C += 32;
        }
    }
    if (!cam_projection(wb, b, ctx.handle, ctx.stream, "campp.xvector.transit3.nonlinear.batchnorm",
                        onnx_conv(4618), onnx_conv(4619), C, 512, L, true, err)) return false;
    C = 512;

    k_cam_stats_cuda<<<C, 256, 0, ctx.stream>>>(b.h.f(), b.stats.f(), C, L);
    if (!launch_ok(err)) return false;
    const float* dw = wb.get("campp.xvector.dense.linear.weight");
    const float* dmean = wb.get("campp.xvector.dense.nonlinear.batchnorm.running_mean");
    const float* dvar = wb.get("campp.xvector.dense.nonlinear.batchnorm.running_var");
    if (!dw || !dmean || !dvar) {
        err = "campp_cuda: missing dense projection or batchnorm";
        return false;
    }
    if (!conv1x1_ct_cuda(ctx.handle, b.stats.f(), dw, nullptr, b.emb.f(), C * 2, 192, 1, ctx.stream, err) ||
        !bn_cuda(b.emb.f(), nullptr, nullptr, dmean, dvar, b.out.f(), 192, 1, false, ctx.stream, err)) return false;
    embedding.resize(192);
    CK_CUDA(cudaMemcpyAsync(embedding.data(), b.out.f(), 192 * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream));
    CK_CUDA(cudaStreamSynchronize(ctx.stream));
    return true;
}

bool sanm_forward_cuda(Model& m, const float* whisper_mel, int T, std::vector<int32_t>& tokens, std::string& err) {
    err.clear();
    if (T <= 0) {
        err = "sanm: empty mel";
        return false;
    }
    const int T1 = (T + 1) / 2, T2 = (T1 + 1) / 2;
    if (T2 > 2048) {
        err = "sanm_cuda: rotary table has only 2048 positions";
        return false;
    }
    CudaContext ctx;
    if (!ctx.init(err)) return false;
    WeightBank wb(m, ctx.stream, "sanm_cuda", err);
    SanmBuffers b;
    auto ensure_rows = [&](Buf& p, int channels) { return p.ensure((size_t) channels * T2 * sizeof(float), err); };
    if (!b.in.ensure((size_t) 128 * T * sizeof(float), err) ||
        !b.c1.ensure((size_t) kSanmD * T1 * sizeof(float), err) || !ensure_rows(b.c2, kSanmD) ||
        !ensure_rows(b.x, kSanmD) || !ensure_rows(b.xn, kSanmD) || !ensure_rows(b.xa, kSanmD) ||
        !ensure_rows(b.ln, kSanmD) || !ensure_rows(b.q, kSanmD) || !ensure_rows(b.k, kSanmD) ||
        !ensure_rows(b.v, kSanmD) || !ensure_rows(b.vt, kSanmD) || !ensure_rows(b.fsmn, kSanmD) ||
        !ensure_rows(b.r, kSanmD) || !ensure_rows(b.qh, kSanmD) || !ensure_rows(b.kh, kSanmD) ||
        !ensure_rows(b.vh, kSanmD) || !ensure_rows(b.attn, kSanmD) || !ensure_rows(b.oflat, kSanmD) ||
        !ensure_rows(b.ao, kSanmD) || !b.u.ensure((size_t) T2 * kSanmFF * sizeof(float), err) ||
        !ensure_rows(b.z, kSanmD) || !b.tok.ensure((size_t) T2 * sizeof(int32_t), err)) return false;

    CK_CUDA(cudaMemcpyAsync(b.in.f(), whisper_mel, (size_t) 128 * T * sizeof(float), cudaMemcpyHostToDevice, ctx.stream));
    const float* w1 = wb.get("sanm.conv1.weight"), *b1 = wb.get("sanm.conv1.bias");
    const float* w2 = wb.get("sanm.conv2.weight"), *b2 = wb.get("sanm.conv2.bias");
    if (!w1 || !b1 || !w2 || !b2) {
        err = "sanm_cuda: missing stem convolution";
        return false;
    }
    if (!conv1d_cuda(b.in.f(), w1, b1, b.c1.f(), 128, kSanmD, T, 3, 1, 2, 1, 1, ctx.stream, err) ||
        !act_cuda(b.c1.f(), (int64_t) kSanmD * T1, Act::GeluErf, ctx.stream, err) ||
        !conv1d_cuda(b.c1.f(), w2, b2, b.c2.f(), kSanmD, kSanmD, T1, 3, 1, 2, 1, 1, ctx.stream, err) ||
        !act_cuda(b.c2.f(), (int64_t) kSanmD * T2, Act::GeluErf, ctx.stream, err)) return false;
    k_ct_to_rt_cuda<<<blocks_1d((int64_t) T2 * kSanmD), 256, 0, ctx.stream>>>(
        b.c2.f(), b.x.f(), T2, kSanmD);
    if (!launch_ok(err)) return false;

    const float* cos_t = wb.get("sanm.rotary.cos"), *sin_t = wb.get("sanm.rotary.sin");
    if (!cos_t || !sin_t) {
        err = "sanm_cuda: missing rotary tables";
        return false;
    }

    for (int block = 0; block < 6; ++block) {
        const float* ln_g = wb.get(sanm_bn(block, "attn_ln.weight"));
        const float* ln_b = wb.get(sanm_bn(block, "attn_ln.bias"));
        const float* qw = wb.get(sanm_bn(block, "attn.query.weight"), true);
        const float* qb = wb.get(sanm_bn(block, "attn.query.in0"));
        const float* kw = wb.get(sanm_bn(block, "attn.key.weight"), true);
        const float* vw = wb.get(sanm_bn(block, "attn.value.weight"), true);
        const float* vb = wb.get(sanm_bn(block, "attn.value.in0"));
        const float* ow = wb.get(sanm_bn(block, "attn.out.weight"), true);
        const float* ob = wb.get(sanm_bn(block, "attn.out.in0"));
        const float* fw = wb.get(sanm_bn(block, "attn.fsmn_block.weight"));
        const float* ml_g = wb.get(sanm_bn(block, "mlp_ln.weight"));
        const float* ml_b = wb.get(sanm_bn(block, "mlp_ln.bias"));
        const float* mw1 = wb.get(sanm_bn(block, "mlp.mlp.0.weight"), true);
        const float* mb1 = wb.get(sanm_bn(block, "mlp.mlp.0.in0"));
        const float* mw2 = wb.get(sanm_bn(block, "mlp.mlp.2.weight"), true);
        const float* mb2 = wb.get(sanm_bn(block, "mlp.mlp.2.in0"));
        if (!ln_g || !ln_b || !qw || !qb || !kw || !vw || !vb || !ow || !ob || !fw || !ml_g || !ml_b || !mw1 ||
            !mb1 || !mw2 || !mb2) return false;

        k_layernorm_f32<<<T2, 128, 0, ctx.stream>>>(b.x.f(), ln_g, ln_b, b.ln.f(), T2, kSanmD, kSanmEps);
        if (!launch_ok(err) ||
            !linear_row_cuda(ctx.handle, b.ln.f(), qw, qb, b.q.f(), T2, kSanmD, kSanmD, ctx.stream, err) ||
            !linear_row_cuda(ctx.handle, b.ln.f(), kw, nullptr, b.k.f(), T2, kSanmD, kSanmD, ctx.stream, err) ||
            !linear_row_cuda(ctx.handle, b.ln.f(), vw, vb, b.v.f(), T2, kSanmD, kSanmD, ctx.stream, err)) return false;

        k_rt_to_ct_cuda<<<blocks_1d((int64_t) T2 * kSanmD), 256, 0, ctx.stream>>>(
            b.v.f(), b.vt.f(), T2, kSanmD);
        if (!launch_ok(err) ||
            !conv1d_cuda(b.vt.f(), fw, nullptr, b.fsmn.f(), kSanmD, kSanmD, T2, 31, kSanmD, 1, 15, 1,
                         ctx.stream, err)) return false;
        k_fsmn_residual_cuda<<<blocks_1d((int64_t) T2 * kSanmD), 256, 0, ctx.stream>>>(
            b.fsmn.f(), b.v.f(), b.r.f(), T2, kSanmD);
        k_sanm_rope_cuda<<<blocks_1d((int64_t) kSanmHeads * T2 * kSanmHd), 256, 0, ctx.stream>>>(
            b.q.f(), b.k.f(), b.v.f(), cos_t, sin_t, b.qh.f(), b.kh.f(), b.vh.f(), T2, kSanmD);
        if (!launch_ok(err)) return false;
        k_attention_f32<<<(unsigned) (kSanmHeads * T2), 128, (size_t) T2 * sizeof(float), ctx.stream>>>(
            b.qh.f(), b.kh.f(), b.vh.f(), (const float*) nullptr, b.attn.f(), 1, kSanmHeads, T2, kSanmHd, 0.125f);
        if (!launch_ok(err)) return false;
        k_attn_flatten_cuda<<<blocks_1d((int64_t) T2 * kSanmD), 256, 0, ctx.stream>>>(
            b.attn.f(), b.oflat.f(), T2, kSanmD);
        if (!launch_ok(err) ||
            !linear_row_cuda(ctx.handle, b.oflat.f(), ow, ob, b.ao.f(), T2, kSanmD, kSanmD, ctx.stream, err)) return false;
        k_x_attn_cuda<<<blocks_1d((int64_t) T2 * kSanmD), 256, 0, ctx.stream>>>(
            b.x.f(), b.ao.f(), b.r.f(), b.xa.f(), (int64_t) T2 * kSanmD);
        if (!launch_ok(err)) return false;

        k_layernorm_f32<<<T2, 128, 0, ctx.stream>>>(b.xa.f(), ml_g, ml_b, b.ln.f(), T2, kSanmD, kSanmEps);
        if (!launch_ok(err) ||
            !linear_row_cuda(ctx.handle, b.ln.f(), mw1, mb1, b.u.f(), T2, kSanmD, kSanmFF, ctx.stream, err) ||
            !act_cuda(b.u.f(), (int64_t) T2 * kSanmFF, Act::GeluErf, ctx.stream, err) ||
            !linear_row_cuda(ctx.handle, b.u.f(), mw2, mb2, b.z.f(), T2, kSanmFF, kSanmD, ctx.stream, err)) return false;
        k_x_ffn_cuda<<<blocks_1d((int64_t) T2 * kSanmD), 256, 0, ctx.stream>>>(
            b.xa.f(), b.z.f(), b.xn.f(), (int64_t) T2 * kSanmD);
        if (!launch_ok(err)) return false;
        b.x.swap(b.xn);
    }

    const float* pw = wb.get("sanm.quantizer.project_in.weight", true);
    const float* pb = wb.get("sanm.quantizer.project_in.bias");
    if (!pw || !pb) return false;
    if (!linear_row_cuda(ctx.handle, b.x.f(), pw, pb, b.z.f(), T2, kSanmD, kSanmFsq, ctx.stream, err)) return false;
    k_fsq_cuda<<<T2, 1, 0, ctx.stream>>>(b.z.f(), b.tok.i32(), T2);
    if (!launch_ok(err)) return false;
    tokens.resize((size_t) T2);
    CK_CUDA(cudaMemcpyAsync(tokens.data(), b.tok.i32(), (size_t) T2 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                            ctx.stream));
    CK_CUDA(cudaStreamSynchronize(ctx.stream));
    return true;
}

}  // namespace basalt::models::cosyvoice2

