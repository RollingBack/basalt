// src/models/cosyvoice2/hift_cuda.cu - CosyVoice2 HiFT generator on CUDA.
// The calibrated Philox draws stay on the host; SineGen2, the network, STFT and ISTFT use device tensors.
#include "model.hpp"
#include "cuda_kernels.cuh"
#include "rng.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int MEL = 80, BASE = 512, NHARM = 9, NFFT = 16, HOP = 4;

bool check_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("hift_cuda: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool check_cublas(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string("hift_cuda: ") + what + ": cublas status " + std::to_string((int) s);
    return false;
}

bool ensure_floats(Buf& b, int64_t n, std::string& err) {
    if (n < 0 || (uint64_t) n > (uint64_t) std::numeric_limits<size_t>::max() / sizeof(float)) {
        err = "hift_cuda: tensor size overflow";
        return false;
    }
    return b.ensure((size_t) n * sizeof(float), err);
}

bool upload(const float* src, Buf& dst, int64_t n, cudaStream_t stream, std::string& err) {
    if (!src) { err = "hift_cuda: null host input"; return false; }
    if (!ensure_floats(dst, n, err)) return false;
    return check_cuda(cudaMemcpyAsync(dst.f(), src, (size_t) n * sizeof(float), cudaMemcpyHostToDevice, stream),
                      "host to device copy", err);
}

bool download(const Buf& src, float* dst, int64_t n, cudaStream_t stream, std::string& err) {
    if (!dst) { err = "hift_cuda: null host output"; return false; }
    return check_cuda(cudaMemcpyAsync(dst, src.f(), (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, stream),
                      "device to host copy", err);
}

#define HIFT_LAUNCH(...)                                                                                               \
    do {                                                                                                               \
        __VA_ARGS__;                                                                                                   \
        if (!check_cuda(cudaGetLastError(), "kernel launch", err)) return false;                                        \
    } while (0)

struct CudaContext {
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    ~CudaContext() {
        if (handle) cublasDestroy(handle);
        if (stream) {
            tls_cuda_stream_slot() = nullptr;
            cudaStreamDestroy(stream);
        }
    }
};

struct DeviceWeights {
    std::unordered_map<std::string, Buf*> values;
    ~DeviceWeights() {
        for (auto& entry : values) delete entry.second;
    }

    const float* get(Model& m, const std::string& name, int64_t n, cudaStream_t stream, std::string& err) {
        auto it = values.find(name);
        if (it != values.end()) return it->second->f();
        const float* host = m.w(name);
        if (!host) { err = "hift: missing " + name; return nullptr; }
        const TensorInfo* info = m.info(name);
        if (info) {
            int64_t available = (int64_t) (info->bytes / sizeof(float));
            if (info->bytes == 0) {
                available = 1;
                for (int64_t d : info->shape) available *= d;
            }
            if (available < n) { err = "hift: truncated " + name; return nullptr; }
        }
        Buf* b = new Buf;
        if (!upload(host, *b, n, stream, err)) { delete b; return nullptr; }
        values.emplace(name, b);
        return b->f();
    }
};

struct Workspace {
    Buf mel, x, y, xt, t1, t2, acc, sd;
    Buf f0, f0up, rd, rd_down, phase, pup;
    Buf sine_waves, sine_noise, sine_uv, noise_amp, raw, source, rand_ini;
    Buf s_stft, post, real, imag, frames, audio;

    bool prepare(int Tm, int L, std::string& err) {
        const int64_t base = 480LL * Tm;
        if (Tm <= 0 || L <= 0 || (int64_t) L < base || (int64_t) L > base + 3 ||
            (int64_t) Tm * 480 > std::numeric_limits<int>::max() || L > std::numeric_limits<int>::max() - 255) {
            err = "hift_cuda: invalid mel/source geometry";
            return false;
        }
        const int64_t N = 1 + (int64_t) L / HOP;
        const int64_t Tpost = 120LL * Tm + 1;
        const int64_t max_x = std::max<int64_t>((int64_t) BASE * Tm, 64 * Tpost);
        return ensure_floats(mel, (int64_t) MEL * Tm, err) &&
               ensure_floats(x, max_x, err) && ensure_floats(y, max_x, err) &&
               ensure_floats(xt, max_x, err) && ensure_floats(t1, max_x, err) &&
               ensure_floats(t2, max_x, err) && ensure_floats(acc, max_x, err) &&
               ensure_floats(sd, max_x, err) && ensure_floats(f0, Tm, err) &&
               ensure_floats(f0up, L, err) && ensure_floats(rd, (int64_t) NHARM * L, err) &&
               ensure_floats(rd_down, (int64_t) NHARM * Tm, err) &&
               ensure_floats(phase, (int64_t) NHARM * Tm, err) &&
               ensure_floats(pup, (int64_t) NHARM * L, err) &&
               ensure_floats(sine_waves, (int64_t) L * NHARM, err) &&
               ensure_floats(sine_noise, (int64_t) L * NHARM, err) &&
               ensure_floats(sine_uv, L, err) && ensure_floats(noise_amp, L, err) &&
               ensure_floats(raw, (int64_t) NHARM * L, err) && ensure_floats(source, L, err) &&
               ensure_floats(rand_ini, NHARM, err) && ensure_floats(s_stft, 2 * (int64_t) NHARM * N, err) &&
               ensure_floats(post, 2 * (int64_t) NHARM * Tpost, err) &&
               ensure_floats(real, (int64_t) NHARM * Tpost, err) &&
               ensure_floats(imag, (int64_t) NHARM * Tpost, err) &&
               ensure_floats(frames, NFFT * N, err) && ensure_floats(audio, L, err);
    }
};

struct HiftCuda {
    CudaContext ctx;
    DeviceWeights weights;
    Workspace ws;

    bool init(std::string& err) {
        if (!check_cuda(cudaStreamCreate(&ctx.stream), "stream create", err)) return false;
        tls_cuda_stream_slot() = ctx.stream;
        return check_cublas(cublasCreate(&ctx.handle), "cublas create", err);
    }
    bool prepare(int Tm, int L, std::string& err) { return ws.prepare(Tm, L, err); }
    ~HiftCuda() { if (ctx.stream) cudaStreamSynchronize(ctx.stream); }
};

__global__ void k_hift_f0up_f32(const float* f0, float* f0up, int L) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < L;
         i += (int64_t) gridDim.x * blockDim.x) f0up[i] = f0[i / 480];
}

__global__ void k_hift_rad_f32(const float* f0up, const float* rand_ini, float* rd, int L) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) NHARM * L;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx % L), h = (int) (idx / L);
        float v = fmodf(f0up[t] * (float) (h + 1) / 24000.f, 1.f);
        if (v < 0.f) v += 1.f;
        if (t == 0) v += rand_ini[h];
        rd[idx] = v;
    }
}

__global__ void k_hift_interp_f32(const float* x, float* y, int rows, int Lin, int Lout) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) rows * Lout;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / Lout), o = (int) (idx % Lout);
        const double scale = (double) Lin / (double) Lout;
        double src = ((double) o + 0.5) * scale - 0.5;
        if (src < 0.0) src = 0.0;
        if (src > Lin - 1) src = Lin - 1;
        const int i0 = (int) src;
        const int i1 = i0 + 1 < Lin ? i0 + 1 : Lin - 1;
        const float f = (float) (src - i0);
        const float* xp = x + (size_t) r * Lin;
        y[idx] = xp[i0] * (1.f - f) + xp[i1] * f;
    }
}

__global__ void k_hift_phase_f32(const float* rd_down, float* phase, int Tm) {
    const int h = blockIdx.x;
    if (threadIdx.x != 0) return;
    float acc = 0.f;
    for (int t = 0; t < Tm; ++t) {
        acc += rd_down[(size_t) h * Tm + t];
        phase[(size_t) h * Tm + t] = acc * (2.f * kCudaPi);
    }
}

__global__ void k_hift_mul_f32(float* x, float v, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) x[i] *= v;
}

__global__ void k_hift_uv_f32(const float* f0up, float* uv, float* noise_amp, int L) {
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < L;
         t += (int64_t) gridDim.x * blockDim.x) {
        uv[t] = f0up[t] > 10.f ? 1.f : 0.f;
        noise_amp[t] = uv[t] * 0.003f + (1.f - uv[t]) * (0.1f / 3.f);
    }
}

__global__ void k_hift_sine_f32(const float* pup, const float* raw, const float* uv, const float* noise_amp,
                                float* waves, float* noise, int L) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) L * NHARM;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / NHARM), h = (int) (idx % NHARM);
        const float n = noise_amp[t] * raw[(size_t) h * L + t];
        const float s = 0.1f * sinf(pup[(size_t) h * L + t]);
        noise[idx] = n;
        waves[idx] = s * uv[t] + n;
    }
}

__global__ void k_hift_f0_finish_f32(float* f0, const float* bias, int Tm) {
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < Tm;
         t += (int64_t) gridDim.x * blockDim.x) f0[t] = fabsf(f0[t] + bias[0]);
}

__global__ void k_hift_source_finish_f32(float* source, const float* bias, int L) {
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < L;
         t += (int64_t) gridDim.x * blockDim.x) source[t] = tanhf(source[t] + bias[0]);
}

__device__ float hift_reflect_at(const float* x, int n, int i) {
    if (n <= 1) return x[0];
    const int period = 2 * n - 2;
    i %= period;
    if (i < 0) i += period;
    if (i >= n) i = period - i;
    return x[i];
}

__device__ void hift_fft16(float* re, float* im, bool inverse) {
    for (int i = 1, j = 0; i < NFFT; ++i) {
        int bit = NFFT >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            const float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= NFFT; len <<= 1) {
        const double ang = sign * 2.0 * (double) kCudaPi / (double) len;
        const float wr = (float) cos(ang), wi = (float) sin(ang);
        for (int i = 0; i < NFFT; i += len) {
            float wrj = 1.f, wij = 0.f;
            for (int j = 0; j < len / 2; ++j) {
                const int a = i + j, b = a + len / 2;
                const float vr = re[b], vi = im[b];
                const float tr = vr * wrj - vi * wij;
                const float ti = vr * wij + vi * wrj;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                const float nwr = wrj * wr - wij * wi;
                const float nwi = wrj * wi + wij * wr;
                wrj = nwr;
                wij = nwi;
            }
        }
    }
    if (inverse) {
        for (int i = 0; i < NFFT; ++i) {
            re[i] /= (float) NFFT;
            im[i] /= (float) NFFT;
        }
    }
}

__device__ float hift_hann(int i) {
    return 0.5f - 0.5f * cosf(2.f * kCudaPi * (float) i / 16.f);
}

__global__ void k_hift_stft16_f32(const float* source, float* s_stft, int L, int N) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    float re[NFFT] = {}, im[NFFT] = {};
    for (int i = 0; i < NFFT; ++i) {
        const int pos = t * HOP - 8 + i;
        re[i] = hift_reflect_at(source, L, pos) * hift_hann(i);
    }
    hift_fft16(re, im, false);
    for (int k = 0; k < NHARM; ++k) {
        s_stft[(size_t) k * N + t] = re[k];
        s_stft[(size_t) (NHARM + k) * N + t] = im[k];
    }
}

__global__ void k_hift_istft16_frames_f32(const float* real, const float* imag, float* frames, int N) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    float re[NFFT] = {}, im[NFFT] = {};
    re[0] = real[t];
    im[0] = imag[t];
    for (int k = 1; k < 8; ++k) {
        re[k] = real[(size_t) k * N + t];
        im[k] = imag[(size_t) k * N + t];
        re[NFFT - k] = re[k];
        im[NFFT - k] = -im[k];
    }
    re[8] = real[(size_t) 8 * N + t];
    im[8] = imag[(size_t) 8 * N + t];
    hift_fft16(re, im, true);
    for (int i = 0; i < NFFT; ++i) frames[(size_t) t * NFFT + i] = re[i];
}

__global__ void k_hift_istft16_out_f32(const float* frames, float* audio, int L, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= L) return;
    const int i = n + 8;
    float buffer = 0.f, env = 0.f;
    const int last = i / HOP < N - 1 ? i / HOP : N - 1;
    int first = i / HOP - 4;
    if (first < 0) first = 0;
    for (int t = first; t <= last; ++t) {
        const int j = i - t * HOP;
        if (j < 0 || j >= NFFT) continue;
        const float w = hift_hann(j);
        buffer += frames[(size_t) t * NFFT + j] * w;
        env += w * w;
    }
    audio[n] = env > 1e-11f ? buffer / env : 0.f;
}

__global__ void k_hift_clamp_f32(float* x, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) x[i] = fmaxf(-0.99f, fminf(0.99f, x[i]));
}

__global__ void k_hift_add_f32(float* x, const float* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) x[i] += y[i];
}

__global__ void k_hift_average3_f32(float* x, const float* acc, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) x[i] = acc[i] / 3.f;
}

__global__ void k_hift_reflect_pad_f32(const float* x, float* y, int C, int T) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) C * (T + 1);
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx % (T + 1)), c = (int) (idx / (T + 1));
        y[(size_t) c * (T + 1) + t] = t == 0 ? x[(size_t) c * T + 1] : x[(size_t) c * T + t - 1];
    }
}

__global__ void k_hift_post_f32(const float* post, float* real, float* imag, int N) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) NHARM * N;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const float mag = fminf(expf(post[idx]), 100.f);
        const float phase = sinf(post[(size_t) NHARM * N + idx]);
        real[idx] = mag * cosf(phase);
        imag[idx] = mag * sinf(phase);
    }
}

bool conv1d_cuda(const float* x, const float* w, const float* b, float* y, int Cin, int Cout, int Lin, int K,
                 int stride, int pad, int dilation, cudaStream_t stream, std::string& err) {
    const int Lout = (Lin + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
    if (Lout <= 0) { err = "hift_cuda: invalid convolution geometry"; return false; }
    const int64_t n = (int64_t) Cout * Lout;
    HIFT_LAUNCH(k_conv1d_f32<<<(int) ((n + 255) / 256), 256, 0, stream>>>(
        x, w, b, y, Cin, Cout, Lin, K, 1, stride, pad, dilation));
    return true;
}

bool conv_transpose_cuda(const float* x, const float* w, const float* b, float* y, int Cin, int Cout, int Lin,
                         int K, int stride, int pad, cudaStream_t stream, std::string& err) {
    const int Lout = (Lin - 1) * stride - 2 * pad + K;
    if (Lout <= 0) { err = "hift_cuda: invalid transposed convolution geometry"; return false; }
    const int64_t n = (int64_t) Cout * Lout;
    HIFT_LAUNCH(k_conv_transpose1d_f32<<<(int) ((n + 255) / 256), 256, 0, stream>>>(
        x, w, b, y, Cin, Cout, Lin, K, stride, pad));
    return true;
}

bool resblock_cuda(HiftCuda& c, Model& m, const std::string& prefix, float* x, int C, int T, int k,
                   std::string& err) {
    const int dil[3] = {1, 3, 5};
    const int64_t n = (int64_t) C * T;
    float* xt = c.ws.xt.f(), *t1 = c.ws.t1.f(), *t2 = c.ws.t2.f();
    for (int j = 0; j < 3; ++j) {
        const std::string p = prefix + ".";
        const float* a1 = c.weights.get(m, p + "activations1." + std::to_string(j) + ".alpha", C, c.ctx.stream, err);
        const float* w1 = c.weights.get(m, p + "convs1." + std::to_string(j) + ".weight", (int64_t) C * C * k,
                                        c.ctx.stream, err);
        const float* b1 = c.weights.get(m, p + "convs1." + std::to_string(j) + ".bias", C, c.ctx.stream, err);
        const float* a2 = c.weights.get(m, p + "activations2." + std::to_string(j) + ".alpha", C, c.ctx.stream, err);
        const float* w2 = c.weights.get(m, p + "convs2." + std::to_string(j) + ".weight", (int64_t) C * C * k,
                                        c.ctx.stream, err);
        const float* b2 = c.weights.get(m, p + "convs2." + std::to_string(j) + ".bias", C, c.ctx.stream, err);
        if (!a1 || !w1 || !b1 || !a2 || !w2 || !b2) return false;
        if (!check_cuda(cudaMemcpyAsync(xt, x, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, c.ctx.stream),
                        "residual copy", err)) return false;
        HIFT_LAUNCH(k_snake_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(xt, n, C, T, a1));
        const int pad = dil[j] * (k - 1) / 2;
        if (!conv1d_cuda(xt, w1, b1, t1, C, C, T, k, 1, pad, dil[j], c.ctx.stream, err)) return false;
        HIFT_LAUNCH(k_snake_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(t1, n, C, T, a2));
        const int pad2 = (k - 1) / 2;
        if (!conv1d_cuda(t1, w2, b2, t2, C, C, T, k, 1, pad2, 1, c.ctx.stream, err)) return false;
        HIFT_LAUNCH(k_hift_add_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(x, t2, n));
    }
    return true;
}

bool f0_predictor_cuda(HiftCuda& c, Model& m, int Tm, HiftResult& out, std::string& err) {
    const float* w0 = c.weights.get(m, "hift.f0_predictor.condnet.0.weight", (int64_t) BASE * MEL * 3,
                                    c.ctx.stream, err);
    const float* b0 = c.weights.get(m, "hift.f0_predictor.condnet.0.bias", BASE, c.ctx.stream, err);
    if (!w0 || !b0) return false;
    if (!conv1d_cuda(c.ws.mel.f(), w0, b0, c.ws.x.f(), MEL, BASE, Tm, 3, 1, 1, 1, c.ctx.stream, err)) return false;
    for (int stage = 0; stage < 5; ++stage) {
        const int64_t n = (int64_t) BASE * Tm;
        HIFT_LAUNCH(k_act_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(c.ws.x.f(), n, 3));
        if (stage < 4) {
            const int index = 2 * stage + 2;
            const std::string p = "hift.f0_predictor.condnet." + std::to_string(index);
            const float* w = c.weights.get(m, p + ".weight", (int64_t) BASE * BASE * 3, c.ctx.stream, err);
            const float* b = c.weights.get(m, p + ".bias", BASE, c.ctx.stream, err);
            if (!w || !b) return false;
            if (!conv1d_cuda(c.ws.x.f(), w, b, c.ws.y.f(), BASE, BASE, Tm, 3, 1, 1, 1, c.ctx.stream, err))
                return false;
            c.ws.x.swap(c.ws.y);
        }
    }
    const float* cw = c.weights.get(m, "hift.f0_predictor.classifier.weight", BASE, c.ctx.stream, err);
    const float* cb = c.weights.get(m, "hift.f0_predictor.classifier.bias", 1, c.ctx.stream, err);
    if (!cw || !cb) return false;
    if (!check_cublas(cublasSetStream(c.ctx.handle, c.ctx.stream), "set stream", err)) return false;
    const float alpha = 1.f, beta = 0.f;
    // x [BASE,Tm] row-major is [Tm,BASE] column-major; this computes [1,Tm] = cw^T x.
    if (!check_cublas(cublasSgemm(c.ctx.handle, CUBLAS_OP_T, CUBLAS_OP_T, 1, Tm, BASE, &alpha, cw, BASE,
                                  c.ws.x.f(), Tm, &beta, c.ws.f0.f(), 1), "f0 classifier", err)) return false;
    HIFT_LAUNCH(k_hift_f0_finish_f32<<<(Tm + 255) / 256, 256, 0, c.ctx.stream>>>(c.ws.f0.f(), cb, Tm));
    out.f0.resize(Tm);
    return download(c.ws.f0, out.f0.data(), Tm, c.ctx.stream, err);
}

bool sinegen_cuda(HiftCuda& c, Model& m, CudaRng& rng, int Tm, int L, HiftResult& out, std::string& err) {
    const int64_t nup = L;
    HIFT_LAUNCH(k_hift_f0up_f32<<<(int) ((nup + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.f0.f(), c.ws.f0up.f(), L));

    std::vector<float> rand_ini(NHARM);
    rng.uniform(rand_ini.data(), NHARM);
    out.rand_ini.assign(rand_ini.begin(), rand_ini.end());
    rand_ini[0] = 0.f;
    std::vector<float> raw((size_t) NHARM * L);
    rng.normal(raw.data(), (int64_t) NHARM * L);
    if (!upload(rand_ini.data(), c.ws.rand_ini, NHARM, c.ctx.stream, err) ||
        !upload(raw.data(), c.ws.raw, (int64_t) NHARM * L, c.ctx.stream, err)) return false;

    const int64_t nrad = (int64_t) NHARM * L;
    HIFT_LAUNCH(k_hift_rad_f32<<<(int) ((nrad + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.f0up.f(), c.ws.rand_ini.f(), c.ws.rd.f(), L));
    HIFT_LAUNCH(k_hift_interp_f32<<<(int) (((int64_t) NHARM * Tm + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.rd.f(), c.ws.rd_down.f(), NHARM, L, Tm));
    HIFT_LAUNCH(k_hift_phase_f32<<<NHARM, 1, 0, c.ctx.stream>>>(c.ws.rd_down.f(), c.ws.phase.f(), Tm));
    HIFT_LAUNCH(k_hift_mul_f32<<<(int) (((int64_t) NHARM * Tm + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.phase.f(), 480.f, (int64_t) NHARM * Tm));
    HIFT_LAUNCH(k_hift_interp_f32<<<(int) ((nrad + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.phase.f(), c.ws.pup.f(), NHARM, Tm, L));
    HIFT_LAUNCH(k_hift_uv_f32<<<(int) ((nup + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.f0up.f(), c.ws.sine_uv.f(), c.ws.noise_amp.f(), L));
    HIFT_LAUNCH(k_hift_sine_f32<<<(int) ((nrad + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.pup.f(), c.ws.raw.f(), c.ws.sine_uv.f(), c.ws.noise_amp.f(), c.ws.sine_waves.f(), c.ws.sine_noise.f(), L));

    out.sine_waves.resize((size_t) L * NHARM);
    out.sine_uv.resize(L);
    out.sine_noise.resize((size_t) L * NHARM);
    if (!download(c.ws.sine_waves, out.sine_waves.data(), (int64_t) L * NHARM, c.ctx.stream, err) ||
        !download(c.ws.sine_uv, out.sine_uv.data(), L, c.ctx.stream, err) ||
        !download(c.ws.sine_noise, out.sine_noise.data(), (int64_t) L * NHARM, c.ctx.stream, err)) return false;

    const float* lw = c.weights.get(m, "hift.m_source.l_linear.weight", NHARM, c.ctx.stream, err);
    const float* lb = c.weights.get(m, "hift.m_source.l_linear.bias", 1, c.ctx.stream, err);
    if (!lw || !lb) return false;
    if (!linear_f32(c.ctx.handle, c.ws.sine_waves.f(), lw, c.ws.source.f(), L, NHARM, 1, c.ctx.stream, err))
        return false;
    HIFT_LAUNCH(k_hift_source_finish_f32<<<(int) ((nup + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.source.f(), lb, L));
    out.source.resize(L);
    if (!download(c.ws.source, out.source.data(), L, c.ctx.stream, err)) return false;

    // The second noise draw is intentionally discarded, but must advance the calibrated RNG exactly once.
    if (!check_cuda(cudaStreamSynchronize(c.ctx.stream), "synchronize before discarded noise", err)) return false;
    std::vector<float> discarded(L);
    rng.normal(discarded.data(), L);
    for (float& v : discarded) v *= 0.1f / 3.f;
    return true;
}

bool decode_impl(HiftCuda& c, Model& m, int Tm, int L, HiftResult& out, std::string& err) {
    const int N = 1 + L / HOP;
    HIFT_LAUNCH(k_hift_stft16_f32<<<(N + 255) / 256, 256, 0, c.ctx.stream>>>(
        c.ws.source.f(), c.ws.s_stft.f(), L, N));

    const float* pre_w = c.weights.get(m, "hift.conv_pre.weight", (int64_t) BASE * MEL * 7, c.ctx.stream, err);
    const float* pre_b = c.weights.get(m, "hift.conv_pre.bias", BASE, c.ctx.stream, err);
    if (!pre_w || !pre_b) return false;
    if (!conv1d_cuda(c.ws.mel.f(), pre_w, pre_b, c.ws.x.f(), MEL, BASE, Tm, 7, 1, 3, 1, c.ctx.stream, err))
        return false;
    out.conv_pre.resize((size_t) BASE * Tm);
    if (!download(c.ws.x, out.conv_pre.data(), (int64_t) BASE * Tm, c.ctx.stream, err)) return false;

    float* cur = c.ws.x.f(), *next = c.ws.y.f();
    int cur_c = BASE, cur_t = Tm;
    const int ups_stride[3] = {8, 5, 3}, ups_k[3] = {16, 11, 7}, ups_pad[3] = {4, 3, 2};
    const int res_k[3] = {3, 7, 11};
    for (int i = 0; i < 3; ++i) {
        const int64_t ncur = (int64_t) cur_c * cur_t;
        HIFT_LAUNCH(k_act_f32<<<(int) ((ncur + 255) / 256), 256, 0, c.ctx.stream>>>(cur, ncur, 1));
        const int Cin = i == 0 ? BASE : (i == 1 ? 256 : 128);
        const int Cout = i == 0 ? 256 : (i == 1 ? 128 : 64);
        const int Lin = i == 0 ? Tm : (i == 1 ? 8 * Tm : 40 * Tm);
        if (Cin != cur_c || Lin != cur_t) { err = "hift_cuda: upsample geometry mismatch"; return false; }
        const std::string up = "hift.ups." + std::to_string(i);
        const float* uw = c.weights.get(m, up + ".weight", (int64_t) Cin * Cout * ups_k[i], c.ctx.stream, err);
        const float* ub = c.weights.get(m, up + ".bias", Cout, c.ctx.stream, err);
        if (!uw || !ub) return false;
        const int uy_t = (Lin - 1) * ups_stride[i] - 2 * ups_pad[i] + ups_k[i];
        if (!conv_transpose_cuda(cur, uw, ub, next, Cin, Cout, Lin, ups_k[i], ups_stride[i], ups_pad[i],
                                 c.ctx.stream, err)) return false;
        out.ups[i].resize((size_t) Cout * uy_t);
        if (!check_cuda(cudaMemcpyAsync(out.ups[i].data(), next, (size_t) Cout * uy_t * sizeof(float),
                                        cudaMemcpyDeviceToHost, c.ctx.stream), "upsample output copy", err))
            return false;
        std::swap(cur, next);
        cur_c = Cout;
        cur_t = uy_t;
        if (i == 2) {
            HIFT_LAUNCH(k_hift_reflect_pad_f32<<<(int) (((int64_t) Cout * (cur_t + 1) + 255) / 256), 256, 0,
                                                   c.ctx.stream>>>(cur, next, Cout, cur_t));
            std::swap(cur, next);
            ++cur_t;
        }

        const int dC = Cout;
        const int dk = i == 0 ? 30 : (i == 1 ? 6 : 1), ds = i == 0 ? 15 : (i == 1 ? 3 : 1);
        const int dp = i == 0 ? 7 : (i == 1 ? 1 : 0);
        const int sd_t = (N + 2 * dp - dk) / ds + 1;
        if (sd_t != cur_t) { err = "hift_cuda: source fusion geometry mismatch"; return false; }
        const std::string down = "hift.source_downs." + std::to_string(i);
        const float* dw = c.weights.get(m, down + ".weight", (int64_t) 2 * NHARM * dC * dk, c.ctx.stream, err);
        const float* db = c.weights.get(m, down + ".bias", dC, c.ctx.stream, err);
        if (!dw || !db) return false;
        if (!conv1d_cuda(c.ws.s_stft.f(), dw, db, c.ws.sd.f(), 2 * NHARM, dC, N, dk, ds, dp, 1, c.ctx.stream, err))
            return false;
        const int sk = i == 0 ? 7 : (i == 1 ? 7 : 11);
        if (!resblock_cuda(c, m, "hift.source_resblocks." + std::to_string(i), c.ws.sd.f(), dC, cur_t, sk, err))
            return false;
        const int64_t n = (int64_t) dC * cur_t;
        HIFT_LAUNCH(k_hift_add_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(cur, c.ws.sd.f(), n));

        if (!check_cuda(cudaMemsetAsync(c.ws.acc.f(), 0, (size_t) n * sizeof(float), c.ctx.stream), "accumulator clear",
                        err)) return false;
        for (int j = 0; j < 3; ++j) {
            if (!check_cuda(cudaMemcpyAsync(next, cur, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice,
                                            c.ctx.stream), "main residual copy", err)) return false;
            if (!resblock_cuda(c, m, "hift.resblocks." + std::to_string(i * 3 + j), next, dC, cur_t, res_k[j], err))
                return false;
            HIFT_LAUNCH(k_hift_add_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(c.ws.acc.f(), next, n));
        }
        HIFT_LAUNCH(k_hift_average3_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(cur, c.ws.acc.f(), n));
    }

    const int64_t n = (int64_t) cur_c * cur_t;
    HIFT_LAUNCH(k_act_f32<<<(int) ((n + 255) / 256), 256, 0, c.ctx.stream>>>(cur, n, 2));
    const float* post_w = c.weights.get(m, "hift.conv_post.weight", (int64_t) 2 * NHARM * cur_c * 7,
                                        c.ctx.stream, err);
    const float* post_b = c.weights.get(m, "hift.conv_post.bias", 2 * NHARM, c.ctx.stream, err);
    if (!post_w || !post_b) return false;
    if (!conv1d_cuda(cur, post_w, post_b, c.ws.post.f(), cur_c, 2 * NHARM, cur_t, 7, 1, 3, 1, c.ctx.stream, err))
        return false;
    out.conv_post.resize((size_t) 2 * NHARM * cur_t);
    if (!download(c.ws.post, out.conv_post.data(), (int64_t) 2 * NHARM * cur_t, c.ctx.stream, err)) return false;
    HIFT_LAUNCH(k_hift_post_f32<<<(int) (((int64_t) NHARM * cur_t + 255) / 256), 256, 0, c.ctx.stream>>>(
        c.ws.post.f(), c.ws.real.f(), c.ws.imag.f(), cur_t));
    HIFT_LAUNCH(k_hift_istft16_frames_f32<<<(cur_t + 255) / 256, 256, 0, c.ctx.stream>>>(
        c.ws.real.f(), c.ws.imag.f(), c.ws.frames.f(), cur_t));
    out.audio.resize(L);
    HIFT_LAUNCH(k_hift_istft16_out_f32<<<(L + 255) / 256, 256, 0, c.ctx.stream>>>(
        c.ws.frames.f(), c.ws.audio.f(), L, cur_t));
    HIFT_LAUNCH(k_hift_clamp_f32<<<(int) (((int64_t) L + 255) / 256), 256, 0, c.ctx.stream>>>(c.ws.audio.f(), L));
    return download(c.ws.audio, out.audio.data(), L, c.ctx.stream, err);
}

}  // namespace

bool hift_decode_cuda(Model& m, const float* mel, int Tm, const float* source, int L, HiftResult& out,
                      std::string& err) {
    if (!mel || !source) { err = "hift_cuda: null input"; return false; }
    HiftCuda c;
    if (!c.init(err) || !c.prepare(Tm, L, err)) return false;
    if (!upload(mel, c.ws.mel, (int64_t) MEL * Tm, c.ctx.stream, err) ||
        !upload(source, c.ws.source, L, c.ctx.stream, err)) return false;
    if (!decode_impl(c, m, Tm, L, out, err)) return false;
    return check_cuda(cudaStreamSynchronize(c.ctx.stream), "synchronize", err);
}

bool hift_forward_cuda(Model& m, const float* mel, int Tm, CudaRng& rng, HiftResult& out, std::string& err) {
    if (!mel || Tm <= 0 || (int64_t) Tm * 480 > std::numeric_limits<int>::max()) {
        err = "hift_cuda: invalid input geometry";
        return false;
    }
    const int L = 480 * Tm;
    HiftCuda c;
    if (!c.init(err) || !c.prepare(Tm, L, err)) return false;
    if (!upload(mel, c.ws.mel, (int64_t) MEL * Tm, c.ctx.stream, err)) return false;
    if (!f0_predictor_cuda(c, m, Tm, out, err)) return false;
    if (!sinegen_cuda(c, m, rng, Tm, L, out, err)) return false;
    if (!decode_impl(c, m, Tm, L, out, err)) return false;
    return check_cuda(cudaStreamSynchronize(c.ctx.stream), "synchronize", err);
}

}  // namespace basalt::models::cosyvoice2

#undef HIFT_LAUNCH
