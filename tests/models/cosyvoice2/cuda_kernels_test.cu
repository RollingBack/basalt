// tests/models/cosyvoice2/cuda_kernels_test.cpp - GPU-vs-CPU parity of the CosyVoice2 CUDA support kernels:
// cuBLAS linear, rmsnorm, layernorm, softmax, activations, conv1d, conv-transpose1d and attention. Skips with 77
// when no CUDA device is available.
#include "models/cosyvoice2/math.hpp"
#include "models/cosyvoice2/cuda_kernels.cuh"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(const char* what, const std::vector<float>& cpu, const std::vector<float>& gpu, double cos_gate,
           double abs_gate) {
    if (cpu.size() != gpu.size()) {
        std::printf("FAIL %s: size %zu vs %zu\n", what, cpu.size(), gpu.size());
        ++failures;
        return;
    }
    double ab = 0.0, aa = 0.0, bb = 0.0, m = 0.0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        ab += (double) cpu[i] * (double) gpu[i];
        aa += (double) cpu[i] * (double) cpu[i];
        bb += (double) gpu[i] * (double) gpu[i];
        m = std::max(m, (double) std::fabs((double) cpu[i] - (double) gpu[i]));
    }
    const double c = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 0.0;
    std::printf("%s %s: n=%zu cos=%.9f maxabs=%.6g\n", (c >= cos_gate && m <= abs_gate) ? "ok  " : "FAIL", what,
                cpu.size(), c, m);
    if (c < cos_gate || m > abs_gate) ++failures;
}

}  // namespace

int main() {
    using namespace basalt::models::cosyvoice2;
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("cosyvoice2_cuda_kernels_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return 77;
    tls_cuda_stream_slot() = stream;
    cublasHandle_t handle = nullptr;
    std::string err;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 77;

    std::mt19937 gen(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(gen);
        return v;
    };
    auto to_dev = [&](const std::vector<float>& h, Buf& d) {
        if (!d.ensure(h.size() * sizeof(float), err)) return false;
        return cudaMemcpyAsync(d.p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream) ==
               cudaSuccess;
    };
    auto to_host = [&](const Buf& d, size_t n) {
        std::vector<float> h(n);
        cudaMemcpyAsync(h.data(), d.p, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return h;
    };

    // linear / gemm
    {
        const int M = 37, K = 64, N = 48;
        auto X = rand_vec((size_t) M * K), W = rand_vec((size_t) N * K), b = rand_vec(N);
        std::vector<float> cpu((size_t) M * N);
        linear(X.data(), W.data(), b.data(), cpu.data(), M, K, N);
        Buf x, w, bb, y;
        if (!to_dev(X, x) || !to_dev(W, w) || !to_dev(b, bb) || !y.ensure((size_t) M * N * 4, err)) return 1;
        if (!linear_f32(handle, x.f(), w.f(), y.f(), M, K, N, stream, err)) return 1;
        const int threads = 128, blocks = (N + threads - 1) / threads;
        k_add_bias_f32<<<dim3(blocks, M), threads, 0, stream>>>(y.f(), bb.f(), M, N);
        cudaStreamSynchronize(stream);
        check("linear", cpu, to_host(y, (size_t) M * N), 0.9999, 0.01);
    }

    // rmsnorm / layernorm / softmax
    {
        const int rows = 5, dim = 128;
        auto X = rand_vec((size_t) rows * dim), g = rand_vec(dim), b = rand_vec(dim);
        std::vector<float> cpu_rms((size_t) rows * dim), cpu_ln((size_t) rows * dim), cpu_sm((size_t) rows * dim);
        rmsnorm(X.data(), g.data(), cpu_rms.data(), rows, dim, 1e-6f);
        layernorm(X.data(), g.data(), b.data(), cpu_ln.data(), rows, dim, 1e-5f);
        softmax(X.data(), cpu_sm.data(), rows, dim);
        Buf x, gg, bb, y;
        if (!to_dev(X, x) || !to_dev(g, gg) || !to_dev(b, bb) || !y.ensure((size_t) rows * dim * 4, err)) return 1;
        k_rmsnorm_f32<<<rows, 128, 0, stream>>>(x.f(), gg.f(), y.f(), rows, dim, 1e-6f);
        cudaStreamSynchronize(stream);
        check("rmsnorm", cpu_rms, to_host(y, (size_t) rows * dim), 0.9999, 0.01);
        k_layernorm_f32<<<rows, 128, 0, stream>>>(x.f(), gg.f(), bb.f(), y.f(), rows, dim, 1e-5f);
        cudaStreamSynchronize(stream);
        check("layernorm", cpu_ln, to_host(y, (size_t) rows * dim), 0.9999, 0.01);
        k_softmax_rows_f32<<<rows, 128, 0, stream>>>(x.f(), y.f(), rows, dim);
        cudaStreamSynchronize(stream);
        check("softmax", cpu_sm, to_host(y, (size_t) rows * dim), 0.9999, 0.01);
    }

    // activations
    {
        auto X = rand_vec(1000);
        for (int act = 0; act <= 8; ++act) {
            std::vector<float> cpu = X;
            activation(act == 0 ? Act::Relu : act == 1 ? Act::Leaky01 : act == 2 ? Act::Leaky001 : act == 3 ? Act::Elu
                      : act == 4 ? Act::Sigmoid : act == 5 ? Act::Tanh : act == 6 ? Act::Silu : act == 7 ? Act::Mish
                      : Act::GeluErf,
                       cpu.data(), (int64_t) cpu.size());
            Buf x;
            if (!to_dev(X, x) || !x.ensure(1000 * 4, err)) return 1;
            if (!to_dev(X, x)) return 1;
            k_act_f32<<<(1000 + 255) / 256, 256, 0, stream>>>(x.f(), 1000, act);
            cudaStreamSynchronize(stream);
            check("activation", cpu, to_host(x, 1000), 0.9999, 0.01);
        }
    }

    // conv1d (stride 2 and dilation 3)
    for (int dil = 1; dil <= 3; dil += 2) {
        const int Cin = 8, Cout = 16, Lin = 33, K = 5, stride = 2, pad = 2 * (K - 1) / 2 * dil;
        auto X = rand_vec((size_t) Cin * Lin), W = rand_vec((size_t) Cout * Cin * K), b = rand_vec(Cout);
        const int Lout = (Lin + 2 * pad - dil * (K - 1) - 1) / stride + 1;
        std::vector<float> cpu((size_t) Cout * Lout);
        conv1d(X.data(), W.data(), b.data(), cpu.data(), Cin, Cout, Lin, K, 1, stride, pad, pad, dil);
        Buf x, w, bb, y;
        if (!to_dev(X, x) || !to_dev(W, w) || !to_dev(b, bb) || !y.ensure((size_t) Cout * Lout * 4, err)) return 1;
        k_conv1d_f32<<<(Cout * Lout + 255) / 256, 256, 0, stream>>>(x.f(), w.f(), bb.f(), y.f(), Cin, Cout, Lin, K, 1,
                                                                     stride, pad, dil);
        cudaStreamSynchronize(stream);
        check("conv1d", cpu, to_host(y, (size_t) Cout * Lout), 0.9999, 0.01);
    }

    // conv-transpose1d
    {
        const int Cin = 8, Cout = 16, Lin = 17, K = 6, stride = 3, pad = 2;
        auto X = rand_vec((size_t) Cin * Lin), W = rand_vec((size_t) Cin * Cout * K), b = rand_vec(Cout);
        const int Lout = (Lin - 1) * stride - 2 * pad + K;
        std::vector<float> cpu((size_t) Cout * Lout);
        conv_transpose1d(X.data(), W.data(), b.data(), cpu.data(), Cin, Cout, Lin, K, stride, pad);
        Buf x, w, bb, y;
        if (!to_dev(X, x) || !to_dev(W, w) || !to_dev(b, bb) || !y.ensure((size_t) Cout * Lout * 4, err)) return 1;
        k_conv_transpose1d_f32<<<(Cout * Lout + 255) / 256, 256, 0, stream>>>(x.f(), w.f(), bb.f(), y.f(), Cin, Cout,
                                                                              Lin, K, stride, pad);
        cudaStreamSynchronize(stream);
        check("conv_transpose1d", cpu, to_host(y, (size_t) Cout * Lout), 0.9999, 0.01);
    }

    // attention
    {
        const int B = 2, H = 4, T = 17, D = 16;
        auto q = rand_vec((size_t) B * H * T * D), k = rand_vec((size_t) B * H * T * D),
             v = rand_vec((size_t) B * H * T * D);
        std::vector<float> cpu((size_t) B * H * T * D);
        attention(q.data(), k.data(), v.data(), nullptr, cpu.data(), B, H, T, D, 0.125f);
        Buf qq, kk, vv, y;
        if (!to_dev(q, qq) || !to_dev(k, kk) || !to_dev(v, vv) || !y.ensure((size_t) B * H * T * D * 4, err)) return 1;
        k_attention_f32<<<B * H * T, 128, T * sizeof(float), stream>>>(qq.f(), kk.f(), vv.f(), nullptr, y.f(), B, H, T,
                                                                       D, 0.125f);
        cudaStreamSynchronize(stream);
        check("attention", cpu, to_host(y, (size_t) B * H * T * D), 0.999, 0.05);
    }

    // The shared device pool bounds cached VRAM instead of keeping every shape the server has used.
    {
        DevicePool& pool = DevicePool::get();
        constexpr size_t block = 64ull << 20;
        const size_t evicted_before = pool.evicted_bytes;
        std::vector<void*> ptrs;
        for (int i = 0; i < 10; ++i) {
            size_t got = 0;
            void* p = pool.acquire(block, got);
            if (!p) { err = "device pool eviction test: cudaMalloc failed"; return 1; }
            ptrs.push_back(p);
        }
        for (void* p : ptrs) pool.release(p, block);
        bool ok = pool.cached_bytes <= DevicePool::kMaxCachedBytes && pool.evicted_bytes > evicted_before;
        size_t got = 0;
        void* again = pool.acquire(block, got);
        ok = ok && again != nullptr;
        if (again) pool.release(again, block);
        if (!ok) {
            std::printf("FAIL device_pool_eviction: cached=%zu max=%zu evicted=%zu reacquire=%p\n", pool.cached_bytes,
                        (size_t) DevicePool::kMaxCachedBytes, pool.evicted_bytes - evicted_before, again);
            ++failures;
        } else {
            std::printf("ok   device_pool_eviction: cached %zu <= %zu, freed %zu\n", pool.cached_bytes,
                        (size_t) DevicePool::kMaxCachedBytes, pool.evicted_bytes - evicted_before);
        }
    }

    cublasDestroy(handle);
    cudaStreamDestroy(stream);
    std::printf(failures ? "cosyvoice2_cuda_kernels_test: %d FAILURES\n" : "cosyvoice2_cuda_kernels_test: GPU matches CPU\n",
                failures);
    return failures ? 1 : 0;
}
