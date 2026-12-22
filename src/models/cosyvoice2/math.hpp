// src/models/cosyvoice2/math.hpp - CPU tensor math for the CosyVoice2 reference runtime: a std::thread pool
// with chunked work claiming, blocked F32 GEMM/linear, layer/rms norm, softmax, activations, conv1d/conv2d/
// conv-transpose1d, scaled dot-product attention and 1-D interpolation. Weights stay in the pack mapping;
// activations are host tensors.
#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::cosyvoice2 {

struct Tensor {
    std::vector<float> d;
    std::vector<int64_t> s;

    Tensor() = default;
    Tensor(std::vector<int64_t> shape, float v = 0.f) : s(std::move(shape)) {
        int64_t n = 1;
        for (auto x : s) n *= x;
        d.assign((size_t) n, v);
    }
    int64_t numel() const { return (int64_t) d.size(); }
    float* p() { return d.data(); }
    const float* p() const { return d.data(); }
};

class ThreadPool {
public:
    static ThreadPool& get() {
        static ThreadPool pool;
        return pool;
    }

    void run(int64_t n, const std::function<void(int64_t)>& fn) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> run_lk(run_mu_);
        if (n == 1 || workers_.empty()) {
            for (int64_t i = 0; i < n; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            n_ = n;
            next_ = 0;
            done_ = 0;
            const int64_t nw = (int64_t) workers_.size();
            chunk_ = std::max<int64_t>(1, std::min<int64_t>(4096, n / (nw * 4)));
            ++job_;
        }
        cv_start_.notify_all();
        claim_loop(fn);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_ == (int) workers_.size(); });
    }

private:
    ThreadPool() {
        const unsigned hc = std::thread::hardware_concurrency();
        const int n = (int) std::max(1u, std::min(hc == 0 ? 8u : hc, 32u)) - 1;
        for (int i = 0; i < n; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    bool claim_range(int64_t& first, int64_t& last) {
        std::lock_guard<std::mutex> lk(mu_);
        if (next_ >= n_) return false;
        first = next_;
        last = std::min(n_, first + chunk_);
        next_ = last;
        return true;
    }

    void claim_loop(const std::function<void(int64_t)>& fn) {
        for (;;) {
            int64_t first, last;
            if (!claim_range(first, last)) return;
            for (int64_t i = first; i < last; ++i) fn(i);
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int64_t)> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return stop_ || job_ != seen; });
                if (stop_) return;
                seen = job_;
                fn = *fn_;
            }
            claim_loop(fn);
            std::lock_guard<std::mutex> lk(mu_);
            if (++done_ == (int) workers_.size()) cv_done_.notify_one();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    const std::function<void(int64_t)>* fn_ = nullptr;
    int64_t n_ = 0, next_ = 0, chunk_ = 1;
    uint64_t job_ = 0;
    int done_ = 0;
    bool stop_ = false;
};

inline void parallel_for(int64_t n, const std::function<void(int64_t)>& fn) {
    ThreadPool::get().run(n, fn);
}

// Y[M,N] = X[M,K] * W[N,K]^T + b[N]  (torch nn.Linear; W is the released [out, in] row-major weight).
inline void linear(const float* X, const float* W, const float* b, float* Y, int M, int K, int N) {
    constexpr int BM = 64, BN = 32;
    parallel_for((int64_t) (M + BM - 1) / BM, [&](int64_t mb) {
        const int m0 = (int) (mb * BM), m1 = std::min(M, m0 + BM);
        float acc[BM][BN];
        for (int nb = 0; nb < N; nb += BN) {
            const int n1 = std::min(N, nb + BN);
            const int bn = n1 - nb;
            for (int i = 0; i < m1 - m0; ++i)
                for (int j = 0; j < bn; ++j) acc[i][j] = b ? b[nb + j] : 0.f;
            for (int k = 0; k < K; ++k) {
                for (int i = 0; i < m1 - m0; ++i) {
                    const float a = X[(size_t) (m0 + i) * K + k];
                    if (a == 0.f) continue;
                    for (int j = 0; j < bn; ++j) acc[i][j] += a * W[(size_t) (nb + j) * K + k];
                }
            }
            for (int i = 0; i < m1 - m0; ++i)
                for (int j = 0; j < bn; ++j) Y[(size_t) (m0 + i) * N + nb + j] = acc[i][j];
        }
    });
}

// C[M,N] = A[M,K] * B[K,N] with B pre-transposed to [N, K] by the caller.
inline void matmul_nt(const float* A, const float* Bt, float* C, int M, int K, int N) {
    linear(A, Bt, nullptr, C, M, K, N);
}

inline void layernorm(const float* X, const float* g, const float* b, float* Y, int rows, int dim, float eps) {
    parallel_for(rows, [&](int64_t r) {
        const float* x = X + (size_t) r * dim;
        float* y = Y + (size_t) r * dim;
        double mean = 0.0;
        for (int i = 0; i < dim; ++i) mean += x[i];
        mean /= dim;
        double var = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double d = x[i] - mean;
            var += d * d;
        }
        var /= dim;
        const float inv = 1.f / sqrtf((float) var + eps);
        for (int i = 0; i < dim; ++i) y[i] = (float) ((x[i] - (float) mean) * inv) * g[i] + b[i];
    });
}

inline void rmsnorm(const float* X, const float* g, float* Y, int rows, int dim, float eps) {
    parallel_for(rows, [&](int64_t r) {
        const float* x = X + (size_t) r * dim;
        float* y = Y + (size_t) r * dim;
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += (double) x[i] * (double) x[i];
        const float inv = 1.f / sqrtf((float) (ss / dim) + eps);
        for (int i = 0; i < dim; ++i) y[i] = x[i] * inv * g[i];
    });
}

inline void softmax(const float* X, float* Y, int rows, int dim) {
    parallel_for(rows, [&](int64_t r) {
        const float* x = X + (size_t) r * dim;
        float* y = Y + (size_t) r * dim;
        float mx = x[0];
        for (int i = 1; i < dim; ++i) mx = std::max(mx, x[i]);
        double sum = 0.0;
        for (int i = 0; i < dim; ++i) {
            y[i] = expf(x[i] - mx);
            sum += y[i];
        }
        for (int i = 0; i < dim; ++i) y[i] = (float) (y[i] / sum);
    });
}

enum class Act { Relu, Leaky01, Leaky001, Elu, Sigmoid, Tanh, Silu, Mish, GeluErf };

inline void activation(Act a, float* x, int64_t n) {
    parallel_for(n, [&](int64_t i) {
        const float v = x[i];
        float r = v;
        switch (a) {
        case Act::Relu: r = std::max(0.f, v); break;
        case Act::Leaky01: r = v >= 0.f ? v : 0.1f * v; break;
        case Act::Leaky001: r = v >= 0.f ? v : 0.01f * v; break;
        case Act::Elu: r = v >= 0.f ? v : expf(v) - 1.f; break;
        case Act::Sigmoid: r = 1.f / (1.f + expf(-v)); break;
        case Act::Tanh: r = tanhf(v); break;
        case Act::Silu: r = v / (1.f + expf(-v)); break;
        case Act::Mish: r = v * tanhf(logf(1.f + expf(v))); break;
        case Act::GeluErf: r = 0.5f * v * (1.f + erff(v / 1.4142135381698608f)); break;
        }
        x[i] = r;
    });
}

// snake with per-channel alpha on [C, T].
inline void snake_channels(float* x, int C, int64_t T, const float* alpha) {
    parallel_for((int64_t) C, [&](int64_t c) {
        const float al = alpha[c];
        float* p = x + (size_t) c * T;
        for (int64_t i = 0; i < T; ++i) {
            const float v = p[i];
            const float s = sinf(v * al);
            p[i] = v + (1.f / (al + 1e-9f)) * s * s;
        }
    });
}

// Conv1d, single image: x [Cin, Lin] -> y [Cout, Lout]. Explicit left/right zero padding.
inline void conv1d(const float* x, const float* w, const float* b, float* y,
                   int Cin, int Cout, int Lin, int K, int groups, int stride, int pad_l, int pad_r, int dilation) {
    const int Lout = (Lin + pad_l + pad_r - dilation * (K - 1) - 1) / stride + 1;
    const int CinG = Cin / groups, CoutG = Cout / groups;
    parallel_for((int64_t) Cout * Lout, [&](int64_t idx) {
        const int co = (int) (idx / Lout);
        const int o = (int) (idx % Lout);
        const int g = co / CoutG;
        float acc = b ? b[co] : 0.f;
        for (int ci = 0; ci < CinG; ++ci) {
            const int c_in = g * CinG + ci;
            const float* xp = x + (size_t) c_in * Lin;
            const float* wp = w + ((size_t) co * CinG + ci) * K;
            for (int k = 0; k < K; ++k) {
                const int i = o * stride - pad_l + k * dilation;
                if (i >= 0 && i < Lin) acc += xp[i] * wp[k];
            }
        }
        y[(size_t) co * Lout + o] = acc;
    });
}

// Conv2d, single image: x [Cin, H, W] -> y [Cout, Ho, Wo]; symmetric padding.
inline void conv2d(const float* x, const float* w, const float* b, float* y,
                   int Cin, int H, int W, int Cout, int K, int sh, int sw, int pad) {
    const int Ho = (H + 2 * pad - K) / sh + 1, Wo = (W + 2 * pad - K) / sw + 1;
    parallel_for((int64_t) Cout * Ho * Wo, [&](int64_t idx) {
        const int co = (int) (idx / (Ho * Wo));
        const int rem = (int) (idx % (Ho * Wo));
        const int o_h = rem / Wo, o_w = rem % Wo;
        float acc = b ? b[co] : 0.f;
        for (int ci = 0; ci < Cin; ++ci) {
            const float* xp = x + (size_t) ci * H * W;
            const float* wp = w + ((size_t) co * Cin + ci) * K * K;
            for (int kh = 0; kh < K; ++kh) {
                const int ih = o_h * sh - pad + kh;
                if (ih < 0 || ih >= H) continue;
                for (int kw = 0; kw < K; ++kw) {
                    const int iw = o_w * sw - pad + kw;
                    if (iw < 0 || iw >= W) continue;
                    acc += xp[(size_t) ih * W + iw] * wp[kh * K + kw];
                }
            }
        }
        y[((size_t) co * Ho + o_h) * Wo + o_w] = acc;
    });
}

// ConvTranspose1d (torch weight [Cin, Cout, K]): x [Cin, Lin] -> y [Cout, Lout].
inline void conv_transpose1d(const float* x, const float* w, const float* b, float* y,
                             int Cin, int Cout, int Lin, int K, int stride, int pad) {
    const int Lout = (Lin - 1) * stride - 2 * pad + K;
    parallel_for((int64_t) Cout * Lout, [&](int64_t idx) {
        const int co = (int) (idx / Lout);
        const int o = (int) (idx % Lout);
        float acc = b ? b[co] : 0.f;
        for (int ci = 0; ci < Cin; ++ci) {
            const float* xp = x + (size_t) ci * Lin;
            const float* wp = w + ((size_t) ci * Cout + co) * K;
            for (int k = 0; k < K; ++k) {
                const int t = o + pad - k;
                if (t < 0 || t % stride != 0) continue;
                const int i = t / stride;
                if (i >= 0 && i < Lin) acc += xp[i] * wp[k];
            }
        }
        y[(size_t) co * Lout + o] = acc;
    });
}

// Scaled dot-product attention over [B, H, T, D]; mask is additive [B, T, T] or nullptr.
inline void attention(const float* q, const float* k, const float* v, const float* mask, float* out,
                      int B, int H, int T, int D, float scale) {
    parallel_for((int64_t) B * H * T, [&](int64_t idx) {
        thread_local std::vector<float> scores_buf;
        scores_buf.resize((size_t) T);
        float* scores = scores_buf.data();
        const int b = (int) (idx / ((int64_t) H * T));
        const int ht = (int) (idx % ((int64_t) H * T));
        const int h = ht / T, t = ht % T;
        const float* qp = q + (((size_t) b * H + h) * T + t) * D;
        float mx = -INFINITY;
        for (int j = 0; j < T; ++j) {
            const float* kp = k + (((size_t) b * H + h) * T + j) * D;
            float s = 0.f;
            for (int d = 0; d < D; ++d) s += qp[d] * kp[d];
            s *= scale;
            if (mask) s += mask[((size_t) b * T + t) * T + j];
            scores[j] = s;
            mx = std::max(mx, s);
        }
        double sum = 0.0;
        for (int j = 0; j < T; ++j) {
            scores[j] = expf(scores[j] - mx);
            sum += scores[j];
        }
        float* op = out + (((size_t) b * H + h) * T + t) * D;
        for (int d = 0; d < D; ++d) op[d] = 0.f;
        for (int j = 0; j < T; ++j) {
            const float p = (float) (scores[j] / sum);
            const float* vp = v + (((size_t) b * H + h) * T + j) * D;
            for (int d = 0; d < D; ++d) op[d] += p * vp[d];
        }
    });
}

// 1-D interpolation, align_corners=False, over the last axis: x [rows, Lin] -> y [rows, Lout].
inline void interpolate_linear(const float* x, float* y, int rows, int Lin, int Lout) {
    const double scale = (double) Lin / (double) Lout;
    parallel_for((int64_t) rows * Lout, [&](int64_t idx) {
        const int r = (int) (idx / Lout), o = (int) (idx % Lout);
        const float* xp = x + (size_t) r * Lin;
        float* yp = y + (size_t) r * Lout;
        double src = ((double) o + 0.5) * scale - 0.5;
        if (src < 0.0) src = 0.0;
        if (src > Lin - 1) src = Lin - 1;
        const int i0 = (int) src;
        const int i1 = std::min(Lin - 1, i0 + 1);
        const float f = (float) (src - i0);
        yp[o] = xp[i0] * (1.f - f) + xp[i1] * f;
    });
}

inline void interpolate_nearest(const float* x, float* y, int rows, int Lin, int Lout) {
    const double scale = (double) Lin / (double) Lout;
    parallel_for((int64_t) rows * Lout, [&](int64_t idx) {
        const int r = (int) (idx / Lout), o = (int) (idx % Lout);
        int i = (int) ((double) o * scale);
        if (i >= Lin) i = Lin - 1;
        y[(size_t) idx] = x[(size_t) r * Lin + i];
    });
}

}  // namespace basalt::models::cosyvoice2
