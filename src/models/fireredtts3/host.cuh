// src/models/fireredtts3/host.cuh - host helpers: Kaldi fbank, Bluestein ISTFT FFT, torch CUDA Philox draws.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <limits>
#include <vector>

namespace basalt::models::fireredtts3 {

inline float tf32_round_f(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits += 0x1000u + ((bits >> 13) & 1u);
    bits &= ~0x1FFFu;
    std::memcpy(&v, &bits, 4);
    return v;
}

// torchaudio.functional.resample on CUDA with cudnn TF32 enabled (the reference CAM++ path):
// the sinc kernel and waveform are rounded to TF32 before the F32 accumulation.
inline std::vector<float> resample_tf32(const float* pcm, int n, int sr_in, int sr_out) {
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
            const float w = std::cos(t * kPi / lpw / 2.0f);
            const float window = w * w;
            const float tp = t * kPi;
            const float sinc = tp == 0.0f ? 1.0f : std::sin(tp) / tp;
            row[ji] = tf32_round_f(sinc * window * (base_freq / (float) o));
        }
    }
    std::vector<float> x((size_t) n);
    for (int i = 0; i < n; ++i) x[(size_t) i] = tf32_round_f(pcm[i]);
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
                if (p >= 0 && p < n) acc += row[ji] * x[(size_t) p];
            }
            out.push_back(acc);
        }
    }
    out.resize(target_len, 0.f);
    return out;
}

inline float host_bf16_round(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    std::memcpy(&v, &bits, 4);
    return v;
}

inline void fft_radix2(std::vector<std::complex<float>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * (double) kPi / (double) len;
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
    if (inverse)
        for (auto& x : a) x /= (float) n;
}

struct FftBluestein {
    int N = 0, M = 0;
    std::vector<std::complex<float>> chirp, b_fft;
    explicit FftBluestein(int n) : N(n) {
        M = 1;
        while (M < 2 * N - 1) M <<= 1;
        chirp.resize((size_t) N);
        for (int i = 0; i < N; ++i) {
            const double ang = (double) kPi * (double) ((long long) i * i % (2 * N)) / (double) N;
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
    // (1/N) * sum_k X[k] e^{+2pi i k n / N}, real part (torch irfft norm="backward").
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

inline const FftBluestein& fft1920() {
    static const FftBluestein f(1920);
    return f;
}

inline std::vector<float> hann_window(int n) {
    std::vector<float> w((size_t) n);
    for (int i = 0; i < n; ++i)
        w[(size_t) i] = (float) (0.5 - 0.5 * std::cos(2.0 * (double) kPi * (double) i / (double) n));
    return w;
}

// Kaldi fbank matching torchaudio.compliance.kaldi.fbank(num_mel_bins=80, dither=0, sample_frequency=16000)
// followed by FireRedTTS3's per-mel mean subtraction.
inline void kaldi_fbank(const std::vector<float>& mono, std::vector<float>& feat, int& n_frames) {
    constexpr int SR = 16000, FRAME = 400, SHIFT = 160, FFT = 512, MEL = 80;
    constexpr int HALF = FFT / 2;
    const int n = (int) mono.size();
    n_frames = n < FRAME ? 1 : 1 + (n - FRAME) / SHIFT;
    feat.assign((size_t) n_frames * MEL, 0.f);
    std::vector<float> window(FRAME);
    for (int i = 0; i < FRAME; ++i) {
        const float h = 0.5f - 0.5f * cosf(2.f * kPi * (float) i / (float) (FRAME - 1));
        window[(size_t) i] = powf(h, 0.85f);
    }
    auto mel = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
    const double mel_low = mel(20.0), mel_high = mel(SR / 2.0);
    const double delta = (mel_high - mel_low) / (double) (MEL + 1);
    std::vector<std::vector<std::pair<int, float>>> filters((size_t) MEL);
    const double bin_width = (double) SR / (double) FFT;
    for (int m = 0; m < MEL; ++m) {
        const double left = mel_low + m * delta, center = mel_low + (m + 1) * delta,
                     right = mel_low + (m + 2) * delta;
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

// ---- torch CUDA Philox 4x32-10 + normal distribution (contiguous float tensor draws)

inline uint32_t philox_mul_hi_lo(uint32_t lhs, uint32_t rhs, uint32_t& lo) {
    const uint64_t p = (uint64_t) lhs * (uint64_t) rhs;
    lo = (uint32_t) p;
    return (uint32_t) (p >> 32);
}

inline std::array<uint32_t, 4> philox_round(const std::array<uint32_t, 4>& c, uint32_t k0, uint32_t k1) {
    uint32_t lo0, lo1;
    const uint32_t hi0 = philox_mul_hi_lo(0xD2511F53u, c[0], lo0);
    const uint32_t hi1 = philox_mul_hi_lo(0xCD9E8D57u, c[2], lo1);
    return {hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0};
}

inline std::array<uint32_t, 4> philox_4x32_10(std::array<uint32_t, 4> c, uint32_t k0, uint32_t k1) {
    for (int i = 0; i < 10; ++i) {
        c = philox_round(c, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}

inline uint64_t tensor_iterator_stride(uint64_t total) {
    constexpr uint64_t kBlock = 256;
    const uint64_t grid = std::max<uint64_t>(1, (total + kBlock - 1) / kBlock);
    const uint64_t blocks_per_sm = 2048 / 256;
    const uint64_t cap = 188ull * blocks_per_sm;
    return kBlock * std::max<uint64_t>(1, std::min(grid, cap));
}

inline uint64_t offset_blocks_increment(uint64_t total) {
    const uint64_t stride = tensor_iterator_stride(total);
    return (total - 1) / (stride * 4) + 1;
}

inline void fill_philox_randn(float* out, uint64_t total, uint64_t seed, uint64_t offset, bool round_bf16) {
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
        if (round_bf16) {
            uint32_t bits = 0;
            std::memcpy(&bits, &a, 4);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            bits &= 0xFFFF0000u;
            std::memcpy(&a, &bits, 4);
            std::memcpy(&bits, &b, 4);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            bits &= 0xFFFF0000u;
            std::memcpy(&b, &bits, 4);
        }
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

}  // namespace basalt::models::fireredtts3
