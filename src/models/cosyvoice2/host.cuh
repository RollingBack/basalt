// src/models/cosyvoice2/host.cuh - host helpers: torchaudio sinc resample (F32), radix-2 + Bluestein DFT,
// Kaldi fbank, whisper log-mel and matcha mel frontends. Self-contained copy of the FireRedTTS3 helpers, without
// their TF32 rounding (the CosyVoice2 reference runs fp32 end to end).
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

namespace basalt::models::cosyvoice2 {

constexpr float kPi = 3.14159265358979323846f;

// torchaudio sinc-interpolation resample (lowpass_filter_width=6, rolloff=0.99, cos^2 window), float32 throughout.
inline std::vector<float> resample_audio(const float* pcm, int n, int sr_in, int sr_out) {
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
            row[ji] = sinc * window * (base_freq / (float) o);
        }
    }
    std::vector<float> x((size_t) n);
    for (int i = 0; i < n; ++i) x[(size_t) i] = pcm[i];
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

// Forward DFT of a real signal of length N via Bluestein chirp-z (torch.stft/irfft numerics are float32).
struct FftForward {
    int N = 0, M = 0;
    std::vector<std::complex<float>> chirp, g_fft;
    explicit FftForward(int n) : N(n) {
        M = 1;
        while (M < 2 * N - 1) M <<= 1;
        chirp.resize((size_t) N);
        for (int i = 0; i < N; ++i) {
            const double ang = -(double) kPi * (double) ((long long) i * i % (2 * N)) / (double) N;
            chirp[(size_t) i] = std::complex<float>((float) std::cos(ang), (float) std::sin(ang));
        }
        // g[m] = conj(chirp[m]) for m in -(N-1)..N-1; chirp is even, so g is even as well.
        std::vector<std::complex<float>> g((size_t) M, {0.f, 0.f});
        for (int i = 0; i < N; ++i) {
            const auto c = std::conj(chirp[(size_t) i]);
            g[(size_t) i] = c;
            if (i > 0) g[(size_t) (M - i)] = c;
        }
        fft_radix2(g, false);
        g_fft = std::move(g);
    }
    // X[k] = sum_n x[n] e^{-2 pi i k n / N}, k = 0..N-1
    void forward(const std::vector<float>& x, std::vector<std::complex<float>>& X) const {
        std::vector<std::complex<float>> a((size_t) M, {0.f, 0.f});
        for (int n = 0; n < N; ++n) a[(size_t) n] = x[(size_t) n] * chirp[(size_t) n];
        fft_radix2(a, false);
        for (int k = 0; k < M; ++k) a[(size_t) k] *= g_fft[(size_t) k];
        fft_radix2(a, true);
        X.resize((size_t) N);
        for (int k = 0; k < N; ++k) X[(size_t) k] = a[(size_t) k] * chirp[(size_t) k];
    }
};

inline const FftForward& fft400() {
    static const FftForward f(400);
    return f;
}

inline const FftForward& fft1920() {
    static const FftForward f(1920);
    return f;
}

inline std::vector<float> hann_window_periodic(int n) {
    std::vector<float> w((size_t) n);
    for (int i = 0; i < n; ++i)
        w[(size_t) i] = (float) (0.5 - 0.5 * std::cos(2.0 * (double) kPi * (double) i / (double) n));
    return w;
}

// Reflect padding as torch F.pad(mode="reflect"): the edge sample itself is not repeated.
inline float reflect_at(const float* x, int n, int i) {
    if (n <= 1) return x[0];
    int period = 2 * n - 2;
    i %= period;
    if (i < 0) i += period;
    if (i >= n) i = period - i;
    return x[i];
}

// Kaldi fbank matching torchaudio.compliance.kaldi.fbank(num_mel_bins=80, dither=0, sample_frequency=16000)
// with CosyVoice2's explicit per-mel mean subtraction over time. Output [frames, 80] (time major).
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

// whisper.log_mel_spectrogram(audio16, n_mels=128): center=True reflect STFT (n_fft 400, hop 160,
// periodic hann), drop the last frame, power spectrum, baked mel table [128, 201], then
// log10(clamp(1e-10)), floor at global max - 8, (x + 4) / 4. Output [128, T] (channel major).
inline void whisper_log_mel(const float* pcm, int n, const float* mel_table,
                            std::vector<float>& out, int& T) {
    constexpr int NFFT = 400, HOP = 160, NMEL = 128, NBINS = NFFT / 2 + 1;
    const std::vector<float> window = hann_window_periodic(NFFT);
    const int frames_full = 1 + n / HOP;   // center=True: 1 + n/hop frames
    T = frames_full - 1;                   // the final STFT frame is dropped
    out.assign((size_t) NMEL * (size_t) std::max(T, 0), 0.f);
    if (T <= 0) return;
    std::vector<float> frame((size_t) NFFT);
    std::vector<std::complex<float>> X((size_t) NBINS);
    std::vector<float> power((size_t) NBINS);
    std::vector<float> mel((size_t) NMEL);
    float global_max = -std::numeric_limits<float>::infinity();
    std::vector<float> log_spec((size_t) NMEL * (size_t) T);
    for (int t = 0; t < T; ++t) {
        const int center = t * HOP;   // frame center in the original signal (center=True padding)
        for (int i = 0; i < NFFT; ++i) {
            const int pos = center - NFFT / 2 + i;
            frame[(size_t) i] = reflect_at(pcm, n, pos) * window[(size_t) i];
        }
        std::vector<float> real((size_t) NFFT);
        for (int i = 0; i < NFFT; ++i) real[(size_t) i] = frame[(size_t) i];
        fft400().forward(real, X);
        for (int k = 0; k < NBINS; ++k) power[(size_t) k] = std::norm(X[(size_t) k]);
        for (int m = 0; m < NMEL; ++m) {
            float acc = 0.f;
            for (int k = 0; k < NBINS; ++k) acc += mel_table[(size_t) m * NBINS + (size_t) k] * power[(size_t) k];
            mel[(size_t) m] = acc;
        }
        for (int m = 0; m < NMEL; ++m) {
            const float v = log10f(std::max(mel[(size_t) m], 1e-10f));
            log_spec[(size_t) m * T + (size_t) t] = v;
            global_max = std::max(global_max, v);
        }
    }
    const float floor_v = global_max - 8.0f;
    for (size_t i = 0; i < log_spec.size(); ++i) {
        const float v = std::max(log_spec[i], floor_v);
        out[i] = (v + 4.0f) / 4.0f;
    }
}

// matcha mel_spectrogram(y24, n_fft=1920, num_mels=80, sr=24000, hop=480, win=1920, fmin=0, fmax=8000,
// center=False): reflect pad (1920-480)/2 = 720 on both sides, periodic hann, magnitude
// sqrt(re^2 + im^2 + 1e-9), baked mel table [80, 961], natural log of clamp(min=1e-5).
// Output [T, 80] (time major), matching the reference prompt_speech_feat layout.
inline void matcha_mel80(const float* pcm, int n, const float* mel_table,
                         std::vector<float>& out, int& T) {
    constexpr int NFFT = 1920, HOP = 480, NMEL = 80, NBINS = NFFT / 2 + 1, PAD = (NFFT - HOP) / 2;
    const std::vector<float> window = hann_window_periodic(NFFT);
    T = n / HOP;   // center=False with the symmetric reflect pad
    out.assign((size_t) std::max(T, 0) * NMEL, 0.f);
    if (T <= 0) return;
    std::vector<float> real((size_t) NFFT);
    std::vector<std::complex<float>> X((size_t) NBINS);
    std::vector<float> mag((size_t) NBINS);
    for (int t = 0; t < T; ++t) {
        const int start = t * HOP - PAD;
        for (int i = 0; i < NFFT; ++i)
            real[(size_t) i] = reflect_at(pcm, n, start + i) * window[(size_t) i];
        fft1920().forward(real, X);
        for (int k = 0; k < NBINS; ++k) mag[(size_t) k] = sqrtf(std::norm(X[(size_t) k]) + 1e-9f);
        for (int m = 0; m < NMEL; ++m) {
            float acc = 0.f;
            for (int k = 0; k < NBINS; ++k) acc += mel_table[(size_t) m * NBINS + (size_t) k] * mag[(size_t) k];
            out[(size_t) t * NMEL + (size_t) m] = logf(std::max(acc, 1e-5f));
        }
    }
}

}  // namespace basalt::models::cosyvoice2
