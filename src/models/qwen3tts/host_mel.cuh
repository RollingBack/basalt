// 24 kHz log-mel spectrogram for the Base speaker encoder: torch.stft + librosa Slaney mel basis.
static bool qwen3tts_mel_f32(const float* pcm, int n, std::vector<float>& mel, int& n_mels, int& n_frames,
                             std::string& err) {
    constexpr int kSr = 24000, kNfft = 1024, kHop = 256, kWindow = 1024, kMels = 128;
    constexpr int kPad = (kNfft - kHop) / 2;
    if (n <= kPad || n < 2) {
        err = "qwen3tts: reference audio is too short";
        return false;
    }
    const int padded_len = n + 2 * kPad;
    n_frames = 1 + (padded_len - kNfft) / kHop;
    if (n_frames < 1) {
        err = "qwen3tts: reference audio is too short";
        return false;
    }
    std::vector<float> padded((size_t) padded_len);
    for (int i = 0; i < kPad; ++i) {
        padded[(size_t) i] = pcm[kPad - i];
        padded[(size_t) (kPad + n + i)] = pcm[n - 2 - i];
    }
    std::memcpy(padded.data() + kPad, pcm, (size_t) n * sizeof(float));
    std::vector<float> window((size_t) kWindow);
    for (int i = 0; i < kWindow; ++i)
        window[(size_t) i] = (float) (0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / kWindow));

    // librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000, htk=False, norm="slaney")
    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = (min_log_hz - 0.0) / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    auto hz_to_mel = [&](double f) {
        return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) / logstep : (f - 0.0) / f_sp;
    };
    auto mel_to_hz = [&](double m) {
        return m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : 0.0 + f_sp * m;
    };
    std::vector<double> mel_f((size_t) kMels + 2);
    const double mel_min = hz_to_mel(0.0), mel_max = hz_to_mel(kSr / 2.0);
    for (int i = 0; i < kMels + 2; ++i) mel_f[(size_t) i] = mel_to_hz(mel_min + (mel_max - mel_min) * i / (kMels + 1));
    const int n_freq = 1 + kNfft / 2;
    std::vector<double> fftfreqs((size_t) n_freq);
    for (int k = 0; k < n_freq; ++k) fftfreqs[(size_t) k] = (double) k * kSr / kNfft;
    std::vector<float> basis((size_t) kMels * n_freq, 0.f);
    std::vector<double> fdiff((size_t) kMels + 1);
    for (int i = 0; i < kMels + 1; ++i) fdiff[(size_t) i] = mel_f[(size_t) (i + 1)] - mel_f[(size_t) i];
    for (int m = 0; m < kMels; ++m) {
        const double enorm = 2.0 / (mel_f[(size_t) (m + 2)] - mel_f[(size_t) m]);
        for (int k = 0; k < n_freq; ++k) {
            const double f = fftfreqs[(size_t) k];
            const double lower = (f - mel_f[(size_t) m]) / fdiff[(size_t) m];
            const double upper = (mel_f[(size_t) (m + 2)] - f) / fdiff[(size_t) (m + 1)];
            double w = lower < upper ? lower : upper;
            if (w < 0.0) w = 0.0;
            basis[(size_t) m * n_freq + k] = (float) (w * enorm);
        }
    }

    std::vector<float> spec((size_t) n_freq * n_frames);
    const int N = kNfft;
    std::vector<float> re((size_t) N), im((size_t) N);
    std::vector<float> twc((size_t) N / 2), tws((size_t) N / 2);
    for (int k = 0; k < N / 2; ++k) {
        const double ang = -2.0 * 3.14159265358979323846 * k / N;
        twc[(size_t) k] = (float) std::cos(ang);
        tws[(size_t) k] = (float) std::sin(ang);
    }
    for (int t = 0; t < n_frames; ++t) {
        const int start = t * kHop;
        for (int i = 0; i < N; ++i) {
            re[(size_t) i] = padded[(size_t) (start + i)] * window[(size_t) i];
            im[(size_t) i] = 0.f;
        }
        for (int i = 1, j = 0; i < N; ++i) {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                std::swap(re[(size_t) i], re[(size_t) j]);
                std::swap(im[(size_t) i], im[(size_t) j]);
            }
        }
        for (int len = 2; len <= N; len <<= 1) {
            const int half = len >> 1;
            const int step = N / len;
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; ++j) {
                    const int u = i + j, v2 = u + half;
                    const float wc = twc[(size_t) (j * step)], ws = tws[(size_t) (j * step)];
                    const float tr = re[(size_t) v2] * wc - im[(size_t) v2] * ws;
                    const float ti = re[(size_t) v2] * ws + im[(size_t) v2] * wc;
                    re[(size_t) v2] = re[(size_t) u] - tr;
                    im[(size_t) v2] = im[(size_t) u] - ti;
                    re[(size_t) u] += tr;
                    im[(size_t) u] += ti;
                }
            }
        }
        for (int k = 0; k < n_freq; ++k) {
            const float r = re[(size_t) k], iv = im[(size_t) k];
            spec[(size_t) k * n_frames + t] = std::sqrt(r * r + iv * iv + 1e-9f);
        }
    }
    mel.assign((size_t) kMels * n_frames, 0.f);
    for (int m = 0; m < kMels; ++m) {
        for (int t = 0; t < n_frames; ++t) {
            float acc = 0.f;
            for (int k = 0; k < n_freq; ++k)
                acc += basis[(size_t) m * n_freq + k] * spec[(size_t) k * n_frames + t];
            if (acc < 1e-5f) acc = 1e-5f;
            mel[(size_t) m * n_frames + t] = std::log(acc);
        }
    }
    n_mels = kMels;
    return true;
}
