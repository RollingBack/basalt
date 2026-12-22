// tests/models/cosyvoice2/host_test.cpp - host frontend parity against the reference golden bins:
// torchaudio resample, Kaldi fbank (+ per-mel mean subtraction), whisper log-mel and matcha mel.
// Runs on the CPU only; the golden directory holds the reference frontend outputs.
#include "models/cosyvoice2/host.cuh"
#include "models/cosyvoice2/math.hpp"
#include "models/cosyvoice2/rng.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

std::string g_dir = COSYVOICE2_GOLDEN_DIR;

std::vector<float> read_bin(const char* name) {
    std::string p = g_dir + "\\" + name;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) {
        std::printf("FAIL missing %s\n", p.c_str());
        std::exit(2);
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t) n);
    if (n > 0 && fread(v.data(), 4, (size_t) n, f) != (size_t) n) {
        std::printf("FAIL short read %s\n", p.c_str());
        std::exit(2);
    }
    fclose(f);
    return v;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        ab += (double) a[i] * (double) b[i];
        aa += (double) a[i] * (double) a[i];
        bb += (double) b[i] * (double) b[i];
    }
    return (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 0.0;
}

double maxabs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) m = std::max(m, (double) std::fabs((double) a[i] - (double) b[i]));
    return m;
}

int failures = 0;

void check(const char* what, const std::vector<float>& got, const std::vector<float>& want,
           double cos_gate, double abs_gate) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: length %zu vs %zu\n", what, got.size(), want.size());
        ++failures;
        return;
    }
    const double c = cosine(got, want), m = maxabs(got, want);
    std::printf("%s %s: n=%zu cos=%.9f maxabs=%.6g (gates cos>=%g maxabs<=%g)\n",
                (c >= cos_gate && m <= abs_gate) ? "ok  " : "FAIL", what, got.size(), c, m, cos_gate, abs_gate);
    if (c < cos_gate || m > abs_gate) ++failures;
}

}  // namespace

int main() {
    using namespace basalt::models::cosyvoice2;
    FILE* probe = fopen((g_dir + "\\frontend_audio16.f32.bin").c_str(), "rb");
    if (!probe) {
        std::printf("cosyvoice2_host_test: golden bins missing, skipping\n");
        return 77;
    }
    fclose(probe);
    const std::vector<float> pcm16 = read_bin("frontend_audio16.f32.bin");
    const std::vector<float> want24 = read_bin("frontend_audio24.f32.bin");   // the native 24 kHz source
    const std::vector<float> want_fbank = read_bin("frontend_fbank80.f32.bin");
    const std::vector<float> want_whisper = read_bin("tok_mel128.f32.bin");
    const std::vector<float> want_matcha = read_bin("mi_prompt_speech_feat.f32.bin");
    const std::vector<float> mel128 = read_bin("frontend_whisper_mel.f32.bin");
    const std::vector<float> mel80 = read_bin("frontend_matcha_mel.f32.bin");

    // 1) torchaudio resample 24 kHz -> 16 kHz (the source prompt is natively 24 kHz)
    const std::vector<float> pcm16mine = resample_audio(want24.data(), (int) want24.size(), 24000, 16000);
    check("resample24->16k", pcm16mine, pcm16, 0.999999, 0.001);

    // 2) Kaldi fbank + per-mel mean subtraction (CAM++ input, [frames, 80]), from our resampled 16 kHz
    std::vector<float> fbank;
    int n_frames = 0;
    kaldi_fbank(pcm16mine, fbank, n_frames);
    check("kaldi_fbank80", fbank, want_fbank, 0.9999, 0.05);

    // 3) whisper log-mel [128, T] (SANM input), from our resampled 16 kHz
    std::vector<float> wh;
    int T = 0;
    whisper_log_mel(pcm16mine.data(), (int) pcm16mine.size(), mel128.data(), wh, T);
    check("whisper_log_mel128", wh, want_whisper, 0.9999, 0.02);

    // 4) matcha mel [T, 80] from the native 24 kHz waveform (prompt_speech_feat; no resample needed)
    std::vector<float> mm;
    int Tm = 0;
    matcha_mel80(want24.data(), (int) want24.size(), mel80.data(), mm, Tm);
    check("matcha_mel80", mm, want_matcha, 0.9999, 0.05);

    std::printf(failures ? "host_test: %d FAILURES\n" : "host_test: all frontend stages match\n", failures);
    return failures ? 1 : 0;
}
