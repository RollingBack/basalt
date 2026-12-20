// include/basalt/core/resample.hpp - mono waveform resampling shared by the speech models.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace basalt::core {

/// torchaudio.functional.resample (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99, float32).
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
            const float w = std::cos(t * 3.14159265358979323846f / lpw / 2.0f);
            const float window = w * w;
            const float tp = t * 3.14159265358979323846f;
            const float sinc = tp == 0.0f ? 1.0f : std::sin(tp) / tp;
            row[ji] = sinc * window * (base_freq / (float) o);
        }
    }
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
                if (p >= 0 && p < n) acc += row[ji] * pcm[p];
            }
            out.push_back(acc);
        }
    }
    out.resize(target_len, 0.f);
    return out;
}

}  // namespace basalt::core
