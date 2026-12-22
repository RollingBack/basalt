// src/models/cosyvoice2/hift.cpp - CosyVoice2 HiFTGenerator (24 kHz stock path): f0 predictor, SineGen2 source
// (rand_ini phase, linear phase interpolation, physical-[9, L] noise draws from the calibrated torch-CUDA-Philox
// emulation), source STFT, the upsample/resblock decoder with source fusion, and the ISTFT waveform head.
#include "model.hpp"
#include "host.cuh"
#include "rng.hpp"

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int MEL = 80, BASE = 512, NHARM = 9, NFFT = 16, HOP = 4;

void hift_dbg(const char* name, const float* p, int64_t n) {
    if (const char* dir = std::getenv("HIFT_DEBUG_DIR")) {
        const std::string path = std::string(dir) + "\\" + name + ".f32.bin";
        if (FILE* f = fopen(path.c_str(), "wb")) {
            fwrite(p, 4, (size_t) n, f);
            fclose(f);
        }
    }
}

const float* req(Model& m, const std::string& name, std::string& err) {
    const float* p = m.w(name);
    if (!p) err = "hift: missing " + name;
    return p;
}

// Snake activation with per-channel alpha on [C, T].
void snake(float* x, int C, int T, const float* alpha) {
    parallel_for((int64_t) C, [&](int64_t c) {
        const float al = alpha[c];
        float* p = x + (size_t) c * T;
        for (int t = 0; t < T; ++t) {
            const float v = p[t];
            const float s = sinf(v * al);
            p[t] = v + (1.f / (al + 1e-9f)) * s * s;
        }
    });
}

// ResBlock: three sequential (Snake -> conv1(dilated) -> Snake -> conv2) residual branches.
void resblock(Model& m, const std::string& prefix, float* x, int C, int T, int k, std::string& err) {
    const int dil[3] = {1, 3, 5};
    const bool rb_dbg = prefix == "hift.source_resblocks.0" || prefix == "hift.resblocks.0";
    const std::string rtag = prefix == "hift.source_resblocks.0" ? "src_rb_" : "main_rb_";
    for (int j = 0; j < 3; ++j) {
        const float* a1 = req(m, prefix + ".activations1." + std::to_string(j) + ".alpha", err);
        const float* w1 = req(m, prefix + ".convs1." + std::to_string(j) + ".weight", err);
        const float* b1 = req(m, prefix + ".convs1." + std::to_string(j) + ".bias", err);
        const float* a2 = req(m, prefix + ".activations2." + std::to_string(j) + ".alpha", err);
        const float* w2 = req(m, prefix + ".convs2." + std::to_string(j) + ".weight", err);
        const float* b2 = req(m, prefix + ".convs2." + std::to_string(j) + ".bias", err);
        if (err.size()) return;
        Tensor xt({C, T});   // residual input stays intact; Snake/conv work on the copy
        std::copy(x, x + (size_t) C * T, xt.p());
        snake(xt.p(), C, T, a1);
        if (rb_dbg) hift_dbg((rtag + "snake1_" + std::to_string(j)).c_str(), xt.p(), (int64_t) C * T);
        const int pad = dil[j] * (k - 1) / 2;
        Tensor t1({C, T});
        conv1d(xt.p(), w1, b1, t1.p(), C, C, T, k, 1, 1, pad, pad, dil[j]);
        if (rb_dbg) hift_dbg((rtag + "conv1_" + std::to_string(j)).c_str(), t1.p(), t1.numel());
        snake(t1.p(), C, T, a2);
        if (rb_dbg) hift_dbg((rtag + "snake2_" + std::to_string(j)).c_str(), t1.p(), t1.numel());
        Tensor t2({C, T});
        const int pad2 = (k - 1) / 2;
        conv1d(t1.p(), w2, b2, t2.p(), C, C, T, k, 1, 1, pad2, pad2, 1);
        if (rb_dbg) hift_dbg((rtag + "conv2_" + std::to_string(j)).c_str(), t2.p(), t2.numel());
        parallel_for((int64_t) C * T, [&](int64_t i) { x[i] += t2.p()[i]; });
        if (rb_dbg) hift_dbg((rtag + "out_" + std::to_string(j)).c_str(), x, (int64_t) C * T);
    }
}

// Forward STFT of one signal: center reflect pad 8, frames = 1 + L/4, hann16, DFT 16.
void stft16(const float* x, int L, float* real, float* imag, int& N) {
    float w[16];
    for (int i = 0; i < 16; ++i) w[i] = 0.5f - 0.5f * cosf(2.f * kPi * (float) i / 16.f);
    N = 1 + L / HOP;
    std::vector<float> frame(16);
    std::vector<std::complex<float>> buf(16);
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < 16; ++i) {
            const int pos = t * HOP - 8 + i;
            frame[i] = reflect_at(x, L, pos) * w[i];
        }
        for (int i = 0; i < 16; ++i) buf[i] = std::complex<float>(frame[i], 0.f);
        fft_radix2(buf, false);
        for (int k = 0; k < 9; ++k) {
            real[(size_t) k * N + t] = buf[k].real();
            imag[(size_t) k * N + t] = buf[k].imag();
        }
    }
}

// Inverse STFT: overlap-add irfft frames with the hann window, normalize by the window envelope,
// crop the center padding. Input real/imag [9, N] -> output L = 4 * (N - 1) samples.
void istft16(const float* real, const float* imag, int N, float* out, int L) {
    float w[16];
    for (int i = 0; i < 16; ++i) w[i] = 0.5f - 0.5f * cosf(2.f * kPi * (float) i / 16.f);
    const int total = 4 * (N - 1) + 16;
    std::vector<float> buffer(total, 0.f), env(total, 0.f);
    std::vector<std::complex<float>> full(16);
    for (int t = 0; t < N; ++t) {
        full[0] = std::complex<float>(real[t], imag[t]);
        for (int k = 1; k < 8; ++k) {
            full[k] = std::complex<float>(real[(size_t) k * N + t], imag[(size_t) k * N + t]);
            full[16 - k] = std::conj(full[k]);
        }
        full[8] = std::complex<float>(real[(size_t) 8 * N + t], imag[(size_t) 8 * N + t]);
        fft_radix2(full, true);   // includes the 1/16 normalization
        for (int i = 0; i < 16; ++i) {
            buffer[t * HOP + i] += full[i].real() * w[i];
            env[t * HOP + i] += w[i] * w[i];
        }
    }
    parallel_for(L, [&](int64_t n) {
        const int i = (int) n + 8;
        out[n] = env[i] > 1e-11f ? buffer[i] / env[i] : 0.f;
    });
}

}  // namespace

bool hift_decode(Model& m, const float* mel, int Tm, const float* source, int L, HiftResult& out, std::string& err) {
    // ---- decode -------------------------------------------------------------------------
    // source STFT -> [18, N]
    int N = 1 + L / HOP;
    Tensor sr({NHARM, N}), si({NHARM, N});
    stft16(source, L, sr.p(), si.p(), N);
    Tensor s_stft({2 * NHARM, N});
    parallel_for((int64_t) NHARM * N, [&](int64_t idx) {
        s_stft.p()[idx] = sr.p()[idx];
        s_stft.p()[(size_t) NHARM * N + idx] = si.p()[idx];
    });

    // conv_pre
    Tensor xp({BASE, Tm});
    conv1d(mel, req(m, "hift.conv_pre.weight", err), req(m, "hift.conv_pre.bias", err), xp.p(), MEL, BASE, Tm, 7, 1, 1, 3, 3, 1);
    if (err.size()) return false;
    out.conv_pre.assign(xp.p(), xp.p() + (size_t) BASE * Tm);

    const int ups_stride[3] = {8, 5, 3}, ups_k[3] = {16, 11, 7}, ups_pad[3] = {4, 3, 2};
    const int res_k[3] = {3, 7, 11};
    for (int i = 0; i < 3; ++i) {
        activation(Act::Leaky01, xp.p(), xp.numel());
        const int Cin = i == 0 ? BASE : (i == 1 ? 256 : 128);
        const int Cout = i == 0 ? 256 : (i == 1 ? 128 : 64);
        const int Lin = i == 0 ? Tm : (i == 1 ? 8 * Tm : 40 * Tm);
        Tensor uy({Cout, (Lin - 1) * ups_stride[i] - 2 * ups_pad[i] + ups_k[i]});
        conv_transpose1d(xp.p(), req(m, "hift.ups." + std::to_string(i) + ".weight", err),
                         req(m, "hift.ups." + std::to_string(i) + ".bias", err), uy.p(), Cin, Cout, Lin,
                         ups_k[i], ups_stride[i], ups_pad[i]);
        if (err.size()) return false;
        out.ups[i].assign(uy.p(), uy.p() + uy.numel());
        hift_dbg(("ups_" + std::to_string(i)).c_str(), uy.p(), uy.numel());
        xp = std::move(uy);
        if (i == 2) {
            // ReflectionPad1d((1, 0))
            Tensor rp({Cout, xp.s[1] + 1});
            parallel_for((int64_t) Cout * (xp.s[1] + 1), [&](int64_t idx) {
                const int t = (int) (idx % (xp.s[1] + 1)), c = (int) ((idx / (xp.s[1] + 1)) % Cout);
                rp.p()[(size_t) c * (xp.s[1] + 1) + t] = t == 0 ? xp.p()[(size_t) c * xp.s[1] + 1]
                                                                  : xp.p()[(size_t) c * xp.s[1] + t - 1];
            });
            xp = std::move(rp);
        }

        // source fusion
        const int dC = i == 0 ? 256 : (i == 1 ? 128 : 64);
        const int dk = i == 0 ? 30 : (i == 1 ? 6 : 1), ds = i == 0 ? 15 : (i == 1 ? 3 : 1), dp = i == 0 ? 7 : (i == 1 ? 1 : 0);
        Tensor sd({dC, (int) xp.s[1]});
        conv1d(s_stft.p(), req(m, "hift.source_downs." + std::to_string(i) + ".weight", err),
               req(m, "hift.source_downs." + std::to_string(i) + ".bias", err), sd.p(), 2 * NHARM, dC, N, dk, 1, ds, dp, dp, 1);
        if (err.size()) return false;
        hift_dbg(("src_down_" + std::to_string(i)).c_str(), sd.p(), sd.numel());
        const int sk = i == 0 ? 7 : (i == 1 ? 7 : 11);
        resblock(m, "hift.source_resblocks." + std::to_string(i), sd.p(), dC, (int) xp.s[1], sk, err);
        if (err.size()) return false;
        hift_dbg(("src_resblock_" + std::to_string(i)).c_str(), sd.p(), sd.numel());
        parallel_for((int64_t) dC * xp.s[1], [&](int64_t idx2) { xp.p()[idx2] += sd.p()[idx2]; });
        hift_dbg(("x_fused_" + std::to_string(i)).c_str(), xp.p(), xp.numel());

        // three main resblocks, averaged
        Tensor acc({xp.s[0], xp.s[1]}, 0.f);
        for (int j = 0; j < 3; ++j) {
            Tensor y(xp.s);
            std::copy(xp.p(), xp.p() + xp.numel(), y.p());
            resblock(m, "hift.resblocks." + std::to_string(i * 3 + j), y.p(), xp.s[0], (int) xp.s[1],
                     res_k[j], err);
            if (err.size()) return false;
            hift_dbg(("main_resblock_" + std::to_string(i * 3 + j)).c_str(), y.p(), y.numel());
            parallel_for(y.numel(), [&](int64_t idx2) { acc.p()[idx2] += y.p()[idx2]; });
        }
        parallel_for(acc.numel(), [&](int64_t idx2) { xp.p()[idx2] = acc.p()[idx2] / 3.f; });
        hift_dbg(("x_avg_" + std::to_string(i)).c_str(), xp.p(), xp.numel());
    }

    activation(Act::Leaky001, xp.p(), xp.numel());
    const int Tpost = (int) xp.s[1];
    Tensor post({2 * NHARM, Tpost});
    conv1d(xp.p(), req(m, "hift.conv_post.weight", err), req(m, "hift.conv_post.bias", err), post.p(),
           xp.s[0], 2 * NHARM, Tpost, 7, 1, 1, 3, 3, 1);
    if (err.size()) return false;
    out.conv_post.assign(post.p(), post.p() + post.numel());
    hift_dbg("conv_post", post.p(), post.numel());

    // magnitude = exp(x[:9]) clipped to 100, phase = sin(x[9:]); ISTFT -> clamp +/-0.99
    Tensor mag({NHARM, Tpost}), phase_post({NHARM, Tpost});
    parallel_for((int64_t) NHARM * Tpost, [&](int64_t idx) {
        mag.p()[idx] = std::min(expf(post.p()[idx]), 100.f);
        phase_post.p()[idx] = sinf(post.p()[(size_t) NHARM * Tpost + idx]);
    });
    Tensor real({NHARM, Tpost}), imag({NHARM, Tpost});
    parallel_for((int64_t) NHARM * Tpost, [&](int64_t idx) {
        real.p()[idx] = mag.p()[idx] * cosf(phase_post.p()[idx]);
        imag.p()[idx] = mag.p()[idx] * sinf(phase_post.p()[idx]);
    });
    out.audio.resize(L);
    hift_dbg("audio", out.audio.data(), L);
    istft16(real.p(), imag.p(), Tpost, out.audio.data(), L);
    parallel_for(L, [&](int64_t i) { out.audio[i] = std::max(-0.99f, std::min(0.99f, out.audio[i])); });
    return true;
}

bool hift_forward(Model& m, const float* mel, int Tm, CudaRng& rng, HiftResult& out, std::string& err) {
    const int L = 480 * Tm;
    // ---- f0 predictor: five k3 convs with ELU, then the linear classifier; f0 = |...|
    Tensor x({BASE, Tm});
    conv1d(mel, req(m, "hift.f0_predictor.condnet.0.weight", err), req(m, "hift.f0_predictor.condnet.0.bias", err),
           x.p(), MEL, BASE, Tm, 3, 1, 1, 1, 1, 1);
    if (err.size()) return false;
    for (int stage = 0; stage < 5; ++stage) {
        activation(Act::Elu, x.p(), x.numel());
        if (stage < 4) {
            Tensor y({BASE, Tm});
            conv1d(x.p(), req(m, "hift.f0_predictor.condnet." + std::to_string(2 * stage + 2) + ".weight", err),
                   req(m, "hift.f0_predictor.condnet." + std::to_string(2 * stage + 2) + ".bias", err),
                   y.p(), BASE, BASE, Tm, 3, 1, 1, 1, 1, 1);
            if (err.size()) return false;
            x = std::move(y);
        }
    }
    out.f0.resize(Tm);
    hift_dbg("f0", out.f0.data(), Tm);
    const float* cw = req(m, "hift.f0_predictor.classifier.weight", err);
    const float* cb = req(m, "hift.f0_predictor.classifier.bias", err);
    if (err.size()) return false;
    parallel_for(Tm, [&](int64_t t) {
        float acc = cb[0];
        for (int c = 0; c < BASE; ++c) acc += x.p()[(size_t) c * Tm + t] * cw[c];
        out.f0[t] = fabsf(acc);
    });

    // ---- f0 upsample (nearest x480) and SineGen2 -------------------------------------
    Tensor f0up({L});
    parallel_for(L, [&](int64_t t) { f0up.p()[t] = out.f0[t / 480]; });

    // rad_values [L, 9] = (f0 * harmonic / 24000) % 1, then the fundamental's random initial phase
    Tensor rad({L, NHARM});
    std::vector<float> rand_ini(9);
    rng.uniform(rand_ini.data(), 9);
    out.rand_ini.assign(rand_ini.begin(), rand_ini.end());
    rand_ini[0] = 0.f;
    parallel_for((int64_t) L * NHARM, [&](int64_t idx) {
        const int t = (int) (idx / NHARM), h = (int) (idx % NHARM);
        float v = fmodf(f0up.p()[t] * (float) (h + 1) / 24000.f, 1.f);
        if (v < 0.f) v += 1.f;
        if (t == 0) v += rand_ini[h];   // random initial phase at time 0; harmonic 0 is zeroed
        rad.p()[idx] = v;
    });
    // downsample [9, L] -> [9, Tm] (linear), cumsum over time, upsample [9, Tm] -> [9, L] (linear)
    Tensor rd({NHARM, L}), phase({NHARM, Tm}), pup({NHARM, L});
    parallel_for((int64_t) NHARM * L, [&](int64_t idx) {
        const int t = (int) (idx % L), h = (int) (idx / L);
        // store transposed for the interpolation helper
        rd.p()[(size_t) h * L + t] = rad.p()[(size_t) t * NHARM + h];
    });
    Tensor rd_down({NHARM, Tm});
    interpolate_linear(rd.p(), rd_down.p(), NHARM, L, Tm);
    parallel_for((int64_t) NHARM * Tm, [&](int64_t idx) {
        const int t = (int) (idx % Tm), h = (int) (idx / Tm);
        float acc = 0.f;
        for (int s = 0; s <= t; ++s) acc += rd_down.p()[(size_t) h * Tm + s];
        phase.p()[(size_t) h * Tm + t] = acc * (2.f * kPi);
    });
    parallel_for((int64_t) NHARM * Tm, [&](int64_t idx) { phase.p()[idx] *= 480.f; });
    interpolate_linear(phase.p(), pup.p(), NHARM, Tm, L);

    // sine waves [9, L] physical; uv and noise amplitude per sample
    Tensor sine({NHARM, L}), uv({L}), noise_amp({L});
    parallel_for(L, [&](int64_t t) {
        uv.p()[t] = f0up.p()[t] > 10.f ? 1.f : 0.f;
        noise_amp.p()[t] = uv.p()[t] * 0.003f + (1.f - uv.p()[t]) * (0.1f / 3.f);
    });
    parallel_for((int64_t) NHARM * L, [&](int64_t idx) { sine.p()[idx] = 0.1f * sinf(pup.p()[idx]); });

    // noise: one physical [9, L] randn draw; logical noise[t, h] = noise_amp[t] * raw[h * L + t]
    Tensor raw({NHARM, L});
    rng.normal(raw.p(), (int64_t) NHARM * L);
    out.sine_waves.resize((size_t) L * NHARM);
    out.sine_uv.assign(uv.p(), uv.p() + L);
    out.sine_noise.resize((size_t) L * NHARM);
    parallel_for((int64_t) L * NHARM, [&](int64_t idx) {
        const int t = (int) (idx / NHARM), h = (int) (idx % NHARM);
        const float n = noise_amp.p()[t] * raw.p()[(size_t) h * L + t];
        out.sine_noise[idx] = n;
        out.sine_waves[idx] = sine.p()[(size_t) h * L + t] * uv.p()[t] + n;
    });

    // SourceModule merge: tanh(Linear(9 -> 1)) and the discarded second noise draw (keeps the RNG sequence)
    const float* lw = req(m, "hift.m_source.l_linear.weight", err);
    const float* lb = req(m, "hift.m_source.l_linear.bias", err);
    if (err.size()) return false;
    out.source.resize(L);
    parallel_for(L, [&](int64_t t) {
        float acc = lb[0];
        for (int h = 0; h < NHARM; ++h) acc += out.sine_waves[(size_t) t * NHARM + h] * lw[h];
        out.source[t] = tanhf(acc);
    });
    Tensor discarded({L});
    rng.normal(discarded.p(), L);
    parallel_for(L, [&](int64_t t) { discarded.p()[t] *= 0.1f / 3.f; });

    return hift_decode(m, mel, Tm, out.source.data(), L, out, err);
    return true;
}

}  // namespace basalt::models::cosyvoice2
