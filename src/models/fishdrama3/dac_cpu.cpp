// src/models/fishdrama3/dac_cpu.cpp - Drama 3 DAC decode on host FP32 (from_indices → wav).
#include "basalt/models/fishdrama3/dac_cpu.hpp"

#include "basalt/core/progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace basalt::models::fishdrama3 {
namespace {

constexpr float kNormEps = 1e-5f;
constexpr int kPostDim = 1024;
constexpr int kPostHeads = 16;
constexpr int kPostHeadDim = 64;
constexpr int kPostInter = 3072;
constexpr int kPostLayers = 8;
constexpr int kPostWindow = 128;
constexpr int kEncoderWindow = 512;   // EncoderBlock's WindowLimitedTransformer uses ModelArgs' default window
constexpr float kRopeBase = 10000.f;

bool get_tensor(const AudioPack& pack, const std::string& name, std::vector<uint8_t>& bytes,
                std::vector<int64_t>& shape, std::string& err) {
    const auto it = pack.codec.by_name.find(name);
    if (it == pack.codec.by_name.end()) {
        err = "codec: missing " + name;
        return false;
    }
    const RawTensor& t = pack.codec.index[it->second];
    if (t.dtype != "F32") {
        err = name + ": dtype " + t.dtype + ", expected F32";
        return false;
    }
    shape = t.shape;
    return pack.read_tensor(pack.codec, t, bytes, err);
}

void fold_weight_norm(const float* g, const float* v, int64_t out_c, int64_t rest, float* w) {
    // w[o, ...] = g[o] * v[o, ...] / ||v[o, ...]||
    for (int64_t o = 0; o < out_c; ++o) {
        double ss = 0;
        const float* row = v + o * rest;
        for (int64_t i = 0; i < rest; ++i) ss += (double) row[i] * (double) row[i];
        const float inv = (float) (1.0 / std::sqrt(ss + 1e-12));
        const float go = g[o];
        float* out = w + o * rest;
        for (int64_t i = 0; i < rest; ++i) out[i] = go * row[i] * inv;
    }
}

void snake(const float* x, const float* alpha, int C, int T, float* y) {
    for (int c = 0; c < C; ++c) {
        const float a = alpha[c];
        const float inv = 1.0f / (a + 1e-9f);
        for (int t = 0; t < T; ++t) {
            const float v = x[(size_t) c * T + t];
            const float s = std::sin(a * v);
            y[(size_t) c * T + t] = v + inv * s * s;
        }
    }
}

void gelu(float* x, int n) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));   // exact GELU (nn.GELU default)
    }
}

void rms_norm(const float* x, const float* w, int T, int D, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* row = x + (size_t) t * D;
        double ss = 0;
        for (int i = 0; i < D; ++i) ss += (double) row[i] * (double) row[i];
        const float scale = (float) (1.0 / std::sqrt(ss / (double) D + (double) kNormEps));
        float* out = y + (size_t) t * D;
        for (int i = 0; i < D; ++i) out[i] = row[i] * scale * w[i];
    }
}

void layer_norm(const float* x, const float* w, const float* b, int T, int D, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* row = x + (size_t) t * D;
        double mean = 0;
        for (int i = 0; i < D; ++i) mean += row[i];
        mean /= (double) D;
        double var = 0;
        for (int i = 0; i < D; ++i) {
            const double d = row[i] - mean;
            var += d * d;
        }
        const float inv = (float) (1.0 / std::sqrt(var / (double) D + 1e-6));
        float* out = y + (size_t) t * D;
        for (int i = 0; i < D; ++i) out[i] = ((float) (row[i] - mean) * inv) * w[i] + b[i];
    }
}

// Linear: W [out, in], y = x @ W^T (+b)
void linear(const float* W, const float* b, const float* x, int T, int in, int out, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t) t * in;
        float* yr = y + (size_t) t * out;
        for (int o = 0; o < out; ++o) {
            const float* wrow = W + (size_t) o * in;
            double acc = b ? b[o] : 0.0;
            for (int i = 0; i < in; ++i) acc += (double) wrow[i] * (double) xr[i];
            yr[o] = (float) acc;
        }
    }
}

void apply_rope_bt_hd(float* x /*[T, H, D]*/, int T, int H, int D, float base) {
    // Interleaved pairs (descript / fish DAC apply_rotary_emb).
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float* row = x + ((size_t) t * H + h) * D;
            for (int i = 0; i < D; i += 2) {
                const float freq = 1.0f / std::pow(base, (float) (i / 2) / (float) (D / 2));
                const float angle = (float) t * freq;
                const float c = std::cos(angle), s = std::sin(angle);
                const float a = row[i], b = row[i + 1];
                row[i] = a * c - b * s;
                row[i + 1] = a * s + b * c;
            }
        }
    }
}

void softmax_row(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    double z = 0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - m);
        z += x[i];
    }
    const float inv = (float) (1.0 / z);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// Causal left-pad conv1d. W [out, in/groups, k], groups=1 or depthwise (groups=C, in_per=1).
void conv1d_causal(const float* W, const float* B, const float* x, int Cin, int Cout, int T, int K, int stride,
                   int dilation, int groups, std::vector<float>& y) {
    const int pad = (K - 1) * dilation + 1 - stride;   // CausalConvNet.padding
    // Length after left pad + optional right extra so ceil frames match torch get_extra_padding.
    const int kernel_eff = (K - 1) * dilation + 1;
    // Match get_extra_padding_for_conv1d(x, kernel_size, stride, pad):
    const float n_frames2 = ((float) T - (float) kernel_eff + (float) pad) / (float) stride + 1.f;
    const int ideal = ((int) std::ceil(n_frames2) - 1) * stride + (kernel_eff - pad);
    const int extra = ideal - T;
    const int Tin = T + pad + std::max(extra, 0);
    std::vector<float> xp((size_t) Cin * Tin, 0.f);
    for (int c = 0; c < Cin; ++c)
        std::memcpy(xp.data() + (size_t) c * Tin + pad, x + (size_t) c * T, (size_t) T * sizeof(float));

    const int Tout = (Tin - kernel_eff) / stride + 1;
    y.assign((size_t) Cout * Tout, 0.f);
    const int in_per = Cin / groups;
    const int out_per = Cout / groups;
    for (int g = 0; g < groups; ++g) {
        for (int oc = 0; oc < out_per; ++oc) {
            const int o = g * out_per + oc;
            for (int t = 0; t < Tout; ++t) {
                double acc = B ? B[o] : 0.0;
                for (int ic = 0; ic < in_per; ++ic) {
                    const int i = g * in_per + ic;
                    const float* wrow = W + ((size_t) o * in_per + ic) * K;
                    for (int k = 0; k < K; ++k) {
                        const int ti = t * stride + k * dilation;
                        acc += (double) wrow[k] * (double) xp[(size_t) i * Tin + ti];
                    }
                }
                y[(size_t) o * Tout + t] = (float) acc;
            }
        }
    }
}

// ConvTranspose1d then unpad (kernel - stride). W PyTorch [Cin, Cout, K].
void conv_transpose_causal(const float* W, const float* B, const float* x, int Cin, int Cout, int T, int K,
                           int stride, std::vector<float>& y) {
    const int Tout_raw = (T - 1) * stride + K;
    std::vector<float> raw((size_t) Cout * Tout_raw, 0.f);
    for (int oc = 0; oc < Cout; ++oc) {
        for (int t = 0; t < T; ++t) {
            for (int ic = 0; ic < Cin; ++ic) {
                const float xv = x[(size_t) ic * T + t];
                if (xv == 0.f) continue;
                const float* w = W + ((size_t) ic * Cout + oc) * K;
                for (int k = 0; k < K; ++k) {
                    raw[(size_t) oc * Tout_raw + t * stride + k] += w[k] * xv;
                }
            }
        }
        if (B) {
            for (int t = 0; t < Tout_raw; ++t) raw[(size_t) oc * Tout_raw + t] += B[oc];
        }
    }
    // CausalTransConvNet: padding_right = ceil(pad), padding_left = pad - padding_right.
    // For integer pad this is (pad, 0) — strip only on the right.
    const int pad = K - stride;
    const int pad_right = (int) std::ceil((double) pad);
    const int pad_left = pad - pad_right;
    const int Tout = Tout_raw - pad_left - pad_right;
    y.assign((size_t) Cout * Tout, 0.f);
    for (int oc = 0; oc < Cout; ++oc)
        std::memcpy(y.data() + (size_t) oc * Tout, raw.data() + (size_t) oc * Tout_raw + pad_left,
                    (size_t) Tout * sizeof(float));
}

}  // namespace

// ---- DacCpu methods -------------------------------------------------------

DacCpu::Tensor DacCpu::take(std::vector<float>& pool, const float* src, int64_t n0, int64_t n1, int64_t n2) {
    Tensor t;
    t.n0 = n0;
    t.n1 = n1;
    t.n2 = n2;
    const int64_t n = t.numel();
    t.off = pool.size();
    pool.resize(t.off + (size_t) n);
    if (src) std::memcpy(pool.data() + t.off, src, (size_t) n * sizeof(float));
    return t;
}

bool DacCpu::load_f32(const AudioPack& pack, const std::string& name, std::vector<float>& out,
                      std::vector<int64_t>& shape, std::string& err) const {
    std::vector<uint8_t> bytes;
    if (!get_tensor(pack, name, bytes, shape, err)) return false;
    out.resize(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return true;
}

bool DacCpu::fold_wn(const AudioPack& pack, const std::string& prefix, Tensor& w, Tensor& b, std::string& err) {
    // weight_g / weight_v style (quantizer projections).
    std::vector<float> g, v, bias;
    std::vector<int64_t> sg, sv, sb;
    if (!load_f32(pack, prefix + ".weight_g", g, sg, err)) return false;
    if (!load_f32(pack, prefix + ".weight_v", v, sv, err)) return false;
    if (!load_f32(pack, prefix + ".bias", bias, sb, err)) return false;
    if (sv.size() != 3 || sv[0] <= 0 || sv[1] <= 0 || sv[2] <= 0) {
        err = prefix + ": weight_v shape";
        return false;
    }
    const int64_t out_c = sv[0], rest = sv[1] * sv[2];
    if ((int64_t) g.size() < out_c || (int64_t) v.size() != out_c * rest || (int64_t) bias.size() != out_c) {
        err = prefix + ": weight_norm shape mismatch";
        return false;
    }
    std::vector<float> folded((size_t) out_c * rest);
    // g may be [out,1,1]
    std::vector<float> g1((size_t) out_c);
    for (int64_t o = 0; o < out_c; ++o) g1[(size_t) o] = g[(size_t) o];
    fold_weight_norm(g1.data(), v.data(), out_c, rest, folded.data());
    w = take(folded_, folded.data(), sv[0], sv[1], sv[2]);
    b = take(folded_, bias.data(), (int64_t) bias.size());
    return true;
}

bool DacCpu::fold_wn_param(const AudioPack& pack, const std::string& prefix, Tensor& w, Tensor& b, std::string& err) {
    // parametrizations.weight.original0 / original1 (decoder CausalWNConv*).
    std::vector<float> g, v, bias;
    std::vector<int64_t> sg, sv, sb;
    if (!load_f32(pack, prefix + ".parametrizations.weight.original0", g, sg, err)) return false;
    if (!load_f32(pack, prefix + ".parametrizations.weight.original1", v, sv, err)) return false;
    if (!load_f32(pack, prefix + ".bias", bias, sb, err)) return false;
    if (sv.size() != 3 || sv[0] <= 0 || sv[1] <= 0 || sv[2] <= 0) {
        err = prefix + ": original1 shape";
        return false;
    }
    const int64_t out_c = sv[0], rest = sv[1] * sv[2];
    // Conv1d bias is [out=sv[0]]; ConvTranspose1d weight is [in,out,k] and its bias is [sv[1]].
    if ((int64_t) g.size() < out_c || (int64_t) v.size() != out_c * rest ||
        ((int64_t) bias.size() != sv[0] && (int64_t) bias.size() != sv[1])) {
        err = prefix + ": weight_norm shape mismatch";
        return false;
    }
    std::vector<float> folded((size_t) out_c * rest);
    std::vector<float> g1((size_t) out_c);
    for (int64_t o = 0; o < out_c; ++o) g1[(size_t) o] = g[(size_t) o];
    fold_weight_norm(g1.data(), v.data(), out_c, rest, folded.data());
    w = take(folded_, folded.data(), sv[0], sv[1], sv[2]);
    b = take(folded_, bias.data(), (int64_t) bias.size());
    return true;
}

bool DacCpu::bind(const AudioPack& pack, std::string& err) {
    folded_.clear();
    folded_.reserve(64u << 20);

    // Semantic codebook + out_proj
    {
        std::vector<float> cb;
        std::vector<int64_t> sh;
        if (!load_f32(pack, "quantizer.semantic_quantizer.quantizers.0.codebook.weight", cb, sh, err)) return false;
        if (sh.size() != 2 || sh[0] != semantic_size_ || sh[1] != codebook_dim_) {
            err = "codec: semantic codebook shape";
            return false;
        }
        sem_codebook_ = take(folded_, cb.data(), sh[0], sh[1]);
        if (!fold_wn(pack, "quantizer.semantic_quantizer.quantizers.0.out_proj", sem_out_w_, sem_out_b_, err))
            return false;
    }
    res_codebook_.resize((size_t) n_residual_);
    res_out_w_.resize((size_t) n_residual_);
    res_out_b_.resize((size_t) n_residual_);
    for (int i = 0; i < n_residual_; ++i) {
        const std::string p = "quantizer.quantizer.quantizers." + std::to_string(i);
        std::vector<float> cb;
        std::vector<int64_t> sh;
        if (!load_f32(pack, p + ".codebook.weight", cb, sh, err)) return false;
        if (sh.size() != 2 || sh[0] != residual_size_ || sh[1] != codebook_dim_) {
            err = p + ": codebook shape";
            return false;
        }
        res_codebook_[(size_t) i] = take(folded_, cb.data(), sh[0], sh[1]);
        if (!fold_wn(pack, p + ".out_proj", res_out_w_[(size_t) i], res_out_b_[(size_t) i], err)) return false;
    }

    // post_module layers
    {
        std::vector<float> nw;
        std::vector<int64_t> sh;
        if (!load_f32(pack, "quantizer.post_module.norm.weight", nw, sh, err)) return false;
        if (sh.size() != 1 || sh[0] != kPostDim) {
            err = "codec: post_module norm shape";
            return false;
        }
        post_norm_ = take(folded_, nw.data(), sh[0]);
    }
    post_.resize((size_t) kPostLayers);
    for (int i = 0; i < kPostLayers; ++i) {
        PostLayer& L = post_[(size_t) i];
        const std::string p = "quantizer.post_module.layers." + std::to_string(i);
        auto load2 = [&](const std::string& name, Tensor& dst) -> bool {
            std::vector<float> v;
            std::vector<int64_t> sh;
            if (!load_f32(pack, name, v, sh, err)) return false;
            if (sh.size() == 1) dst = take(folded_, v.data(), sh[0]);
            else if (sh.size() == 2) dst = take(folded_, v.data(), sh[0], sh[1]);
            else {
                err = name + ": unexpected rank";
                return false;
            }
            return true;
        };
        if (!load2(p + ".attention.wqkv.weight", L.wqkv)) return false;
        if (!load2(p + ".attention.wo.weight", L.wo)) return false;
        if (!load2(p + ".feed_forward.w1.weight", L.w1)) return false;
        if (!load2(p + ".feed_forward.w3.weight", L.w3)) return false;
        if (!load2(p + ".feed_forward.w2.weight", L.w2)) return false;
        if (!load2(p + ".attention_norm.weight", L.attn_norm)) return false;
        if (!load2(p + ".ffn_norm.weight", L.ffn_norm)) return false;
        if (!load2(p + ".attention_layer_scale.gamma", L.attn_scale)) return false;
        if (!load2(p + ".ffn_layer_scale.gamma", L.ffn_scale)) return false;
    }

    // upsample stages (reversed factors [2,2] → stage0 then stage1 in forward order)
    up_.resize(2);
    for (int s = 0; s < 2; ++s) {
        UpsampleStage& U = up_[(size_t) s];
        const std::string p = "quantizer.upsample." + std::to_string(s);
        auto load = [&](const std::string& name, Tensor& dst) -> bool {
            std::vector<float> v;
            std::vector<int64_t> sh;
            if (!load_f32(pack, name, v, sh, err)) return false;
            if (sh.size() == 1) dst = take(folded_, v.data(), sh[0]);
            else if (sh.size() == 2) dst = take(folded_, v.data(), sh[0], sh[1]);
            else if (sh.size() == 3) dst = take(folded_, v.data(), sh[0], sh[1], sh[2]);
            else {
                err = name + ": rank";
                return false;
            }
            return true;
        };
        if (!load(p + ".0.conv.weight", U.t_w)) return false;
        if (!load(p + ".0.conv.bias", U.t_b)) return false;
        if (!load(p + ".1.gamma", U.gamma)) return false;
        if (!load(p + ".1.dwconv.conv.weight", U.dw_w)) return false;
        if (!load(p + ".1.dwconv.conv.bias", U.dw_b)) return false;
        if (!load(p + ".1.norm.weight", U.norm_w)) return false;
        if (!load(p + ".1.norm.bias", U.norm_b)) return false;
        if (!load(p + ".1.pwconv1.weight", U.pw1_w)) return false;
        if (!load(p + ".1.pwconv1.bias", U.pw1_b)) return false;
        if (!load(p + ".1.pwconv2.weight", U.pw2_w)) return false;
        if (!load(p + ".1.pwconv2.bias", U.pw2_b)) return false;
    }

    // decoder
    if (!fold_wn_param(pack, "decoder.model.0.conv", dec0_.w, dec0_.b, err)) return false;
    dec0_.stride = 1;
    const int rates[4] = {8, 8, 4, 2};
    int ch = 1536;
    for (int bi = 0; bi < 4; ++bi) {
        DecoderBlock& B = dec_blocks_[bi];
        const std::string bp = "decoder.model." + std::to_string(bi + 1) + ".block";
        std::vector<float> a;
        std::vector<int64_t> sh;
        if (!load_f32(pack, bp + ".0.alpha", a, sh, err)) return false;
        if (sh.size() < 2 || sh[1] <= 0 || sh[1] > (int64_t) a.size()) {
            err = bp + ".0.alpha: bad shape";
            return false;
        }
        B.snake_alpha = take(folded_, a.data(), sh[1]);   // [1,C,1] → use C
        if (!fold_wn_param(pack, bp + ".1.conv", B.up.w, B.up.b, err)) return false;
        B.up.transpose = true;
        B.up.stride = rates[bi];
        const int dil[3] = {1, 3, 9};
        for (int r = 0; r < 3; ++r) {
            ResidualUnit& U = B.ru[r];
            const std::string rp = bp + "." + std::to_string(r + 2) + ".block";
            if (!load_f32(pack, rp + ".0.alpha", a, sh, err)) return false;
            if (sh.size() < 2 || sh[1] <= 0 || sh[1] > (int64_t) a.size()) {
                err = rp + ".0.alpha: bad shape";
                return false;
            }
            U.alpha0 = take(folded_, a.data(), sh[1]);
            if (!fold_wn_param(pack, rp + ".1.conv", U.conv7.w, U.conv7.b, err)) return false;
            U.conv7.dilation = dil[r];
            U.conv7.stride = 1;
            if (!load_f32(pack, rp + ".2.alpha", a, sh, err)) return false;
            if (sh.size() < 2 || sh[1] <= 0 || sh[1] > (int64_t) a.size()) {
                err = rp + ".2.alpha: bad shape";
                return false;
            }
            U.alpha1 = take(folded_, a.data(), sh[1]);
            if (!fold_wn_param(pack, rp + ".3.conv", U.conv1.w, U.conv1.b, err)) return false;
            U.conv1.stride = 1;
        }
        ch /= 2;
        (void) ch;
    }
    {
        std::vector<float> a;
        std::vector<int64_t> sh;
        if (!load_f32(pack, "decoder.model.5.alpha", a, sh, err)) { return false; }
        if (sh.size() < 2 || sh[1] <= 0 || sh[1] > (int64_t) a.size()) {
            err = "codec: decoder.model.5.alpha shape";
            return false;
        }
        dec_final_alpha_ = take(folded_, a.data(), sh[1]);
        if (!fold_wn_param(pack, "decoder.model.6.conv", dec_final_.w, dec_final_.b, err)) return false;
    }
    return true;
}

bool DacCpu::load(const AudioPack& pack, std::string& err) {
    sample_rate_ = pack.geo.sample_rate;
    frame_samples_ = pack.geo.frame_samples;
    hop_length_ = 512;
    frame_length_ = hop_length_ * 4;
    if (!bind(pack, err)) return false;
    if (!bind_encoder(pack, err)) return false;
    return true;
}

bool DacCpu::load_plain_conv(const AudioPack& pack, const std::string& prefix, Conv1d& c, int stride, std::string& err) {
    std::vector<float> w, b;
    std::vector<int64_t> sw, sb;
    if (!load_f32(pack, prefix + ".weight", w, sw, err)) return false;
    if (!load_f32(pack, prefix + ".bias", b, sb, err)) return false;
    if (sw.size() != 3 || sw[0] <= 0 || sw[1] <= 0 || sw[2] <= 0 || (int64_t) b.size() != sw[0]) {
        err = prefix + ": weight shape";
        return false;
    }
    c.w = take(folded_, w.data(), sw[0], sw[1], sw[2]);
    c.b = take(folded_, b.data(), (int64_t) b.size());
    c.stride = stride;
    c.dilation = 1;
    c.transpose = false;
    return true;
}

bool DacCpu::run_post_like(const std::vector<PostLayer>& layers, const Tensor& norm, std::vector<float>& x, int T,
                           int window, std::string& err) const {
    if (T < 1) {
        err = "dac: empty transformer sequence";
        return false;
    }
    std::vector<float> scratch((size_t) T * kPostDim);
    std::vector<float> qkv((size_t) T * 3 * kPostDim);
    std::vector<float> attn_out((size_t) T * kPostDim);
    std::vector<float> ff_a((size_t) T * kPostInter), ff_b((size_t) T * kPostInter);
    for (size_t li = 0; li < layers.size(); ++li) {
        basalt::core::progress_at("speak dac", (int64_t) li);
        basalt::core::progress_beat();
        const PostLayer& L = layers[li];
        rms_norm(x.data(), L.attn_norm.data(folded_), T, kPostDim, scratch.data());
        linear(L.wqkv.data(folded_), nullptr, scratch.data(), T, kPostDim, 3 * kPostDim, qkv.data());
        std::vector<float> q((size_t) T * kPostDim), k((size_t) T * kPostDim), v((size_t) T * kPostDim);
        for (int t = 0; t < T; ++t) {
            std::memcpy(q.data() + (size_t) t * kPostDim, qkv.data() + (size_t) t * 3 * kPostDim,
                        (size_t) kPostDim * sizeof(float));
            std::memcpy(k.data() + (size_t) t * kPostDim, qkv.data() + (size_t) t * 3 * kPostDim + kPostDim,
                        (size_t) kPostDim * sizeof(float));
            std::memcpy(v.data() + (size_t) t * kPostDim, qkv.data() + (size_t) t * 3 * kPostDim + 2 * kPostDim,
                        (size_t) kPostDim * sizeof(float));
        }
        apply_rope_bt_hd(q.data(), T, kPostHeads, kPostHeadDim, kRopeBase);
        apply_rope_bt_hd(k.data(), T, kPostHeads, kPostHeadDim, kRopeBase);
        const float scale = 1.0f / std::sqrt((float) kPostHeadDim);
        std::vector<float> scores(T);
        std::fill(attn_out.begin(), attn_out.end(), 0.f);
        for (int h = 0; h < kPostHeads; ++h) {
            for (int qi = 0; qi < T; ++qi) {
                const int start = std::max(0, qi - window + 1);
                for (int kj = start; kj <= qi; ++kj) {
                    const float* qr = q.data() + ((size_t) qi * kPostHeads + h) * kPostHeadDim;
                    const float* kr = k.data() + ((size_t) kj * kPostHeads + h) * kPostHeadDim;
                    double dot = 0;
                    for (int d = 0; d < kPostHeadDim; ++d) dot += (double) qr[d] * (double) kr[d];
                    scores[kj] = (float) dot * scale;
                }
                const int n = qi - start + 1;
                softmax_row(scores.data() + start, n);
                float* out = attn_out.data() + ((size_t) qi * kPostHeads + h) * kPostHeadDim;
                std::fill(out, out + kPostHeadDim, 0.f);
                for (int kj = start; kj <= qi; ++kj) {
                    const float* vr = v.data() + ((size_t) kj * kPostHeads + h) * kPostHeadDim;
                    const float a = scores[kj];
                    for (int d = 0; d < kPostHeadDim; ++d) out[d] += a * vr[d];
                }
            }
        }
        linear(L.wo.data(folded_), nullptr, attn_out.data(), T, kPostDim, kPostDim, scratch.data());
        for (int i = 0; i < T * kPostDim; ++i) x[(size_t) i] += scratch[(size_t) i] * L.attn_scale.data(folded_)[i % kPostDim];
        rms_norm(x.data(), L.ffn_norm.data(folded_), T, kPostDim, scratch.data());
        linear(L.w1.data(folded_), nullptr, scratch.data(), T, kPostDim, kPostInter, ff_a.data());
        linear(L.w3.data(folded_), nullptr, scratch.data(), T, kPostDim, kPostInter, ff_b.data());
        for (int i = 0; i < T * kPostInter; ++i) {
            const float a = ff_a[(size_t) i];
            ff_a[(size_t) i] = (a / (1.0f + std::exp(-a))) * ff_b[(size_t) i];
        }
        linear(L.w2.data(folded_), nullptr, ff_a.data(), T, kPostInter, kPostDim, scratch.data());
        for (int i = 0; i < T * kPostDim; ++i) x[(size_t) i] += scratch[(size_t) i] * L.ffn_scale.data(folded_)[i % kPostDim];
    }
    rms_norm(x.data(), norm.data(folded_), T, kPostDim, scratch.data());
    x.swap(scratch);
    return true;
}

bool DacCpu::from_indices(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav,
                          std::string& err) const {
    if (num_codebooks != 1 + n_residual_ || T < 1) {
        err = "dac: codes shape";
        return false;
    }
    // z_q: [C=1024, T] channels-first
    std::vector<float> z((size_t) latent_dim_ * T, 0.f);

    auto add_codebook = [&](const Tensor& codebook, const Tensor& out_w, const Tensor& out_b, const int32_t* ids,
                            int vocab) {
        // decode_code → [B, dim, T]; out_proj 1x1 conv
        std::vector<float> zp((size_t) codebook_dim_ * T);
        for (int t = 0; t < T; ++t) {
            int id = ids[t];
            id = std::clamp(id, 0, vocab - 1);
            const float* row = codebook.data(folded_) + (size_t) id * codebook_dim_;
            for (int d = 0; d < codebook_dim_; ++d) zp[(size_t) d * T + t] = row[d];
        }
        // out_proj: W [1024, 8, 1]
        for (int o = 0; o < latent_dim_; ++o) {
            for (int t = 0; t < T; ++t) {
                double acc = out_b.data(folded_)[o];
                for (int d = 0; d < codebook_dim_; ++d)
                    acc += (double) out_w.data(folded_)[(size_t) o * codebook_dim_ + d] * (double) zp[(size_t) d * T + t];
                z[(size_t) o * T + t] += (float) acc;
            }
        }
    };

    basalt::core::progress_at("speak dac", T);
    basalt::core::progress_beat();
    add_codebook(sem_codebook_, sem_out_w_, sem_out_b_, codes, semantic_size_);
    for (int i = 0; i < n_residual_; ++i)
        add_codebook(res_codebook_[(size_t) i], res_out_w_[(size_t) i], res_out_b_[(size_t) i],
                     codes + (size_t) (i + 1) * T, residual_size_);

    // post_module: channels_first → (B,T,D), window-limited transformer, back.
    std::vector<float> x((size_t) T * kPostDim);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < kPostDim; ++d) x[(size_t) t * kPostDim + d] = z[(size_t) d * T + t];
    if (!run_post_like(post_, post_norm_, x, T, kPostWindow, err)) return false;

    // back to channels-first
    z.assign((size_t) latent_dim_ * T, 0.f);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < kPostDim; ++d) z[(size_t) d * T + t] = x[(size_t) t * kPostDim + d];

    // upsample ×2
    int cur_T = T;
    std::vector<float> cur = std::move(z);
    for (int s = 0; s < 2; ++s) {
        const UpsampleStage& U = up_[(size_t) s];
        std::vector<float> up;
        conv_transpose_causal(U.t_w.data(folded_), U.t_b.data(folded_), cur.data(), kPostDim, kPostDim, cur_T, /*K=*/2, /*stride=*/2,
                              up);
        cur_T = (int) (up.size() / (size_t) kPostDim);

        // ConvNeXt: dwconv (depthwise causal) → LN → pw1 → GELU → pw2 → gamma → residual
        std::vector<float> dw;
        conv1d_causal(U.dw_w.data(folded_), U.dw_b.data(folded_), up.data(), kPostDim, kPostDim, cur_T, /*K=*/7, /*stride=*/1,
                      /*dilation=*/1, /*groups=*/kPostDim, dw);
        const int Tw = (int) (dw.size() / (size_t) kPostDim);
        // to (T, C)
        std::vector<float> seq((size_t) Tw * kPostDim);
        for (int t = 0; t < Tw; ++t)
            for (int c = 0; c < kPostDim; ++c) seq[(size_t) t * kPostDim + c] = dw[(size_t) c * Tw + t];
        std::vector<float> normed((size_t) Tw * kPostDim);
        layer_norm(seq.data(), U.norm_w.data(folded_), U.norm_b.data(folded_), Tw, kPostDim, normed.data());
        std::vector<float> h((size_t) Tw * (kPostDim * 4));
        linear(U.pw1_w.data(folded_), U.pw1_b.data(folded_), normed.data(), Tw, kPostDim, kPostDim * 4, h.data());
        gelu(h.data(), Tw * kPostDim * 4);
        linear(U.pw2_w.data(folded_), U.pw2_b.data(folded_), h.data(), Tw, kPostDim * 4, kPostDim, normed.data());
        for (int t = 0; t < Tw; ++t)
            for (int c = 0; c < kPostDim; ++c)
                normed[(size_t) t * kPostDim + c] *= U.gamma.data(folded_)[c];
        // residual in channels-first vs up (match Tw)
        cur.assign((size_t) kPostDim * Tw, 0.f);
        for (int t = 0; t < Tw; ++t)
            for (int c = 0; c < kPostDim; ++c)
                cur[(size_t) c * Tw + t] = up[(size_t) c * Tw + t] + normed[(size_t) t * kPostDim + c];
        cur_T = Tw;
    }
    // decoder
    auto run_conv = [&](const Conv1d& C, const float* in, int Cin, int Cout, int Tin, int K, int groups,
                        std::vector<float>& out) {
        if (C.transpose)
            conv_transpose_causal(C.w.data(folded_), C.b.data(folded_), in, Cin, Cout, Tin, K, C.stride, out);
        else
            conv1d_causal(C.w.data(folded_), C.b.data(folded_), in, Cin, Cout, Tin, K, C.stride, C.dilation, groups, out);
    };

    std::vector<float> d;
    // first: 1024 → 1536, k=7
    run_conv(dec0_, cur.data(), 1024, 1536, cur_T, /*K=*/(int) dec0_.w.n2, 1, d);
    cur_T = (int) (d.size() / 1536u);
    cur.swap(d);

    int chin = 1536;
    const int rates[4] = {8, 8, 4, 2};
    for (int bi = 0; bi < 4; ++bi) {
        basalt::core::progress_at("speak dac", 100 + bi);
        basalt::core::progress_beat();
        const DecoderBlock& B = dec_blocks_[bi];
        const int chout = chin / 2;
        // Snake
        std::vector<float> sn((size_t) chin * cur_T);
        snake(cur.data(), B.snake_alpha.data(folded_), chin, cur_T, sn.data());
        // upsample transpose: kernel = 2*stride
        std::vector<float> up;
        conv_transpose_causal(B.up.w.data(folded_), B.up.b.data(folded_), sn.data(), chin, chout, cur_T, 2 * rates[bi], rates[bi], up);
        cur_T = (int) (up.size() / (size_t) chout);
        cur.swap(up);

        for (int r = 0; r < 3; ++r) {
            const ResidualUnit& U = B.ru[r];
            std::vector<float> y = cur;   // residual input
            sn.resize((size_t) chout * cur_T);
            snake(cur.data(), U.alpha0.data(folded_), chout, cur_T, sn.data());
            std::vector<float> c7;
            conv1d_causal(U.conv7.w.data(folded_), U.conv7.b.data(folded_), sn.data(), chout, chout, cur_T, /*K=*/7, 1, U.conv7.dilation,
                          1, c7);
            const int T7 = (int) (c7.size() / (size_t) chout);
            sn.resize((size_t) chout * T7);
            snake(c7.data(), U.alpha1.data(folded_), chout, T7, sn.data());
            std::vector<float> c1;
            conv1d_causal(U.conv1.w.data(folded_), U.conv1.b.data(folded_), sn.data(), chout, chout, T7, /*K=*/1, 1, 1, 1, c1);
            const int T1 = (int) (c1.size() / (size_t) chout);
            // causal residual: if lengths differ, drop from the end of x
            const int Tin = (int) (y.size() / (size_t) chout);
            const int drop = Tin - T1;
            cur.assign((size_t) chout * T1, 0.f);
            for (int c = 0; c < chout; ++c)
                for (int t = 0; t < T1; ++t) {
                    const float xv = y[(size_t) c * Tin + t];   // keep the left (causal) part
                    (void) drop;
                    cur[(size_t) c * T1 + t] = xv + c1[(size_t) c * T1 + t];
                }
            cur_T = T1;
        }
        chin = chout;
    }

    // final snake + conv + tanh
    std::vector<float> snf((size_t) chin * cur_T);
    snake(cur.data(), dec_final_alpha_.data(folded_), chin, cur_T, snf.data());
    std::vector<float> out1;
    conv1d_causal(dec_final_.w.data(folded_), dec_final_.b.data(folded_), snf.data(), chin, 1, cur_T, /*K=*/7, 1, 1, 1, out1);
    wav.resize(out1.size());
    for (size_t i = 0; i < out1.size(); ++i) wav[i] = std::tanh(out1[i]);
    return true;
}

bool DacCpu::bind_encoder(const AudioPack& pack, std::string& err) {
    encoder_bound_ = false;
    auto load_ru = [&](const std::string& prefix, EncResidual& U, int ch) -> bool {
        std::vector<float> a;
        std::vector<int64_t> sh;
        if (!load_f32(pack, prefix + ".block.0.alpha", a, sh, err)) return false;
        U.alpha0 = take(folded_, a.data(), ch);
        if (!fold_wn_param(pack, prefix + ".block.1.conv", U.conv7.w, U.conv7.b, err)) return false;
        U.conv7.dilation = 1;   // set by caller for dilation variants
        if (!load_f32(pack, prefix + ".block.2.alpha", a, sh, err)) return false;
        U.alpha1 = take(folded_, a.data(), ch);
        if (!fold_wn_param(pack, prefix + ".block.3.conv", U.conv1.w, U.conv1.b, err)) return false;
        return true;
    };
    auto load_tf = [&](const std::string& prefix, Tensor& norm, std::vector<PostLayer>& layers, int n_layers) -> bool {
        std::vector<float> nw;
        std::vector<int64_t> sh;
        if (!load_f32(pack, prefix + ".norm.weight", nw, sh, err)) return false;
        norm = take(folded_, nw.data(), sh[0]);
        layers.resize((size_t) n_layers);
        for (int i = 0; i < n_layers; ++i) {
            PostLayer& L = layers[(size_t) i];
            const std::string p = prefix + ".layers." + std::to_string(i);
            auto load2 = [&](const std::string& name, Tensor& dst) -> bool {
                std::vector<float> v;
                std::vector<int64_t> s;
                if (!load_f32(pack, name, v, s, err)) return false;
                if (s.size() == 1) dst = take(folded_, v.data(), s[0]);
                else if (s.size() == 2) dst = take(folded_, v.data(), s[0], s[1]);
                else {
                    err = name + ": unexpected rank";
                    return false;
                }
                return true;
            };
            if (!load2(p + ".attention.wqkv.weight", L.wqkv)) return false;
            if (!load2(p + ".attention.wo.weight", L.wo)) return false;
            if (!load2(p + ".feed_forward.w1.weight", L.w1)) return false;
            if (!load2(p + ".feed_forward.w3.weight", L.w3)) return false;
            if (!load2(p + ".feed_forward.w2.weight", L.w2)) return false;
            if (!load2(p + ".attention_norm.weight", L.attn_norm)) return false;
            if (!load2(p + ".ffn_norm.weight", L.ffn_norm)) return false;
            if (!load2(p + ".attention_layer_scale.gamma", L.attn_scale)) return false;
            if (!load2(p + ".ffn_layer_scale.gamma", L.ffn_scale)) return false;
        }
        return true;
    };

    if (!fold_wn_param(pack, "encoder.block.0.conv", enc0_.w, enc0_.b, err)) return false;
    enc0_.stride = 1;

    const int strides[4] = {2, 4, 8, 8};
    const int ch_in[4] = {64, 128, 256, 512};
    const int ch_out[4] = {128, 256, 512, 1024};
    const int dilations[3] = {1, 3, 9};
    for (int bi = 0; bi < 4; ++bi) {
        EncBlock& B = enc_blocks_[bi];
        const std::string bp = "encoder.block." + std::to_string(bi + 1) + ".block.";
        for (int r = 0; r < 3; ++r) {
            if (!load_ru(bp + std::to_string(r), B.ru[r], ch_in[bi])) return false;
            B.ru[r].conv7.dilation = dilations[r];
            B.ru[r].conv7.stride = 1;
            B.ru[r].conv1.stride = 1;
            B.ru[r].conv1.dilation = 1;
        }
        std::vector<float> a;
        std::vector<int64_t> sh;
        if (!load_f32(pack, bp + "3.alpha", a, sh, err)) return false;
        B.snake_alpha = take(folded_, a.data(), ch_in[bi]);
        if (!fold_wn_param(pack, bp + "4.conv", B.down.w, B.down.b, err)) return false;
        B.down.stride = strides[bi];
        B.has_tf = (bi == 3);   // Drama 3: only last encoder block has WLT (4 layers)
        if (B.has_tf) {
            if (!load_tf(bp + "5", B.tf_norm, B.tf, 4)) return false;
        }
        (void) ch_out;
    }
    {
        std::vector<float> a;
        std::vector<int64_t> sh;
        if (!load_f32(pack, "encoder.block.5.alpha", a, sh, err)) return false;
        enc_final_alpha_ = take(folded_, a.data(), 1024);
        if (!fold_wn_param(pack, "encoder.block.6.conv", enc_final_.w, enc_final_.b, err)) return false;
        enc_final_.stride = 1;
    }

    // quantizer.downsample: plain conv weights + ConvNeXt
    for (int s = 0; s < 2; ++s) {
        DownStage& D = down_[s];
        const std::string p = "quantizer.downsample." + std::to_string(s);
        if (!load_plain_conv(pack, p + ".0.conv", D.conv, /*stride=*/2, err)) return false;
        std::vector<float> v;
        std::vector<int64_t> sh;
        auto take1 = [&](const std::string& name, Tensor& t) -> bool {
            if (!load_f32(pack, name, v, sh, err)) return false;
            if (sh.size() == 1) t = take(folded_, v.data(), sh[0]);
            else if (sh.size() == 2) t = take(folded_, v.data(), sh[0], sh[1]);
            else if (sh.size() == 3) t = take(folded_, v.data(), sh[0], sh[1], sh[2]);
            else {
                err = name + ": rank";
                return false;
            }
            return true;
        };
        if (!take1(p + ".1.gamma", D.gamma)) return false;
        if (!take1(p + ".1.dwconv.conv.weight", D.dw_w)) return false;
        if (!take1(p + ".1.dwconv.conv.bias", D.dw_b)) return false;
        if (!take1(p + ".1.norm.weight", D.norm_w)) return false;
        if (!take1(p + ".1.norm.bias", D.norm_b)) return false;
        if (!take1(p + ".1.pwconv1.weight", D.pw1_w)) return false;
        if (!take1(p + ".1.pwconv1.bias", D.pw1_b)) return false;
        if (!take1(p + ".1.pwconv2.weight", D.pw2_w)) return false;
        if (!take1(p + ".1.pwconv2.bias", D.pw2_b)) return false;
    }
    if (!load_tf("quantizer.pre_module", pre_norm_, pre_, 8)) return false;

    if (!fold_wn(pack, "quantizer.semantic_quantizer.quantizers.0.in_proj", sem_in_w_, sem_in_b_, err)) return false;
    res_in_w_.resize((size_t) n_residual_);
    res_in_b_.resize((size_t) n_residual_);
    for (int i = 0; i < n_residual_; ++i) {
        const std::string p = "quantizer.quantizer.quantizers." + std::to_string(i) + ".in_proj";
        if (!fold_wn(pack, p, res_in_w_[(size_t) i], res_in_b_[(size_t) i], err)) return false;
    }
    encoder_bound_ = true;
    return true;
}

bool DacCpu::encode_wav(const float* pcm, int n_samples, std::vector<int32_t>& codes, int& T, std::string& err) const {
    codes.clear();
    T = 0;
    if (!encoder_bound_) {
        err = "dac: encoder not bound";
        return false;
    }
    if (!pcm || n_samples < 1) {
        err = "dac: empty wav";
        return false;
    }
    // Pad to multiple of frame_length.
    const int right_pad = (int) ((std::ceil((double) n_samples / frame_length_) * frame_length_) - n_samples);
    const int Tin = n_samples + right_pad;
    std::vector<float> audio((size_t) Tin, 0.f);
    std::memcpy(audio.data(), pcm, (size_t) n_samples * sizeof(float));

    auto run_conv = [&](const Conv1d& C, const float* in, int Cin, int Cout, int Tcur, int K, int groups,
                        std::vector<float>& out) {
        conv1d_causal(C.w.data(folded_), C.b.data(folded_), in, Cin, Cout, Tcur, K, C.stride, C.dilation, groups, out);
    };

    // encoder.block.0: 1 → 64
    basalt::core::progress_at("speak encode", Tin);
    basalt::core::progress_beat();
    std::vector<float> cur;
    run_conv(enc0_, audio.data(), 1, 64, Tin, /*K=*/7, 1, cur);
    int cur_T = (int) (cur.size() / 64u);
    int chin = 64;
    const int strides[4] = {2, 4, 8, 8};

    for (int bi = 0; bi < 4; ++bi) {
        basalt::core::progress_at("speak encode", bi);
        basalt::core::progress_beat();
        const EncBlock& B = enc_blocks_[bi];
        const int chout = chin * 2;
        // 3 residual units at chin
        for (int r = 0; r < 3; ++r) {
            const EncResidual& U = B.ru[r];
            std::vector<float> y = cur;
            std::vector<float> sn((size_t) chin * cur_T);
            snake(cur.data(), U.alpha0.data(folded_), chin, cur_T, sn.data());
            std::vector<float> c7;
            conv1d_causal(U.conv7.w.data(folded_), U.conv7.b.data(folded_), sn.data(), chin, chin, cur_T, 7, 1,
                          U.conv7.dilation, 1, c7);
            const int T7 = (int) (c7.size() / (size_t) chin);
            sn.resize((size_t) chin * T7);
            snake(c7.data(), U.alpha1.data(folded_), chin, T7, sn.data());
            std::vector<float> c1;
            conv1d_causal(U.conv1.w.data(folded_), U.conv1.b.data(folded_), sn.data(), chin, chin, T7, 1, 1, 1, 1, c1);
            const int T1 = (int) (c1.size() / (size_t) chin);
            const int TinR = (int) (y.size() / (size_t) chin);
            cur.assign((size_t) chin * T1, 0.f);
            for (int c = 0; c < chin; ++c)
                for (int t = 0; t < T1; ++t) cur[(size_t) c * T1 + t] = y[(size_t) c * TinR + t] + c1[(size_t) c * T1 + t];
            cur_T = T1;
        }
        // snake + stride conv chin → chout
        std::vector<float> sn((size_t) chin * cur_T);
        snake(cur.data(), B.snake_alpha.data(folded_), chin, cur_T, sn.data());
        std::vector<float> down;
        const int K = 2 * strides[bi];
        conv1d_causal(B.down.w.data(folded_), B.down.b.data(folded_), sn.data(), chin, chout, cur_T, K, strides[bi], 1, 1,
                      down);
        cur.swap(down);
        cur_T = (int) (cur.size() / (size_t) chout);
        chin = chout;
        if (B.has_tf) {
            std::vector<float> seq((size_t) cur_T * kPostDim);
            for (int t = 0; t < cur_T; ++t)
                for (int d = 0; d < kPostDim; ++d) seq[(size_t) t * kPostDim + d] = cur[(size_t) d * cur_T + t];
            if (!run_post_like(B.tf, B.tf_norm, seq, cur_T, kEncoderWindow, err)) return false;
            for (int t = 0; t < cur_T; ++t)
                for (int d = 0; d < kPostDim; ++d) cur[(size_t) d * cur_T + t] = seq[(size_t) t * kPostDim + d];
        }
    }

    // final snake + conv
    std::vector<float> snf((size_t) chin * cur_T);
    snake(cur.data(), enc_final_alpha_.data(folded_), chin, cur_T, snf.data());
    std::vector<float> z;
    run_conv(enc_final_, snf.data(), 1024, 1024, cur_T, /*K=*/3, 1, z);
    cur_T = (int) (z.size() / 1024u);
    cur.swap(z);

    // quantizer.downsample ×2
    for (int s = 0; s < 2; ++s) {
        const DownStage& D = down_[s];
        std::vector<float> dwn;
        conv1d_causal(D.conv.w.data(folded_), D.conv.b.data(folded_), cur.data(), 1024, 1024, cur_T, /*K=*/2, /*stride=*/2,
                      1, 1, dwn);
        cur_T = (int) (dwn.size() / 1024u);
        // ConvNeXt
        std::vector<float> dw;
        conv1d_causal(D.dw_w.data(folded_), D.dw_b.data(folded_), dwn.data(), 1024, 1024, cur_T, 7, 1, 1, 1024, dw);
        const int Tw = (int) (dw.size() / 1024u);
        std::vector<float> seq((size_t) Tw * 1024);
        for (int t = 0; t < Tw; ++t)
            for (int c = 0; c < 1024; ++c) seq[(size_t) t * 1024 + c] = dw[(size_t) c * Tw + t];
        std::vector<float> normed((size_t) Tw * 1024);
        layer_norm(seq.data(), D.norm_w.data(folded_), D.norm_b.data(folded_), Tw, 1024, normed.data());
        std::vector<float> h((size_t) Tw * 4096);
        linear(D.pw1_w.data(folded_), D.pw1_b.data(folded_), normed.data(), Tw, 1024, 4096, h.data());
        gelu(h.data(), Tw * 4096);
        linear(D.pw2_w.data(folded_), D.pw2_b.data(folded_), h.data(), Tw, 4096, 1024, normed.data());
        for (int t = 0; t < Tw; ++t)
            for (int c = 0; c < 1024; ++c) normed[(size_t) t * 1024 + c] *= D.gamma.data(folded_)[c];
        cur.assign((size_t) 1024 * Tw, 0.f);
        for (int t = 0; t < Tw; ++t)
            for (int c = 0; c < 1024; ++c)
                cur[(size_t) c * Tw + t] = dwn[(size_t) c * Tw + t] + normed[(size_t) t * 1024 + c];
        cur_T = Tw;
    }

    // pre_module WLT (channels_first → T,D → back)
    std::vector<float> seq((size_t) cur_T * kPostDim);
    for (int t = 0; t < cur_T; ++t)
        for (int d = 0; d < kPostDim; ++d) seq[(size_t) t * kPostDim + d] = cur[(size_t) d * cur_T + t];
    if (!run_post_like(pre_, pre_norm_, seq, cur_T, kPostWindow, err)) return false;
    for (int t = 0; t < cur_T; ++t)
        for (int d = 0; d < kPostDim; ++d) cur[(size_t) d * cur_T + t] = seq[(size_t) t * kPostDim + d];

    T = cur_T;
    codes.assign((size_t) (1 + n_residual_) * T, 0);

    auto quantize = [&](const Tensor& in_w, const Tensor& in_b, const Tensor& codebook, const Tensor& out_w,
                        const Tensor& out_b, int vocab, const float* zin, float* residual_out, int32_t* ids) {
        // in_proj 1x1: 1024 → 8
        std::vector<float> ze((size_t) codebook_dim_ * T);
        for (int o = 0; o < codebook_dim_; ++o) {
            for (int t = 0; t < T; ++t) {
                double acc = in_b.data(folded_)[o];
                for (int d = 0; d < latent_dim_; ++d)
                    acc += (double) in_w.data(folded_)[(size_t) o * latent_dim_ + d] * (double) zin[(size_t) d * T + t];
                ze[(size_t) o * T + t] = (float) acc;
            }
        }
        // L2-normalized nearest neighbor
        for (int t = 0; t < T; ++t) {
            float enc[8];
            double nrm = 0;
            for (int d = 0; d < codebook_dim_; ++d) {
                enc[d] = ze[(size_t) d * T + t];
                nrm += (double) enc[d] * enc[d];
            }
            const float inv = (float) (1.0 / std::sqrt(nrm + 1e-12));
            for (int d = 0; d < codebook_dim_; ++d) enc[d] *= inv;
            int best = 0;
            double best_dot = -1e30;
            for (int i = 0; i < vocab; ++i) {
                const float* row = codebook.data(folded_) + (size_t) i * codebook_dim_;
                double cn = 0;
                for (int d = 0; d < codebook_dim_; ++d) cn += (double) row[d] * row[d];
                const float cinv = (float) (1.0 / std::sqrt(cn + 1e-12));
                double dot = 0;
                for (int d = 0; d < codebook_dim_; ++d) dot += (double) enc[d] * (double) (row[d] * cinv);
                if (dot > best_dot) {
                    best_dot = dot;
                    best = i;
                }
            }
            ids[t] = best;
        }
        // out_proj of selected codes → residual subtract
        std::vector<float> zq((size_t) latent_dim_ * T, 0.f);
        for (int t = 0; t < T; ++t) {
            const int id = ids[t];
            const float* row = codebook.data(folded_) + (size_t) id * codebook_dim_;
            for (int o = 0; o < latent_dim_; ++o) {
                double acc = out_b.data(folded_)[o];
                for (int d = 0; d < codebook_dim_; ++d)
                    acc += (double) out_w.data(folded_)[(size_t) o * codebook_dim_ + d] * (double) row[d];
                zq[(size_t) o * T + t] = (float) acc;
            }
        }
        for (int i = 0; i < latent_dim_ * T; ++i) residual_out[i] = zin[i] - zq[i];
    };

    std::vector<float> residual = cur;
    quantize(sem_in_w_, sem_in_b_, sem_codebook_, sem_out_w_, sem_out_b_, semantic_size_, residual.data(), residual.data(),
             codes.data());
    for (int i = 0; i < n_residual_; ++i) {
        quantize(res_in_w_[(size_t) i], res_in_b_[(size_t) i], res_codebook_[(size_t) i], res_out_w_[(size_t) i],
                 res_out_b_[(size_t) i], residual_size_, residual.data(), residual.data(),
                 codes.data() + (size_t) (i + 1) * T);
    }
    return true;
}

bool write_wav_s16(const std::string& path, const float* samples, int n, int sample_rate, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        err = "wav: cannot open " + path;
        return false;
    }
    const int16_t channels = 1;
    const int16_t bps = 16;
    const uint32_t byte_rate = (uint32_t) sample_rate * channels * bps / 8;
    const uint16_t block_align = (uint16_t) (channels * bps / 8);
    const uint32_t data_bytes = (uint32_t) n * block_align;
    const uint32_t riff_size = 36 + data_bytes;
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    f.write("RIFF", 4);
    w32(riff_size);
    f.write("WAVEfmt ", 8);
    w32(16);
    w16(1);
    w16((uint16_t) channels);
    w32((uint32_t) sample_rate);
    w32(byte_rate);
    w16(block_align);
    w16((uint16_t) bps);
    f.write("data", 4);
    w32(data_bytes);
    for (int i = 0; i < n; ++i) {
        float x = std::clamp(samples[i], -1.0f, 1.0f);
        int16_t s = (int16_t) std::lrintf(x * 32767.0f);
        f.write(reinterpret_cast<const char*>(&s), 2);
    }
    if (!f) {
        err = "wav: write failed";
        return false;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
