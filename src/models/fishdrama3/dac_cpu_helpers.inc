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
