// src/models/cosyvoice2/campp.cpp - native CAM++ speaker encoder (campplus.onnx): ResNet-2D head, initial TDNN,
// 52 dense CAM layers in three blocks (12/24/16), transitions, sample-std statistics pooling and the 192-d
// embedding with its inference BatchNorm. Weights are the pack's campplus.onnx initializers.
#include "model.hpp"

namespace basalt::models::cosyvoice2 {
namespace {

constexpr float kEps = 1e-5f;

// CAMPP_DEBUG_DIR=dir writes intermediate tensors for stage comparison against the ONNX reference.
void dbg(const char* name, const float* p, int64_t n) {
    if (const char* dir = std::getenv("CAMPP_DEBUG_DIR")) {
        const std::string path = std::string(dir) + "\\" + name + ".f32.bin";
        if (FILE* f = fopen(path.c_str(), "wb")) {
            fwrite(p, 4, (size_t) n, f);
            fclose(f);
        }
    }
}

std::string onnx_conv(int id) { return "campp.onnx::Conv_" + std::to_string(id); }

// BatchNorm at inference followed by ReLU: y = (x - mean) / sqrt(var + eps) * gamma + beta, then max(0, y).
void bn_relu(const float* x, float* y, int C, int64_t L, const float* gamma, const float* beta,
             const float* mean, const float* var, bool relu) {
    parallel_for((int64_t) C, [&](int64_t c) {
        const float inv = 1.f / sqrtf(var[c] + kEps);
        float* p = y + (size_t) c * L;
        const float* xp = x + (size_t) c * L;
        for (int64_t i = 0; i < L; ++i) {
            float v = (xp[i] - mean[c]) * inv * gamma[c] + beta[c];
            p[i] = relu ? std::max(0.f, v) : v;
        }
    });
}

const float* bn_weight(Model& m, const std::string& base, const char* leaf) {
    return m.w(base + "." + leaf);
}

// One dense TDND/CAM layer: BN+ReLU, bottleneck 1x1 to 128, local k3 conv, CAM gate from the global mean plus
// 100-frame average-pooled context, then channel concatenation (C -> C + 32).
bool cam_layer(Model& m, int block, int j, Tensor& x, std::string& err) {
    const int C = (int) x.s[0];
    const int64_t L = x.s[1];
    const std::string base = "campp.xvector.block" + std::to_string(block) + ".tdnnd" + std::to_string(j);
    const float* gamma = bn_weight(m, base + ".nonlinear1.batchnorm", "weight");
    const float* beta = bn_weight(m, base + ".nonlinear1.batchnorm", "bias");
    const float* mean = bn_weight(m, base + ".nonlinear1.batchnorm", "running_mean");
    const float* var = bn_weight(m, base + ".nonlinear1.batchnorm", "running_var");
    if (!gamma || !beta || !mean || !var) { err = "campp: missing batchnorm " + base; return false; }

    Tensor u({C, L});
    bn_relu(x.p(), u.p(), C, L, gamma, beta, mean, var, true);
    if (block == 1 && j == 1) dbg("bn_relu", u.p(), u.numel());

    // bottleneck linear1: the release's onnx::Conv_* pair (weight [128, C, 1], bias [128])
    const int base_id = block == 1 ? 4462 : (block == 2 ? 4498 : 4570);
    const float* w1 = m.w(onnx_conv(base_id + 3 * (j - 1)));
    const float* b1 = m.w(onnx_conv(base_id + 3 * (j - 1) + 1));
    if (!w1 || !b1) { err = "campp: missing bottleneck linear1 in block " + std::to_string(block); return false; }
    Tensor h({128, L});
    conv1d(u.p(), w1, b1, h.p(), C, 128, (int) L, 1, 1, 1, 0, 0, 1);
    activation(Act::Relu, h.p(), h.numel());
    if (block == 1 && j == 1) dbg("bottleneck_relu", h.p(), h.numel());

    // local context conv (no bias), dilation 1 in block 1, 2 in blocks 2 and 3
    const int dil = block == 1 ? 1 : 2;
    const float* wl = m.w(base + ".cam_layer.linear_local.weight");
    if (!wl) { err = "campp: missing linear_local " + base; return false; }
    Tensor local({32, L});
    conv1d(h.p(), wl, nullptr, local.p(), 128, 32, (int) L, 3, 1, 1, dil, dil, dil);
    if (block == 1 && j == 1) dbg("local", local.p(), local.numel());

    // CAM context: global mean + repeat_interleave(average_pool(h, 100, ceil_mode), 100)
    const int64_t P = (L + 99) / 100;
    Tensor ctx({128, L});
    parallel_for((int64_t) 128, [&](int64_t c) {
        const float* hp = h.p() + (size_t) c * L;
        float* cp = ctx.p() + (size_t) c * L;
        double gmean = 0.0;
        for (int64_t t = 0; t < L; ++t) gmean += hp[t];
        gmean /= (double) L;
        std::vector<float> pooled(P);
        for (int64_t p = 0; p < P; ++p) {
            const int64_t t0 = p * 100, t1 = std::min(L, t0 + 100);
            double acc = 0.0;
            for (int64_t t = t0; t < t1; ++t) acc += hp[t];
            // the reference's optimized ONNX Runtime divides a partial ceil-mode window by the full
            // kernel size (zero-padded average), not by the valid element count.
            pooled[(size_t) p] = (float) (acc / 100.0);
        }
        for (int64_t t = 0; t < L; ++t) cp[t] = (float) gmean + pooled[(size_t) (t / 100)];
    });

    const float* wg1 = m.w(base + ".cam_layer.linear1.weight");
    const float* bg1 = m.w(base + ".cam_layer.linear1.bias");
    const float* wg2 = m.w(base + ".cam_layer.linear2.weight");
    const float* bg2 = m.w(base + ".cam_layer.linear2.bias");
    if (block == 1 && j == 1) dbg("ctx", ctx.p(), ctx.numel());
    if (!wg1 || !bg1 || !wg2 || !bg2) { err = "campp: missing CAM gate " + base; return false; }
    Tensor gh({64, L}), gate({32, L});
    conv1d(ctx.p(), wg1, bg1, gh.p(), 128, 64, (int) L, 1, 1, 1, 0, 0, 1);
    activation(Act::Relu, gh.p(), gh.numel());
    conv1d(gh.p(), wg2, bg2, gate.p(), 64, 32, (int) L, 1, 1, 1, 0, 0, 1);
    activation(Act::Sigmoid, gate.p(), gate.numel());
    if (block == 1 && j == 1) {
        dbg("gate_h_relu", gh.p(), gh.numel());
        dbg("gate_sigmoid", gate.p(), gate.numel());
    }

    Tensor next({C + 32, L});
    parallel_for((int64_t) C, [&](int64_t c) {
        std::copy(x.p() + (size_t) c * L, x.p() + (size_t) (c + 1) * L, next.p() + (size_t) c * L);
    });
    parallel_for((int64_t) 32 * L, [&](int64_t idx) {
        const int c = (int) (idx / L), t = (int) (idx % L);
        next.p()[(size_t) (C + c) * L + t] = local.p()[(size_t) c * L + t] * gate.p()[(size_t) c * L + t];
    });
    x = std::move(next);
    if (block == 1 && j == 1) dbg("block1_out", x.p(), x.numel());
    return true;
}

bool resnet_block(Model& m, float* x, int C, int H, int W, int w_conv1, int w_conv2, int w_short,
                  int stride_h, std::string& err) {
    const float* w1 = m.w(onnx_conv(w_conv1));
    const float* b1 = m.w(onnx_conv(w_conv1 + 1));
    const float* w2 = m.w(onnx_conv(w_conv2));
    const float* b2 = m.w(onnx_conv(w_conv2 + 1));
    const float* ws = w_short >= 0 ? m.w(onnx_conv(w_short)) : nullptr;
    const float* bs = w_short >= 0 ? m.w(onnx_conv(w_short + 1)) : nullptr;
    if (!w1 || !b1 || !w2 || !b2 || (w_short >= 0 && (!ws || !bs))) { err = "campp: missing ResNet conv"; return false; }
    const int Ho = (H + 2 - 3) / stride_h + 1;
    Tensor c1({C, Ho, W}), c2({C, Ho, W}), sc({C, Ho, W}), sum({C, Ho, W});
    conv2d(x, w1, b1, c1.p(), C, H, W, C, 3, stride_h, 1, 1);
    activation(Act::Relu, c1.p(), c1.numel());
    conv2d(c1.p(), w2, b2, c2.p(), C, Ho, W, C, 3, 1, 1, 1);
    if (ws) {
        conv2d(x, ws, bs, sc.p(), C, H, W, C, 1, stride_h, 1, 0);
    } else {
        // identity shortcut: the block input has the same shape as c2 only when stride_h == 1
        for (int64_t i = 0; i < sc.numel(); ++i) sc.p()[i] = x[i];
    }
    parallel_for(sum.numel(), [&](int64_t i) { sum.p()[i] = c2.p()[i] + sc.p()[i]; });
    activation(Act::Relu, sum.p(), sum.numel());
    std::copy(sum.d.begin(), sum.d.end(), x);
    return true;
}

}  // namespace

bool campp_forward(Model& m, const float* fbank, int frames, std::vector<float>& embedding, std::string& err) {
    constexpr int MEL = 80;
    if (frames <= 0) { err = "campp: empty fbank"; return false; }
    // input [frames, 80] -> [1, 80, frames]
    Tensor x({1, MEL, frames});
    parallel_for((int64_t) MEL * frames, [&](int64_t idx) {
        const int t = (int) (idx % frames), f = (int) (idx / frames);
        x.p()[idx] = fbank[(size_t) t * MEL + f];
    });

    // head: conv1 -> layer1.0 -> layer1.1 -> layer2.0 -> layer2.1 -> conv2 (frequency 80->40->20->10)
    {
        Tensor y({32, MEL, frames});
        conv2d(x.p(), m.w(onnx_conv(4423)), m.w(onnx_conv(4424)), y.p(), 1, MEL, frames, 32, 3, 1, 1, 1);
        activation(Act::Relu, y.p(), y.numel());
        x = std::move(y);
    }
    struct Res { int c1, c2, sc, sh; };
    const Res blocks[4] = {{4426, 4429, 4432, 2}, {4435, 4438, -1, 1}, {4441, 4444, 4447, 2}, {4450, 4453, -1, 1}};
    for (const Res& r : blocks) {
        const int H = x.s[1], W = x.s[2];
        if (!resnet_block(m, x.p(), 32, H, W, r.c1, r.c2, r.sc, r.sh, err)) return false;
        x.s = {32, (H + 2 - 3) / r.sh + 1, W};
    }
    {
        const int Ho = (x.s[1] + 2 - 3) / 2 + 1, Wo = x.s[2];
        Tensor y({32, Ho, Wo});
        conv2d(x.p(), m.w(onnx_conv(4456)), m.w(onnx_conv(4457)), y.p(), 32, x.s[1], x.s[2], 32, 3, 2, 1, 1);
        activation(Act::Relu, y.p(), y.numel());
        dbg("head_conv2", y.p(), y.numel());
        x = std::move(y);
    }
    // [32, 10, T] -> [320, T] (channel = c * 10 + f)
    const int T = (int) x.s[2];
    Tensor td({320, T});
    parallel_for((int64_t) 320 * T, [&](int64_t idx) {
        const int t = (int) (idx % T), cf = (int) (idx / T);
        const int c = cf / 10, f = cf % 10;
        td.p()[idx] = x.p()[((size_t) c * 10 + f) * T + t];
    });
    dbg("head_reshape", td.p(), td.numel());

    // initial TDNN: k5 pad 2 stride 2 + ReLU
    Tensor h({128, (int64_t) ((T + 2 * 2 - 5) / 2 + 1)});
    conv1d(td.p(), m.w(onnx_conv(4459)), m.w(onnx_conv(4460)), h.p(), 320, 128, T, 5, 1, 2, 2, 2, 1);
    activation(Act::Relu, h.p(), h.numel());
    dbg("tdnn_relu", h.p(), h.numel());
    int64_t L = h.s[1];

    // three dense blocks with transitions
    const int counts[3] = {12, 24, 16};
    int C = 128;
    for (int block = 1; block <= 3; ++block) {
        if (block > 1) {
            // transit: BN -> ReLU -> 1x1 projection (transit3 also ends in ReLU)
            const std::string tbase = "campp.xvector.transit" + std::to_string(block - 1);
            const int Cin = C, Cout = block == 2 ? 256 : 512;
            const float* gamma = m.w(tbase + ".nonlinear.batchnorm.weight");
            const float* beta = m.w(tbase + ".nonlinear.batchnorm.bias");
            const float* mean = m.w(tbase + ".nonlinear.batchnorm.running_mean");
            const float* var = m.w(tbase + ".nonlinear.batchnorm.running_var");
            const float* wlin = m.w(tbase + ".linear.weight");
            const float* blin = nullptr;
            if (!gamma || !beta || !mean || !var || !wlin) { err = "campp: missing transit"; return false; }
            dbg(block == 2 ? "transit1_w" : "transit2_w", wlin, (int64_t) Cin * Cout);
            Tensor u({Cin, L}), y({Cout, L});
            bn_relu(h.p(), u.p(), Cin, L, gamma, beta, mean, var, true);
            dbg(block == 2 ? "transit1_bn" : "transit2_bn", u.p(), u.numel());
            conv1d(u.p(), wlin, blin, y.p(), Cin, Cout, (int) L, 1, 1, 1, 0, 0, 1);
            dbg(block == 2 ? "transit1_conv" : "transit2_conv", y.p(), y.numel());
            h = std::move(y);
            C = Cout;
        }
        for (int j = 1; j <= counts[block - 1]; ++j) {
            if (!cam_layer(m, block, j, h, err)) return false;
            C += 32;
        }
        dbg(block == 1 ? "block1_final" : (block == 2 ? "block2_final" : "block3_final"), h.p(), h.numel());
    }

    // transit3: BN -> ReLU -> 1x1 projection + bias -> ReLU (1024 -> 512)
    {
        const std::string tbase = "campp.xvector.transit3";
        const float* gamma = m.w(tbase + ".nonlinear.batchnorm.weight");
        const float* beta = m.w(tbase + ".nonlinear.batchnorm.bias");
        const float* mean = m.w(tbase + ".nonlinear.batchnorm.running_mean");
        const float* var = m.w(tbase + ".nonlinear.batchnorm.running_var");
        if (!gamma || !beta || !mean || !var) { err = "campp: missing transit3 batchnorm"; return false; }
        Tensor u({C, L}), y({512, L});
        bn_relu(h.p(), u.p(), C, L, gamma, beta, mean, var, true);
        conv1d(u.p(), m.w(onnx_conv(4618)), m.w(onnx_conv(4619)), y.p(), C, 512, (int) L, 1, 1, 1, 0, 0, 1);
        activation(Act::Relu, y.p(), y.numel());
        dbg("transit3_relu", y.p(), y.numel());
        h = std::move(y);
        C = 512;
    }

    // statistics pooling: mean and sample standard deviation (T - 1 denominator)
    Tensor stats({2 * C});
    parallel_for((int64_t) C, [&](int64_t c) {
        const float* hp = h.p() + (size_t) c * L;
        double mean = 0.0;
        for (int64_t t = 0; t < L; ++t) mean += hp[t];
        mean /= (double) L;
        double var = 0.0;
        for (int64_t t = 0; t < L; ++t) {
            const double d = hp[t] - mean;
            var += d * d;
        }
        var = var / (double) L * (double) L / (double) (L - 1);
        stats.p()[c] = (float) mean;
        stats.p()[C + c] = sqrtf((float) var);
    });

    // dense projection to 192 and the final inference BatchNorm (scale = 1, bias = 0)
    dbg("stats", stats.p(), stats.numel());
    Tensor emb({192, 1});
    conv1d(stats.p(), m.w("campp.xvector.dense.linear.weight"), nullptr, emb.p(), C * 2, 192, 1, 1, 1, 1, 0, 0, 1);
    dbg("emb_pre", emb.p(), emb.numel());
    const float* dmean = m.w("campp.xvector.dense.nonlinear.batchnorm.running_mean");
    const float* dvar = m.w("campp.xvector.dense.nonlinear.batchnorm.running_var");
    if (!dmean || !dvar) { err = "campp: missing dense batchnorm"; return false; }
    embedding.resize(192);
    parallel_for(192, [&](int64_t c) {
        embedding[(size_t) c] = (emb.p()[c] - dmean[c]) / sqrtf(dvar[c] + kEps);
    });
    return true;
}

}  // namespace basalt::models::cosyvoice2
