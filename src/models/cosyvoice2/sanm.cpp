// src/models/cosyvoice2/sanm.cpp - native SANM speech tokenizer (speech_tokenizer_v2.onnx): two-stride conv stem
// with erf-GELU, six encoder blocks (LayerNorm -> q/k/v -> FSMN depthwise residual -> 20-head RoPE attention ->
// output projection -> residual -> erf-GELU FFN) and the FSQ quantizer tail (round(0.999*tanh(z))+1, base-3 ids).
// The frontend always passes feats_length == T, so every position is valid: the graph's padding masks are no-ops.
#include "model.hpp"

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int D = 1280, HEADS = 20, HD = 64, FF = 5120, FSQ = 8;
constexpr float kLnEps = 1e-5f;

std::string bn(int block, const char* leaf) {
    return "sanm.blocks." + std::to_string(block) + "." + leaf;
}

const float* wn(Model& m, const std::string& name, std::string& err) {
    const float* p = m.wn(name, err);
    if (!p) err = "sanm: missing " + name;
    return p;
}

const float* w(Model& m, const std::string& name, std::string& err) {
    const float* p = m.w(name);
    if (!p) err = "sanm: missing " + name;
    return p;
}

}  // namespace

bool sanm_forward(Model& m, const float* whisper_mel, int T, std::vector<int32_t>& tokens, std::string& err) {
    if (T <= 0) { err = "sanm: empty mel"; return false; }
    const int T1 = (T + 1) / 2, T2 = (T1 + 1) / 2;   // ceil(T/2), ceil(T/4)

    // stem: conv1 (stride 2) -> erf-GELU -> conv2 (stride 2) -> erf-GELU -> transpose to [T2, D]
    Tensor c1({D, T1}), c2({D, T2}), x({T2, D});
    if (!w(m, "sanm.conv1.weight", err) || !w(m, "sanm.conv1.bias", err) ||
        !w(m, "sanm.conv2.weight", err) || !w(m, "sanm.conv2.bias", err)) return false;
    conv1d(whisper_mel, m.w("sanm.conv1.weight"), m.w("sanm.conv1.bias"), c1.p(), 128, D, T, 3, 1, 2, 1, 1, 1);
    activation(Act::GeluErf, c1.p(), c1.numel());
    conv1d(c1.p(), m.w("sanm.conv2.weight"), m.w("sanm.conv2.bias"), c2.p(), D, D, T1, 3, 1, 2, 1, 1, 1);
    activation(Act::GeluErf, c2.p(), c2.numel());
    parallel_for((int64_t) T2 * D, [&](int64_t idx) {
        const int t = (int) (idx / D), c = (int) (idx % D);
        x.p()[idx] = c2.p()[(size_t) c * T2 + t];
    });

    const float* cos_t = m.w("sanm.rotary.cos");
    const float* sin_t = m.w("sanm.rotary.sin");
    if (!cos_t || !sin_t) { err = "sanm: missing rotary tables"; return false; }

    for (int b = 0; b < 6; ++b) {
        const float* ln_g = w(m, bn(b, "attn_ln.weight"), err);
        const float* ln_b = w(m, bn(b, "attn_ln.bias"), err);
        const float* qw = wn(m, bn(b, "attn.query.weight"), err);
        const float* qb = w(m, bn(b, "attn.query.in0"), err);
        const float* kw = wn(m, bn(b, "attn.key.weight"), err);
        const float* vw = wn(m, bn(b, "attn.value.weight"), err);
        const float* vb = w(m, bn(b, "attn.value.in0"), err);
        const float* ow = wn(m, bn(b, "attn.out.weight"), err);
        const float* ob = w(m, bn(b, "attn.out.in0"), err);
        const float* fw = w(m, bn(b, "attn.fsmn_block.weight"), err);
        const float* ml_g = w(m, bn(b, "mlp_ln.weight"), err);
        const float* ml_b = w(m, bn(b, "mlp_ln.bias"), err);
        const float* w1 = wn(m, bn(b, "mlp.mlp.0.weight"), err);
        const float* b1 = w(m, bn(b, "mlp.mlp.0.in0"), err);
        const float* w2 = wn(m, bn(b, "mlp.mlp.2.weight"), err);
        const float* b2 = w(m, bn(b, "mlp.mlp.2.in0"), err);
        if (!ln_g || !ln_b || !qw || !qb || !kw || !vw || !vb || !ow || !ob || !fw ||
            !ml_g || !ml_b || !w1 || !b1 || !w2 || !b2) return false;

        Tensor ln({T2, D}), q({T2, D}), k({T2, D}), v({T2, D});
        layernorm(x.p(), ln_g, ln_b, ln.p(), T2, D, kLnEps);
        linear(ln.p(), qw, qb, q.p(), T2, D, D);
        linear(ln.p(), kw, nullptr, k.p(), T2, D, D);
        linear(ln.p(), vw, vb, v.p(), T2, D, D);

        // FSMN: symmetric 31-tap depthwise convolution on v, residual with v
        Tensor vt({D, T2}), fsmn({D, T2}), r({T2, D});
        parallel_for((int64_t) T2 * D, [&](int64_t idx) {
            const int t = (int) (idx / D), c = (int) (idx % D);
            vt.p()[(size_t) c * T2 + t] = v.p()[idx];
        });
        conv1d(vt.p(), fw, nullptr, fsmn.p(), D, D, T2, 31, D, 1, 15, 15, 1);
        parallel_for((int64_t) T2 * D, [&](int64_t idx) {
            const int t = (int) (idx / D), c = (int) (idx % D);
            r.p()[idx] = fsmn.p()[(size_t) c * T2 + t] + v.p()[idx];
        });

        // heads with RoPE: q/k rotated, v untouched; tables are [2048, 64], row t, column d
        Tensor qH({HEADS * T2 * HD}), kH({HEADS * T2 * HD}), vH({HEADS * T2 * HD});
        parallel_for((int64_t) HEADS * T2 * HD, [&](int64_t idx) {
            const int d = (int) (idx % HD), t = (int) ((idx / HD) % T2), h = (int) (idx / ((int64_t) HD * T2));
            const int c = h * HD + d;
            const float cv = cos_t[(size_t) t * HD + d];
            const float sv = sin_t[(size_t) t * HD + d];
            const float qv = q.p()[(size_t) t * D + c];
            const float kv = k.p()[(size_t) t * D + c];
            const int rd = d < HD / 2 ? d + HD / 2 : d - HD / 2;
            const float qrot = d < HD / 2 ? -q.p()[(size_t) t * D + h * HD + rd] : q.p()[(size_t) t * D + h * HD + rd];
            const float krot = d < HD / 2 ? -k.p()[(size_t) t * D + h * HD + rd] : k.p()[(size_t) t * D + h * HD + rd];
            qH.p()[idx] = qv * cv + qrot * sv;
            kH.p()[idx] = kv * cv + krot * sv;
            vH.p()[idx] = v.p()[(size_t) t * D + c];
        });

        Tensor attn({HEADS * T2 * HD});
        attention(qH.p(), kH.p(), vH.p(), nullptr, attn.p(), 1, HEADS, T2, HD, 0.125f);

        Tensor oflat({T2, D}), ao({T2, D}), x_attn({T2, D});
        parallel_for((int64_t) T2 * D, [&](int64_t idx) {
            const int t = (int) (idx / D), c = (int) (idx % D);
            const int h = c / HD, d = c % HD;
            oflat.p()[idx] = attn.p()[((size_t) h * T2 + t) * HD + d];
        });
        linear(oflat.p(), ow, ob, ao.p(), T2, D, D);
        parallel_for((int64_t) T2 * D, [&](int64_t i) { x_attn.p()[i] = x.p()[i] + ao.p()[i] + r.p()[i]; });

        // FFN: LayerNorm -> Linear(D, FF) -> erf-GELU -> Linear(FF, D) -> residual
        Tensor ml({T2, D}), u({T2, FF}), z({T2, D});
        layernorm(x_attn.p(), ml_g, ml_b, ml.p(), T2, D, kLnEps);
        linear(ml.p(), w1, b1, u.p(), T2, D, FF);
        activation(Act::GeluErf, u.p(), u.numel());
        linear(u.p(), w2, b2, z.p(), T2, FF, D);
        parallel_for((int64_t) T2 * D, [&](int64_t i) { x.p()[i] = x_attn.p()[i] + z.p()[i]; });
    }

    // FSQ quantizer: id = sum_j (round_ties_even(0.999 * tanh(z_j)) + 1) * 3^j
    const float* pw = wn(m, "sanm.quantizer.project_in.weight", err);
    const float* pb = w(m, "sanm.quantizer.project_in.bias", err);
    if (!pw || !pb) return false;
    Tensor z({T2, FSQ});
    linear(x.p(), pw, pb, z.p(), T2, D, FSQ);
    tokens.resize((size_t) T2);
    parallel_for(T2, [&](int64_t t) {
        int32_t id = 0, mul = 1;
        for (int j = 0; j < FSQ; ++j) {
            const float a = 0.999f * tanhf(z.p()[(size_t) t * FSQ + j]);
            const int digit = (int) nearbyintf(a) + 1;   // ONNX Round: ties to even
            id += digit * mul;
            mul *= 3;
        }
        tokens[(size_t) t] = id;
    });
    return true;
}

}  // namespace basalt::models::cosyvoice2
