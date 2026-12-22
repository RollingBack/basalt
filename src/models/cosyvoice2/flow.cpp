// src/models/cosyvoice2/flow.cpp - CosyVoice2 CausalMaskedDiffWithXvec (finalize / non-streaming semantics):
// speaker projection, token embedding, UpsampleConformerEncoder (embed -> pre-lookahead -> 6 relative-position
// conformer layers -> stride-2 upsample -> up_embed -> 4 mel-rate layers -> after_norm), encoder projection,
// and the CausalConditionalCFM Euler solve with fixed baked noise and batch-2 classifier-free guidance over the
// CausalConditionalDecoder UNet. All attention is bidirectional and all padding masks are all-valid, so the
// reference's mask operations are no-ops on this path.
#include "model.hpp"
#include "host.cuh"

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int MEL = 80, E = 512, SPK = 192, ENC_FF = 2048, ENC_LAYERS = 6, UP_LAYERS = 4;
constexpr int EST_C = 256, EST_FF = 1024, EST_HD = 64, TIME = 1024;

static bool g_first_step = false;

void flow_dbg(const char* name, const float* p, int64_t n) {
    if (const char* dir = std::getenv("FLOW_DEBUG_DIR")) {
        const std::string path = std::string(dir) + "\\" + name + ".f32.bin";
        if (FILE* f = fopen(path.c_str(), "wb")) {
            fwrite(p, 4, (size_t) n, f);
            fclose(f);
        }
    }
}

const float* req(Model& m, const std::string& name, std::string& err) {
    const float* p = m.w(name);
    if (!p) err = "flow: missing " + name;
    return p;
}

// ---- ESPnet relative positional encoding -------------------------------------------------

// Row r of the [2L-1, E] self-attention table (position_encoding slice [5000-L, 4999+L)).
void rel_pos_row(int L, int r, float* out) {
    const float mult = -(float) (std::log(10000.0) / E);
    int n;
    float sgn;
    if (r < L) {
        n = L - 1 - r;
        sgn = 1.f;
    } else {
        n = r - L + 1;
        sgn = -1.f;
    }
    for (int i = 0; i < E / 2; ++i) {
        const float div = expf((float) (2 * i) * mult);
        const float ang = (float) n * div;
        out[2 * i] = sgn * sinf(ang);
        out[2 * i + 1] = cosf(ang);
    }
}

void rel_pos_table(int L, float* out) {
    parallel_for((int64_t) (2 * L - 1), [&](int64_t r) { rel_pos_row(L, (int) r, out + r * E); });
}

// One ESPnet relative-position conformer layer (pre-norm MHA + pre-norm FFN, eval mode).
void conformer_layer(Model& m, const std::string& prefix, float* x, int L, const float* pos_emb,
                     std::string& err) {
    const float* nm_g = req(m, prefix + ".norm_mha.weight", err);
    const float* nm_b = req(m, prefix + ".norm_mha.bias", err);
    const float* nf_g = req(m, prefix + ".norm_ff.weight", err);
    const float* nf_b = req(m, prefix + ".norm_ff.bias", err);
    const float* qw = req(m, prefix + ".self_attn.linear_q.weight", err);
    const float* qb = req(m, prefix + ".self_attn.linear_q.bias", err);
    const float* kw = req(m, prefix + ".self_attn.linear_k.weight", err);
    const float* kb = req(m, prefix + ".self_attn.linear_k.bias", err);
    const float* vw = req(m, prefix + ".self_attn.linear_v.weight", err);
    const float* vb = req(m, prefix + ".self_attn.linear_v.bias", err);
    const float* ow = req(m, prefix + ".self_attn.linear_out.weight", err);
    const float* ob = req(m, prefix + ".self_attn.linear_out.bias", err);
    const float* pw = req(m, prefix + ".self_attn.linear_pos.weight", err);
    const float* pu = req(m, prefix + ".self_attn.pos_bias_u", err);
    const float* pv = req(m, prefix + ".self_attn.pos_bias_v", err);
    const float* w1 = req(m, prefix + ".feed_forward.w_1.weight", err);
    const float* b1 = req(m, prefix + ".feed_forward.w_1.bias", err);
    const float* w2 = req(m, prefix + ".feed_forward.w_2.weight", err);
    const float* b2 = req(m, prefix + ".feed_forward.w_2.bias", err);
    if (err.size()) return;

    Tensor ln({L, E}), q({L, E}), k({L, E}), v({L, E});
    layernorm(x, nm_g, nm_b, ln.p(), L, E, 1e-12f);
    linear(ln.p(), qw, qb, q.p(), L, E, E);
    linear(ln.p(), kw, kb, k.p(), L, E, E);
    linear(ln.p(), vw, vb, v.p(), L, E, E);

    Tensor qH({8 * L * 64}), kH({8 * L * 64}), vH({8 * L * 64});
    parallel_for((int64_t) L * E, [&](int64_t idx) {
        const int t = (int) (idx / E), c = (int) (idx % E);
        const int h = c / 64, d = c % 64;
        qH.p()[(size_t) h * L * 64 + t * 64 + d] = q.p()[idx];
        kH.p()[(size_t) h * L * 64 + t * 64 + d] = k.p()[idx];
        vH.p()[(size_t) h * L * 64 + t * 64 + d] = v.p()[idx];
    });
    Tensor p({(2 * L - 1) * E}), pH({8 * (2 * L - 1) * 64});
    linear(pos_emb, pw, nullptr, p.p(), 2 * L - 1, E, E);
    parallel_for((int64_t) (2 * L - 1) * E, [&](int64_t idx) {
        const int r = (int) (idx / E), c = (int) (idx % E);
        const int h = c / 64, d = c % 64;
        pH.p()[(size_t) h * (2 * L - 1) * 64 + r * 64 + d] = p.p()[idx];
    });

    Tensor ac({8 * L * L}), bd({8 * L * (2 * L - 1)});
    parallel_for((int64_t) 8 * L * L, [&](int64_t idx) {
        const int j = (int) (idx % L), t = (int) ((idx / L) % L), h = (int) (idx / ((int64_t) L * L));
        float s = 0.f;
        for (int d = 0; d < 64; ++d)
            s += (qH.p()[(size_t) h * L * 64 + t * 64 + d] + pu[h * 64 + d]) *
                 kH.p()[(size_t) h * L * 64 + j * 64 + d];
        ac.p()[idx] = s;
    });
    parallel_for((int64_t) 8 * L * (2 * L - 1), [&](int64_t idx) {
        const int r = (int) (idx % (2 * L - 1)), t = (int) ((idx / (2 * L - 1)) % L),
                  h = (int) (idx / ((int64_t) L * (2 * L - 1)));
        float s = 0.f;
        for (int d = 0; d < 64; ++d)
            s += (qH.p()[(size_t) h * L * 64 + t * 64 + d] + pv[h * 64 + d]) *
                 pH.p()[(size_t) h * (2 * L - 1) * 64 + r * 64 + d];
        bd.p()[idx] = s;
    });

    // rel_shift: zero-pad the last axis, view [8, 2L, L], drop row 0, view back, keep L columns.
    Tensor shifted({8 * L * L});
    parallel_for((int64_t) 8 * L * L, [&](int64_t idx) {
        const int j = (int) (idx % L), t = (int) ((idx / L) % L), h = (int) (idx / ((int64_t) L * L));
        const int flat_v = t * (2 * L - 1) + j;   // index in the [L, 2L-1] view after the final reshape
        const int a = flat_v / L, c = flat_v % L;
        const int flat_p = (a + 1) * L + c;       // drop row 0 of the [2L, L] view
        const int t0 = flat_p / (2 * L), last0 = flat_p % (2 * L);
        shifted.p()[idx] = last0 == 0 ? 0.f
            : bd.p()[(size_t) h * L * (2 * L - 1) + t0 * (2 * L - 1) + (last0 - 1)];
    });

    Tensor scores({8 * L * L}), ctxH({8 * L * 64});
    parallel_for((int64_t) 8 * L * L, [&](int64_t idx) {
        scores.p()[idx] = (ac.p()[idx] + shifted.p()[idx]) * 0.125f;
    });
    parallel_for((int64_t) 8 * L, [&](int64_t idx) {
        const int h = (int) (idx / L), t = (int) (idx % L);
        float* row = scores.p() + ((size_t) h * L + t) * L;
        float mx = row[0];
        for (int j = 1; j < L; ++j) mx = std::max(mx, row[j]);
        double sum = 0.0;
        for (int j = 0; j < L; ++j) {
            row[j] = expf(row[j] - mx);
            sum += row[j];
        }
        float* op = ctxH.p() + ((size_t) h * L + t) * 64;
        for (int d = 0; d < 64; ++d) op[d] = 0.f;
        for (int j = 0; j < L; ++j) {
            const float p = (float) (row[j] / sum);
            const float* vp = vH.p() + ((size_t) h * L + j) * 64;
            for (int d = 0; d < 64; ++d) op[d] += p * vp[d];
        }
    });

    Tensor ctx({L, E}), ao({L, E});
    parallel_for((int64_t) L * E, [&](int64_t idx) {
        const int t = (int) (idx / E), c = (int) (idx % E);
        ctx.p()[idx] = ctxH.p()[(size_t) (c / 64) * L * 64 + t * 64 + (c % 64)];
    });
    linear(ctx.p(), ow, ob, ao.p(), L, E, E);
    parallel_for((int64_t) L * E, [&](int64_t i) { x[i] += ao.p()[i]; });

    Tensor ln2({L, E}), ff({L, ENC_FF}), fo({L, E});
    layernorm(x, nf_g, nf_b, ln2.p(), L, E, 1e-12f);
    linear(ln2.p(), w1, b1, ff.p(), L, E, ENC_FF);
    activation(Act::Silu, ff.p(), ff.numel());
    linear(ff.p(), w2, b2, fo.p(), L, ENC_FF, E);
    parallel_for((int64_t) L * E, [&](int64_t i) { x[i] += fo.p()[i]; });
}

// ---- estimator building blocks -------------------------------------------------------------

// CausalBlock1D: left-pad 2, conv k3, channel LayerNorm (eps 1e-5), Mish. x/y [B, C, T].
void causal_block(const float* x, float* y, int B, int Cin, int Cout, int T,
                  const float* w, const float* bias, const float* ln_g, const float* ln_b) {
    Tensor conv({B, Cout, T}), ln({B, T, Cout});
    parallel_for((int64_t) B * Cout * T, [&](int64_t idx) {
        const int t = (int) (idx % T), co = (int) ((idx / T) % Cout), b = (int) (idx / ((int64_t) T * Cout));
        float acc = bias[co];
        for (int ci = 0; ci < Cin; ++ci) {
            const float* wp = w + ((size_t) co * Cin + ci) * 3;
            for (int k = 0; k < 3; ++k) {
                const int i = t + k - 2;   // left pad 2
                if (i >= 0) acc += x[((size_t) b * Cin + ci) * T + i] * wp[k];
            }
        }
        conv.p()[idx] = acc;
    });
    parallel_for((int64_t) B * T * Cout, [&](int64_t idx) {
        const int c = (int) (idx % Cout), t = (int) ((idx / Cout) % T), b = (int) (idx / ((int64_t) T * Cout));
        ln.p()[idx] = conv.p()[((size_t) b * Cout + c) * T + t];
    });
    layernorm(ln.p(), ln_g, ln_b, ln.p(), B * T, Cout, 1e-5f);
    parallel_for((int64_t) B * Cout * T, [&](int64_t idx) {
        const int t = (int) (idx % T), co = (int) ((idx / T) % Cout), b = (int) (idx / ((int64_t) T * Cout));
        const float v = ln.p()[((size_t) b * T + t) * Cout + co];
        y[idx] = v * tanhf(logf(1.f + expf(v)));
    });
}

// ResnetBlock1D: block1 -> + mlp(time_emb) -> block2 -> + res_conv(x). x/y [B, C, T].
void resnet(const float* x, float* y, int B, int Cin, int Cout, int T, const float* time_emb,
            const std::string& R, Model& m, std::string& err) {
    const float* w1 = req(m, R + ".block1.block.0.weight", err);
    const float* b1 = req(m, R + ".block1.block.0.bias", err);
    const float* l1g = req(m, R + ".block1.block.2.weight", err);
    const float* l1b = req(m, R + ".block1.block.2.bias", err);
    const float* w2 = req(m, R + ".block2.block.0.weight", err);
    const float* b2 = req(m, R + ".block2.block.0.bias", err);
    const float* l2g = req(m, R + ".block2.block.2.weight", err);
    const float* l2b = req(m, R + ".block2.block.2.bias", err);
    const float* mw = req(m, R + ".mlp.1.weight", err);
    const float* mb = req(m, R + ".mlp.1.bias", err);
    const float* rw = req(m, R + ".res_conv.weight", err);
    const float* rb = req(m, R + ".res_conv.bias", err);
    if (err.size()) return;
    Tensor h1({B, Cout, T}), h2({B, Cout, T}), mi({B, TIME}), mlp({B, Cout});
    causal_block(x, h1.p(), B, Cin, Cout, T, w1, b1, l1g, l1b);
    parallel_for((int64_t) B * TIME, [&](int64_t idx) {
        const float v = time_emb[idx];
        mi.p()[idx] = v * tanhf(logf(1.f + expf(v)));
    });
    linear(mi.p(), mw, mb, mlp.p(), B, TIME, Cout);
    parallel_for((int64_t) B * Cout * T, [&](int64_t idx) {
        const int co = (int) ((idx / T) % Cout), b = (int) (idx / ((int64_t) T * Cout));
        h1.p()[idx] += mlp.p()[(size_t) b * Cout + co];
    });
    causal_block(h1.p(), h2.p(), B, Cout, Cout, T, w2, b2, l2g, l2b);
    parallel_for((int64_t) B * Cout * T, [&](int64_t idx) {
        const int t = (int) (idx % T), co = (int) ((idx / T) % Cout), b = (int) (idx / ((int64_t) T * Cout));
        float acc = rb[co];
        for (int ci = 0; ci < Cin; ++ci) acc += x[((size_t) b * Cin + ci) * T + t] * rw[(size_t) co * Cin + ci];
        y[idx] = h2.p()[idx] + acc;
    });
}

// BasicTransformerBlock on [B, T, 256]: norm1 -> attn1 -> + ; norm3 -> FF (exact GELU) -> +.
void transformer_block(Model& m, const std::string& T, float* x, int B, int L, std::string& err) {
    const float* n1g = req(m, T + ".norm1.weight", err);
    const float* n1b = req(m, T + ".norm1.bias", err);
    const float* qw = req(m, T + ".attn1.to_q.weight", err);
    const float* kw = req(m, T + ".attn1.to_k.weight", err);
    const float* vw = req(m, T + ".attn1.to_v.weight", err);
    const float* ow = req(m, T + ".attn1.to_out.0.weight", err);
    const float* ob = req(m, T + ".attn1.to_out.0.bias", err);
    const float* n3g = req(m, T + ".norm3.weight", err);
    const float* n3b = req(m, T + ".norm3.bias", err);
    const float* fw = req(m, T + ".ff.net.0.proj.weight", err);
    const float* fb = req(m, T + ".ff.net.0.proj.bias", err);
    const float* fw2 = req(m, T + ".ff.net.2.weight", err);
    const float* fb2 = req(m, T + ".ff.net.2.bias", err);
    if (err.size()) return;

    const bool tr_dbg = g_first_step && T == "flow.decoder.estimator.down_blocks.0.1.0";
    Tensor ln({B, L, EST_C}), q({B, L, 512}), k({B, L, 512}), v({B, L, 512});
    layernorm(x, n1g, n1b, ln.p(), B * L, EST_C, 1e-5f);
    if (tr_dbg) flow_dbg("tr_ln", ln.p(), (int64_t) B * L * EST_C);
    linear(ln.p(), qw, nullptr, q.p(), B * L, EST_C, 512);
    linear(ln.p(), kw, nullptr, k.p(), B * L, EST_C, 512);
    linear(ln.p(), vw, nullptr, v.p(), B * L, EST_C, 512);
    Tensor qH({(size_t) B * 8 * L * 64}), kH({(size_t) B * 8 * L * 64}), vH({(size_t) B * 8 * L * 64});
    parallel_for((int64_t) B * L * 512, [&](int64_t idx) {
        const int c = (int) (idx % 512), t = (int) ((idx / 512) % L), b = (int) (idx / ((int64_t) L * 512));
        const int h = c / 64, d = c % 64;
        qH.p()[((size_t) b * 8 + h) * L * 64 + t * 64 + d] = q.p()[idx];
        kH.p()[((size_t) b * 8 + h) * L * 64 + t * 64 + d] = k.p()[idx];
        vH.p()[((size_t) b * 8 + h) * L * 64 + t * 64 + d] = v.p()[idx];
    });
    Tensor attH({(size_t) B * 8 * L * 64});
    attention(qH.p(), kH.p(), vH.p(), nullptr, attH.p(), B, 8, L, 64, 0.125f);
    Tensor att({B, L, 512}), ao({B, L, EST_C});
    parallel_for((int64_t) B * L * 512, [&](int64_t idx) {
        const int c = (int) (idx % 512), t = (int) ((idx / 512) % L), b = (int) (idx / ((int64_t) L * 512));
        const int h = c / 64, d = c % 64;
        att.p()[idx] = attH.p()[((size_t) b * 8 + h) * L * 64 + t * 64 + d];
    });
    if (tr_dbg) flow_dbg("tr_attH", attH.p(), (int64_t) B * 8 * L * 64);
    linear(att.p(), ow, ob, ao.p(), B * L, 512, EST_C);
    if (tr_dbg) flow_dbg("tr_ao", ao.p(), (int64_t) B * L * EST_C);
    parallel_for((int64_t) B * L * EST_C, [&](int64_t i) { x[i] += ao.p()[i]; });

    Tensor ln3({B, L, EST_C}), ff({B, L, EST_FF}), fo({B, L, EST_C});
    layernorm(x, n3g, n3b, ln3.p(), B * L, EST_C, 1e-5f);
    linear(ln3.p(), fw, fb, ff.p(), B * L, EST_C, EST_FF);
    activation(Act::GeluErf, ff.p(), ff.numel());
    linear(ff.p(), fw2, fb2, fo.p(), B * L, EST_FF, EST_C);
    if (tr_dbg) flow_dbg("tr_fo", fo.p(), (int64_t) B * L * EST_C);
    parallel_for((int64_t) B * L * EST_C, [&](int64_t i) { x[i] += fo.p()[i]; });
}

// One estimator evaluation for both CFG rows. x_in/mu_in/cond_in [2, 80, H]; spks_in [2, 80];
// out [2, 80, H]. Pack order: [x, mu, spks, cond] = 320 channels.
void estimator(Model& m, const float* x_in, const float* mu_in, const float* spks_in, const float* cond_in,
               float t, int H, float* out, std::string& err) {
    const int B = 2;
    g_first_step = (t == 0.f);
    // SinusoidalPosEmb(320) -> time_mlp
    Tensor te({B, 320}), tm({B, TIME}), tm2({B, TIME});
    const float mult = logf(10000.f) / 159.f;
    parallel_for(B * 160, [&](int64_t idx) {
        const int b = (int) (idx / 160), i = (int) (idx % 160);
        const float freq = expf(-(float) i * mult);
        const float a = 1000.f * t * freq;
        te.p()[(size_t) b * 320 + i] = sinf(a);
        te.p()[(size_t) b * 320 + 160 + i] = cosf(a);
    });
    const float* tw1 = req(m, "flow.decoder.estimator.time_mlp.linear_1.weight", err);
    const float* tb1 = req(m, "flow.decoder.estimator.time_mlp.linear_1.bias", err);
    const float* tw2 = req(m, "flow.decoder.estimator.time_mlp.linear_2.weight", err);
    const float* tb2 = req(m, "flow.decoder.estimator.time_mlp.linear_2.bias", err);
    if (err.size()) return;
    if (t == 0.f) flow_dbg("time_te", te.p(), (int64_t) B * 320);
    linear(te.p(), tw1, tb1, tm.p(), B, 320, TIME);
    if (t == 0.f) flow_dbg("time_l1_pre", tm.p(), (int64_t) B * TIME);
    activation(Act::Silu, tm.p(), tm.numel());
    if (t == 0.f) flow_dbg("time_l1_silu", tm.p(), (int64_t) B * TIME);
    linear(tm.p(), tw2, tb2, tm2.p(), B, TIME, TIME);
    if (t == 0.f) flow_dbg("time_mlp", tm2.p(), (int64_t) B * TIME);

    // pack [x, mu, spks, cond]
    Tensor x({B, 320, H});
    parallel_for((int64_t) B * 320 * H, [&](int64_t idx) {
        const int tt = (int) (idx % H), c = (int) ((idx / H) % 320), b = (int) (idx / ((int64_t) H * 320));
        const float* src = nullptr;
        int sc = c;
        if (c < 80) src = x_in + (size_t) b * 80 * H;
        else if (c < 160) { src = mu_in + (size_t) b * 80 * H; sc = c - 80; }
        else if (c < 240) { src = spks_in + (size_t) b * 80; sc = c - 160; }
        else { src = cond_in + (size_t) b * 80 * H; sc = c - 240; }
        x.p()[idx] = c < 240 && c >= 160 ? src[sc] : src[(size_t) sc * H + tt];
    });

    if (t == 0.f) flow_dbg("pack", x.p(), (int64_t) B * 320 * H);
    // down block: resnet(320->256) -> 4 transformer blocks -> skip; causal conv k3 -> mid input
    const std::string D0 = "flow.decoder.estimator.down_blocks.0.0";
    Tensor skip({B, EST_C, H}), mid({B, EST_C, H});
    resnet(x.p(), skip.p(), B, 320, EST_C, H, tm2.p(), D0, m, err);
    if (err.size()) return;
    if (t == 0.f) flow_dbg("down_resnet", skip.p(), (int64_t) B * EST_C * H);
    for (int j = 0; j < 4; ++j) {
        Tensor xt({B, H, EST_C});
        parallel_for((int64_t) B * H * EST_C, [&](int64_t idx) {
            const int c = (int) (idx % EST_C), tt = (int) ((idx / EST_C) % H), b = (int) (idx / ((int64_t) H * EST_C));
            xt.p()[idx] = skip.p()[((size_t) b * EST_C + c) * H + tt];
        });
        transformer_block(m, "flow.decoder.estimator.down_blocks.0.1." + std::to_string(j), xt.p(), B, H, err);
        if (err.size()) return;
        if (t == 0.f) flow_dbg(("down_tr_" + std::to_string(j)).c_str(), xt.p(), (int64_t) B * H * EST_C);
        parallel_for((int64_t) B * H * EST_C, [&](int64_t idx) {
            const int c = (int) (idx % EST_C), tt = (int) ((idx / EST_C) % H), b = (int) (idx / ((int64_t) H * EST_C));
            skip.p()[((size_t) b * EST_C + c) * H + tt] = xt.p()[idx];
        });
    }
    const float* dw = req(m, "flow.decoder.estimator.down_blocks.0.2.weight", err);
    const float* db = req(m, "flow.decoder.estimator.down_blocks.0.2.bias", err);
    if (err.size()) return;
    // causal conv k3 (left pad 2)
    parallel_for((int64_t) B * EST_C * H, [&](int64_t idx) {
        const int tt = (int) (idx % H), c = (int) ((idx / H) % EST_C), b = (int) (idx / ((int64_t) H * EST_C));
        float acc = db[c];
        for (int ci = 0; ci < EST_C; ++ci) {
            const float* wp = dw + ((size_t) c * EST_C + ci) * 3;
            for (int k = 0; k < 3; ++k) {
                const int i = tt + k - 2;
                if (i >= 0) acc += skip.p()[((size_t) b * EST_C + ci) * H + i] * wp[k];
            }
        }
        mid.p()[idx] = acc;
    });
    if (t == 0.f) flow_dbg("down_conv", mid.p(), (int64_t) B * EST_C * H);

    // 12 mid blocks: resnet(256->256) + 4 transformer blocks
    for (int i = 0; i < 12; ++i) {
        const std::string R = "flow.decoder.estimator.mid_blocks." + std::to_string(i) + ".0";
        Tensor next({B, EST_C, H});
        resnet(mid.p(), next.p(), B, EST_C, EST_C, H, tm2.p(), R, m, err);
        if (err.size()) return;
        if (i == 0) if (t == 0.f) flow_dbg("mid0_resnet", next.p(), (int64_t) B * EST_C * H);
        if (i == 1) if (t == 0.f) flow_dbg("mid1_resnet", next.p(), (int64_t) B * EST_C * H);
        for (int j = 0; j < 4; ++j) {
            Tensor xt({B, H, EST_C});
            parallel_for((int64_t) B * H * EST_C, [&](int64_t idx) {
                const int c = (int) (idx % EST_C), tt = (int) ((idx / EST_C) % H), b = (int) (idx / ((int64_t) H * EST_C));
                xt.p()[idx] = next.p()[((size_t) b * EST_C + c) * H + tt];
            });
            transformer_block(m, "flow.decoder.estimator.mid_blocks." + std::to_string(i) + ".1." + std::to_string(j),
                              xt.p(), B, H, err);
            if (err.size()) return;
            if (i == 0) if (t == 0.f) flow_dbg(("mid0_tr_" + std::to_string(j)).c_str(), xt.p(), (int64_t) B * H * EST_C);
            parallel_for((int64_t) B * H * EST_C, [&](int64_t idx) {
                const int c = (int) (idx % EST_C), tt = (int) ((idx / EST_C) % H), b = (int) (idx / ((int64_t) H * EST_C));
                next.p()[((size_t) b * EST_C + c) * H + tt] = xt.p()[idx];
            });
        }
        std::copy(next.d.begin(), next.d.end(), mid.p());
    }

    // up block: pack([mid, skip]) -> resnet(512->256) -> 4 transformer blocks -> causal conv k3
    Tensor up_in({B, 2 * EST_C, H});
    parallel_for((int64_t) B * 2 * EST_C * H, [&](int64_t idx) {
        const int tt = (int) (idx % H), c = (int) ((idx / H) % (2 * EST_C)), b = (int) (idx / ((int64_t) H * 2 * EST_C));
        const float* src = c < EST_C ? mid.p() : skip.p();
        const int sc = c < EST_C ? c : c - EST_C;
        up_in.p()[idx] = src[((size_t) b * EST_C + sc) * H + tt];
    });
    Tensor up({B, EST_C, H});
    resnet(up_in.p(), up.p(), B, 2 * EST_C, EST_C, H, tm2.p(), "flow.decoder.estimator.up_blocks.0.0", m, err);
    if (err.size()) return;
    if (t == 0.f) flow_dbg("up_resnet", up.p(), (int64_t) B * EST_C * H);
    for (int j = 0; j < 4; ++j) {
        Tensor xt({B, H, EST_C});
        parallel_for((int64_t) B * H * EST_C, [&](int64_t idx) {
            const int c = (int) (idx % EST_C), tt = (int) ((idx / EST_C) % H), b = (int) (idx / ((int64_t) H * EST_C));
            xt.p()[idx] = up.p()[((size_t) b * EST_C + c) * H + tt];
        });
        transformer_block(m, "flow.decoder.estimator.up_blocks.0.1." + std::to_string(j), xt.p(), B, H, err);
        if (err.size()) return;
        if (t == 0.f) flow_dbg(("up_tr_" + std::to_string(j)).c_str(), xt.p(), (int64_t) B * H * EST_C);
        parallel_for((int64_t) B * H * EST_C, [&](int64_t idx) {
            const int c = (int) (idx % EST_C), tt = (int) ((idx / EST_C) % H), b = (int) (idx / ((int64_t) H * EST_C));
            up.p()[((size_t) b * EST_C + c) * H + tt] = xt.p()[idx];
        });
    }
    const float* uw = req(m, "flow.decoder.estimator.up_blocks.0.2.weight", err);
    const float* ub = req(m, "flow.decoder.estimator.up_blocks.0.2.bias", err);
    if (err.size()) return;
    Tensor uf({B, EST_C, H});
    parallel_for((int64_t) B * EST_C * H, [&](int64_t idx) {
        const int tt = (int) (idx % H), c = (int) ((idx / H) % EST_C), b = (int) (idx / ((int64_t) H * EST_C));
        float acc = ub[c];
        for (int ci = 0; ci < EST_C; ++ci) {
            const float* wp = uw + ((size_t) c * EST_C + ci) * 3;
            for (int k = 0; k < 3; ++k) {
                const int i = tt + k - 2;
                if (i >= 0) acc += up.p()[((size_t) b * EST_C + ci) * H + i] * wp[k];
            }
        }
        uf.p()[idx] = acc;
    });
    if (t == 0.f) flow_dbg("up_conv", uf.p(), (int64_t) B * EST_C * H);

    // final_block (causal block) -> final_proj 1x1 -> out [2, 80, H]
    const float* fw = req(m, "flow.decoder.estimator.final_block.block.0.weight", err);
    const float* fb = req(m, "flow.decoder.estimator.final_block.block.0.bias", err);
    const float* flg = req(m, "flow.decoder.estimator.final_block.block.2.weight", err);
    const float* flb = req(m, "flow.decoder.estimator.final_block.block.2.bias", err);
    const float* pw = req(m, "flow.decoder.estimator.final_proj.weight", err);
    const float* pb = req(m, "flow.decoder.estimator.final_proj.bias", err);
    if (err.size()) return;
    Tensor fin({B, EST_C, H});
    causal_block(uf.p(), fin.p(), B, EST_C, EST_C, H, fw, fb, flg, flb);
    if (t == 0.f) flow_dbg("final_block", fin.p(), (int64_t) B * EST_C * H);
    parallel_for((int64_t) B * MEL * H, [&](int64_t idx) {
        const int tt = (int) (idx % H), c = (int) ((idx / H) % MEL), b = (int) (idx / ((int64_t) H * MEL));
        float acc = pb[c];
        for (int ci = 0; ci < EST_C; ++ci) acc += fin.p()[((size_t) b * EST_C + ci) * H + tt] * pw[(size_t) c * EST_C + ci];
        out[idx] = acc;
    });
    if (t == 0.f) flow_dbg("final_proj", out, (int64_t) B * MEL * H);
}

}  // namespace

bool flow_forward(Model& m, const float* spk192, const int32_t* prompt_tokens, int P,
                  const int32_t* gen_tokens, int G, const float* prompt_feat, int M1,
                  FlowResult& out, std::string& err) {
    const int N = P + G, H = 2 * N;
    // speaker: F.normalize -> Linear(192, 80)
    const float* spk_w = req(m, "flow.spk_embed_affine_layer.weight", err);
    const float* spk_b = req(m, "flow.spk_embed_affine_layer.bias", err);
    const float* in_emb = req(m, "flow.input_embedding.weight", err);
    if (err.size()) return false;
    double nrm = 0.0;
    for (int i = 0; i < SPK; ++i) nrm += (double) spk192[i] * (double) spk192[i];
    const float inv = 1.f / sqrtf((float) nrm + 1e-12f);
    Tensor spks({MEL});
    parallel_for(MEL, [&](int64_t c) {
        float acc = spk_b[c];
        for (int i = 0; i < SPK; ++i) acc += spk192[i] * inv * spk_w[(size_t) c * SPK + i];
        spks.p()[c] = acc;
    });
    out.spk80.assign(spks.p(), spks.p() + MEL);

    // token embeddings [N, E]
    Tensor tok({N, E});
    parallel_for((int64_t) N * E, [&](int64_t idx) {
        const int t = (int) (idx / E), c = (int) (idx % E);
        const int id = t < P ? prompt_tokens[t] : gen_tokens[t - P];
        tok.p()[idx] = in_emb[(size_t) id * E + c];
    });
    out.tok_emb.assign(tok.p(), tok.p() + (size_t) N * E);

    // embed.out: Linear -> LayerNorm(1e-5) -> * sqrt(E); positional table for the token rate
    const float* ew = req(m, "flow.encoder.embed.out.0.weight", err);
    const float* eb = req(m, "flow.encoder.embed.out.0.bias", err);
    const float* elg = req(m, "flow.encoder.embed.out.1.weight", err);
    const float* elb = req(m, "flow.encoder.embed.out.1.bias", err);
    if (err.size()) return false;
    Tensor xs({N, E}), ln({N, E});
    linear(tok.p(), ew, eb, xs.p(), N, E, E);
    layernorm(xs.p(), elg, elb, ln.p(), N, E, 1e-5f);
    const float xscale = sqrtf((float) E);
    parallel_for((int64_t) N * E, [&](int64_t i) { xs.p()[i] = ln.p()[i] * xscale; });
    Tensor pos_tok({(2 * N - 1) * E});
    rel_pos_table(N, pos_tok.p());
    flow_dbg("embed", xs.p(), (int64_t) N * E);
    out.enc_input.assign(xs.p(), xs.p() + (size_t) N * E);

    // pre_lookahead (no context): pad right 3 -> conv1 k4 -> leaky_relu -> pad left 2 -> conv2 k3 -> + residual
    const float* c1w = req(m, "flow.encoder.pre_lookahead_layer.conv1.weight", err);
    const float* c1b = req(m, "flow.encoder.pre_lookahead_layer.conv1.bias", err);
    const float* c2w = req(m, "flow.encoder.pre_lookahead_layer.conv2.weight", err);
    const float* c2b = req(m, "flow.encoder.pre_lookahead_layer.conv2.bias", err);
    if (err.size()) return false;
    Tensor ct({E, N + 3}), cv({E, N}), back({N, E});
    parallel_for((int64_t) E * (N + 3), [&](int64_t idx) {
        const int t = (int) (idx % (N + 3)), c = (int) ((idx / (N + 3)) % E);
        ct.p()[idx] = t < N ? xs.p()[(size_t) t * E + c] : 0.f;
    });
    conv1d(ct.p(), c1w, c1b, cv.p(), E, E, N + 3, 4, 1, 1, 0, 0, 1);
    activation(Act::Leaky001, cv.p(), cv.numel());
    // pad left 2 then conv2 k3, implemented directly with the pad in the gather
    parallel_for((int64_t) E * N, [&](int64_t idx) {
        const int t = (int) (idx % N), c = (int) ((idx / N) % E);
        float acc = c2b[c];
        for (int ci = 0; ci < E; ++ci) {
            const float* wp = c2w + ((size_t) c * E + ci) * 3;
            for (int k = 0; k < 3; ++k) {
                const int i = t + k - 2;
                if (i >= 0) acc += cv.p()[(size_t) ci * N + i] * wp[k];
            }
        }
        back.p()[(size_t) t * E + c] = acc + xs.p()[(size_t) t * E + c];
    });
    flow_dbg("pre_lookahead_layer", back.p(), (int64_t) N * E);
    xs = std::move(back);

    // 6 token-rate conformer layers
    for (int i = 0; i < ENC_LAYERS; ++i) {
        conformer_layer(m, "flow.encoder.encoders." + std::to_string(i), xs.p(), N, pos_tok.p(), err);
        if (err.size()) return false;
        flow_dbg(("encoders_" + std::to_string(i)).c_str(), xs.p(), (int64_t) N * E);
    }
    out.enc_tok.assign(xs.p(), xs.p() + (size_t) N * E);

    // upsample: nearest x2 on time, pad left 4, conv k5
    const float* uw = req(m, "flow.encoder.up_layer.conv.weight", err);
    const float* ub = req(m, "flow.encoder.up_layer.conv.bias", err);
    if (err.size()) return false;
    Tensor up({E, 2 * N + 4}), uv({E, 2 * N}), back2({2 * N, E});
    parallel_for((int64_t) E * (2 * N + 4), [&](int64_t idx) {
        const int t = (int) (idx % (2 * N + 4)), c = (int) ((idx / (2 * N + 4)) % E);
        const int i = t - 4;
        up.p()[idx] = i >= 0 ? xs.p()[(size_t) (i / 2) * E + c] : 0.f;
    });
    conv1d(up.p(), uw, ub, uv.p(), E, E, 2 * N + 4, 5, 1, 1, 0, 0, 1);
    flow_dbg("up_layer", uv.p(), (int64_t) E * 2 * N);
    parallel_for((int64_t) 2 * N * E, [&](int64_t idx) {
        const int t = (int) (idx / E), c = (int) (idx % E);
        back2.p()[idx] = uv.p()[(size_t) c * (2 * N) + t];
    });
    xs = std::move(back2);

    // up_embed.out + mel-rate positional table
    const float* uww = req(m, "flow.encoder.up_embed.out.0.weight", err);
    const float* uwb = req(m, "flow.encoder.up_embed.out.0.bias", err);
    const float* ulg = req(m, "flow.encoder.up_embed.out.1.weight", err);
    const float* ulb = req(m, "flow.encoder.up_embed.out.1.bias", err);
    if (err.size()) return false;
    Tensor uout({2 * N, E}), uln({2 * N, E});
    linear(xs.p(), uww, uwb, uout.p(), 2 * N, E, E);
    layernorm(uout.p(), ulg, ulb, uln.p(), 2 * N, E, 1e-5f);
    parallel_for((int64_t) 2 * N * E, [&](int64_t i) { xs.p()[i] = uln.p()[i] * xscale; });
    flow_dbg("up_embed", xs.p(), (int64_t) 2 * N * E);
    Tensor pos_mel({(4 * N - 1) * E});
    rel_pos_table(2 * N, pos_mel.p());

    // 4 mel-rate conformer layers
    for (int i = 0; i < UP_LAYERS; ++i) {
        conformer_layer(m, "flow.encoder.up_encoders." + std::to_string(i), xs.p(), 2 * N, pos_mel.p(), err);
        if (err.size()) return false;
        flow_dbg(("up_encoders_" + std::to_string(i)).c_str(), xs.p(), (int64_t) 2 * N * E);
    }
    const float* ang = req(m, "flow.encoder.after_norm.weight", err);
    const float* anb = req(m, "flow.encoder.after_norm.bias", err);
    if (err.size()) return false;
    Tensor enc_h({H, E});
    layernorm(xs.p(), ang, anb, enc_h.p(), H, E, 1e-5f);
    flow_dbg("after_norm", enc_h.p(), (int64_t) H * E);
    out.enc_h.assign(enc_h.p(), enc_h.p() + (size_t) H * E);

    // encoder_proj -> mu [MEL, H]; conds [MEL, H] with prompt_feat in the first M1 frames
    const float* pw = req(m, "flow.encoder_proj.weight", err);
    const float* pb = req(m, "flow.encoder_proj.bias", err);
    if (err.size()) return false;
    Tensor h80({H, MEL}), mu({MEL, H}), cond({MEL, H}, 0.f);
    linear(enc_h.p(), pw, pb, h80.p(), H, E, MEL);
    parallel_for((int64_t) H * MEL, [&](int64_t idx) {
        const int t = (int) (idx / MEL), c = (int) (idx % MEL);
        mu.p()[(size_t) c * H + t] = h80.p()[idx];
        if (t < M1) cond.p()[(size_t) c * H + t] = prompt_feat[(size_t) t * MEL + c];
    });
    out.mu.assign(mu.p(), mu.p() + (size_t) MEL * H);
    out.cond.assign(cond.p(), cond.p() + (size_t) MEL * H);

    // CFM: fixed noise slice, cosine t_span, 10 Euler steps with batch-2 CFG
    const float* noise = req(m, "bake.cfm_noise", err);
    if (err.size()) return false;
    Tensor x({MEL, H});
    parallel_for((int64_t) MEL * H, [&](int64_t idx) {
        const int t = (int) (idx % H), c = (int) (idx / H);
        x.p()[idx] = noise[(size_t) c * 15000 + t];
    });
    out.x0.assign(x.p(), x.p() + (size_t) MEL * H);
    float tspan[11];
    for (int i = 0; i <= 10; ++i) {
        const float u = (float) i / 10.f;
        tspan[i] = 1.f - cosf(u * 0.5f * kPi);
    }
    out.tspan.assign(tspan, tspan + 11);
    out.steps.assign(11 * (size_t) MEL * H, 0.f);
    std::copy(x.p(), x.p() + (size_t) MEL * H, out.steps.begin());

    float t = tspan[0], dt = tspan[1] - tspan[0];
    Tensor x_in({2, MEL, H}), mu_in({2, MEL, H}), cond_in({2, MEL, H}, 0.f), dphi({2, MEL, H});
    Tensor spks_in({2, MEL}, 0.f);
    for (int step = 1; step <= 10; ++step) {
        parallel_for((int64_t) MEL * H, [&](int64_t idx) {
            x_in.p()[idx] = x.p()[idx];
            x_in.p()[(size_t) MEL * H + idx] = x.p()[idx];
            mu_in.p()[idx] = mu.p()[idx];
            mu_in.p()[(size_t) MEL * H + idx] = 0.f;
            cond_in.p()[idx] = cond.p()[idx];
            cond_in.p()[(size_t) MEL * H + idx] = 0.f;
        });
        parallel_for(MEL, [&](int64_t c) {
            spks_in.p()[c] = spks.p()[c];
            spks_in.p()[MEL + c] = 0.f;
        });
        estimator(m, x_in.p(), mu_in.p(), spks_in.p(), cond_in.p(), t, H, dphi.p(), err);
        if (err.size()) return false;
        parallel_for((int64_t) MEL * H, [&](int64_t idx) {
            const float d = 1.7f * dphi.p()[idx] - 0.7f * dphi.p()[(size_t) MEL * H + idx];
            x.p()[idx] += dt * d;
        });
        t += dt;
        std::copy(x.p(), x.p() + (size_t) MEL * H, out.steps.begin() + (size_t) step * MEL * H);
        if (step < 10) dt = tspan[step + 1] - t;
    }

    // generated mel = x[:, :, M1:]
    out.mel.resize((size_t) MEL * (H - M1));
    parallel_for((int64_t) MEL * (H - M1), [&](int64_t idx) {
        const int t = (int) (idx % (H - M1)), c = (int) (idx / (H - M1));
        out.mel[idx] = x.p()[(size_t) c * H + (t + M1)];
    });
    return true;
}

}  // namespace basalt::models::cosyvoice2
