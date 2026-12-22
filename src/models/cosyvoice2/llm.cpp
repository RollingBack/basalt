// src/models/cosyvoice2/llm.cpp - CosyVoice2 Qwen2LM: 24-layer Qwen2 (14 heads / 2 KV heads, head dim 64,
// RoPE theta 1e6 split-half, RMSNorm, SwiGLU) over the [sos, text, task, prompt-speech] embedding sequence,
// a per-layer KV cache for autoregressive speech-token decoding, the llm_decoder speech head and the reference
// ras_sampling (nucleus 0.8/25, last-10 repetition resample) driven by the torch-CUDA-Philox CPU emulation in
// rng.hpp. Decode follows the intended full-causal-context semantics (the reference inference_bistream mask),
// per the user decision of 2026-12-22; the reference inference_wrapper drops the cache with the installed
// transformers and ignores the text after step 0.
#include "model.hpp"
#include "rng.hpp"

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int H = 896, NH = 14, NKV = 2, HD = 64, KW = NKV * HD, FF = 4864, SV = 6564, TOK = 6561;
constexpr float kEps = 1e-6f;

std::string layer(int i, const char* leaf) {
    return "lm.layers." + std::to_string(i) + "." + leaf;
}

// Split-half RoPE on a time-major [rows, heads * HD] tensor, in place, reading each pair's originals once.
void rope(float* x, int rows, int heads, int pos0) {
    parallel_for((int64_t) rows * heads * (HD / 2), [&](int64_t idx) {
        const int i = (int) (idx % (HD / 2));
        const int t = (int) ((idx / (HD / 2)) % rows);
        const int h = (int) (idx / ((int64_t) (HD / 2) * rows));
        const double inv_freq = 1.0 / std::pow(1000000.0, (2.0 * i) / HD);
        const double ang = (double) (pos0 + t) * inv_freq;
        const float c = (float) std::cos(ang), s = (float) std::sin(ang);
        float* p = x + ((size_t) t * heads + h) * HD;
        const float a0 = p[i], a1 = p[i + HD / 2];
        p[i] = a0 * c - a1 * s;
        p[i + HD / 2] = a1 * c + a0 * s;
    });
}

// GQA attention over the layer cache. q [rows, NH * HD]; kc/vc [Tk, KW]; out [rows, NH * HD].
// causal (prefill): query t attends keys 0..pos0+t; otherwise all Tk keys (single-query decode).
void gqa(const float* q, const float* kc, const float* vc, float* out, int rows, int pos0, int Tk, bool causal) {
    parallel_for((int64_t) rows * NH, [&](int64_t idx) {
        thread_local std::vector<float> scores;
        const int h = (int) (idx / rows), t = (int) (idx % rows);
        const int hk = h / (NH / NKV);
        const float* qp = q + ((size_t) t * NH + h) * HD;
        const int jmax = causal ? pos0 + t : Tk - 1;
        scores.resize((size_t) jmax + 1);
        float mx = -INFINITY;
        for (int j = 0; j <= jmax; ++j) {
            const float* kp = kc + (size_t) j * KW + hk * HD;
            float s = 0.f;
            for (int d = 0; d < HD; ++d) s += qp[d] * kp[d];
            s *= 0.125f;
            scores[j] = s;
            mx = std::max(mx, s);
        }
        double sum = 0.0;
        for (int j = 0; j <= jmax; ++j) {
            scores[j] = expf(scores[j] - mx);
            sum += scores[j];
        }
        float* op = out + ((size_t) t * NH + h) * HD;
        for (int d = 0; d < HD; ++d) op[d] = 0.f;
        for (int j = 0; j <= jmax; ++j) {
            const float p = (float) (scores[j] / sum);
            const float* vp = vc + (size_t) j * KW + hk * HD;
            for (int d = 0; d < HD; ++d) op[d] += p * vp[d];
        }
    });
}

bool llm_layer(Model& m, int i, const float* X, float* Y, int rows, int pos0, bool causal,
               float* kc, float* vc, std::string& err) {
    const float* in_norm = m.w(layer(i, "input_layernorm.weight"));
    const float* qw = m.w(layer(i, "self_attn.q_proj.weight"));
    const float* qb = m.w(layer(i, "self_attn.q_proj.bias"));
    const float* kw = m.w(layer(i, "self_attn.k_proj.weight"));
    const float* kb = m.w(layer(i, "self_attn.k_proj.bias"));
    const float* vw = m.w(layer(i, "self_attn.v_proj.weight"));
    const float* vb = m.w(layer(i, "self_attn.v_proj.bias"));
    const float* ow = m.w(layer(i, "self_attn.o_proj.weight"));
    const float* g = m.w(layer(i, "mlp.gate_proj.weight"));
    const float* u = m.w(layer(i, "mlp.up_proj.weight"));
    const float* dw = m.w(layer(i, "mlp.down_proj.weight"));
    const float* post_norm = m.w(layer(i, "post_attention_layernorm.weight"));
    if (!in_norm || !qw || !qb || !kw || !kb || !vw || !vb || !ow || !g || !u || !dw || !post_norm) {
        err = "llm: missing weights in layer " + std::to_string(i);
        return false;
    }
    Tensor ln({rows, H}), q({rows, NH * HD}), k({rows, KW}), v({rows, KW});
    rmsnorm(X, in_norm, ln.p(), rows, H, kEps);
    linear(ln.p(), qw, qb, q.p(), rows, H, NH * HD);
    linear(ln.p(), kw, kb, k.p(), rows, H, KW);
    linear(ln.p(), vw, vb, v.p(), rows, H, KW);
    rope(q.p(), rows, NH, pos0);
    rope(k.p(), rows, NKV, pos0);

    const int Tk = pos0 + rows;
    parallel_for((int64_t) rows * KW, [&](int64_t idx) {
        const int d = (int) (idx % KW), t = (int) (idx / KW);
        kc[(size_t) (pos0 + t) * KW + d] = k.p()[idx];
        vc[(size_t) (pos0 + t) * KW + d] = v.p()[idx];
    });

    Tensor att({rows, NH * HD}), ao({rows, H});
    gqa(q.p(), kc, vc, att.p(), rows, pos0, Tk, causal);
    linear(att.p(), ow, nullptr, ao.p(), rows, NH * HD, H);
    parallel_for((int64_t) rows * H, [&](int64_t i2) { Y[i2] = X[i2] + ao.p()[i2]; });

    Tensor ff({rows, FF}), fu({rows, FF}), down({rows, H});
    rmsnorm(Y, post_norm, ln.p(), rows, H, kEps);
    linear(ln.p(), g, nullptr, ff.p(), rows, H, FF);
    linear(ln.p(), u, nullptr, fu.p(), rows, H, FF);
    parallel_for((int64_t) rows * FF, [&](int64_t i2) {
        const float a = ff.p()[i2];
        ff.p()[i2] = a / (1.f + expf(-a)) * fu.p()[i2];
    });
    linear(ff.p(), dw, nullptr, down.p(), rows, FF, H);
    parallel_for((int64_t) rows * H, [&](int64_t i2) { Y[i2] += down.p()[i2]; });
    return true;
}

void log_softmax(const float* logits, float* out, int n) {
    float mx = logits[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        out[i] = expf(logits[i] - mx);
        sum += out[i];
    }
    for (int i = 0; i < n; ++i) out[i] = logf(out[i] / (float) sum);
}

}  // namespace

bool llm_decode(Model& m, const std::vector<int32_t>& text, const std::vector<int32_t>& prompt_text,
                const std::vector<int32_t>& prompt_speech, int max_len, CudaRng& rng,
                LlmResult& out, std::string& err) {
    const int N = (int) text.size();
    const int min_len = 2 * N;
    if (max_len <= 0) max_len = 20 * N;
    const int P = (int) prompt_text.size(), S = (int) prompt_speech.size();
    const int L0 = 1 + P + N + 1 + S;
    const int max_pos = L0 + max_len;

    const float* embed = m.w("lm.embed_tokens.weight");
    const float* speech = m.w("lm.speech_embedding.weight");
    const float* task = m.w("lm.task_embedding.weight");
    const float* dec_w = m.w("lm.decoder.weight");
    const float* dec_b = m.w("lm.decoder.bias");
    const float* final_norm = m.w("lm.norm.weight");
    if (!embed || !speech || !task || !dec_w || !dec_b || !final_norm) {
        err = "llm: missing embedding/decoder weights";
        return false;
    }

    // [sos, embed_tokens(prompt_text + text), task_id, speech_embedding(prompt_speech)]
    Tensor emb({L0, H});
    parallel_for((int64_t) L0 * H, [&](int64_t idx) {
        const int t = (int) (idx / H), c = (int) (idx % H);
        const float* row = nullptr;
        if (t == 0) row = task;
        else if (t == 1 + P + N) row = task + H;
        else if (t > 1 + P + N) row = speech + (size_t) prompt_speech[t - (2 + P + N)] * H;
        else {
            const int ti = t - 1;
            const int id = ti < P ? prompt_text[ti] : text[ti - P];
            row = embed + (size_t) id * H;
        }
        for (int j = 0; j < H; ++j) emb.p()[(size_t) t * H + j] = row[j];
    });

    std::vector<float> kcache((size_t) 24 * max_pos * KW, 0.f), vcache((size_t) 24 * max_pos * KW, 0.f);
    const size_t layer_stride = (size_t) max_pos * KW;

    Tensor x = emb;
    for (int i = 0; i < 24; ++i) {
        Tensor next({L0, H});
        if (!llm_layer(m, i, x.p(), next.p(), L0, 0, true, kcache.data() + i * layer_stride,
                       vcache.data() + i * layer_stride, err)) return false;
        x = std::move(next);
    }

    auto final_hidden = [&](const float* X, int rows, float* hidden) {
        rmsnorm(X + (size_t) (rows - 1) * H, final_norm, hidden, 1, H, kEps);
    };

    out.tokens.clear();
    out.hidden.clear();
    out.logp0.clear();
    std::vector<int32_t> history;

    Tensor cur({1, H});
    final_hidden(x.p(), L0, cur.p());

    for (int i = 0; i < max_len; ++i) {
        Tensor logits({SV}), logp({SV});
        linear(cur.p(), dec_w, dec_b, logits.p(), 1, H, SV);
        log_softmax(logits.p(), logp.p(), SV);
        if (i == 0) out.logp0.assign(logp.p(), logp.p() + SV);
        out.hidden.insert(out.hidden.end(), cur.p(), cur.p() + H);

        std::vector<float> ws(logp.p(), logp.p() + SV);
        if (i < min_len) ws[TOK] = -INFINITY;
        // softmax -> stable descending sort -> nucleus 0.8 / 25
        std::vector<float> probs(SV);
        float mx = ws[0];
        for (int j = 1; j < SV; ++j) mx = std::max(mx, ws[j]);
        double sum = 0.0;
        for (int j = 0; j < SV; ++j) {
            probs[j] = expf(ws[j] - mx);
            sum += probs[j];
        }
        for (int j = 0; j < SV; ++j) probs[j] = (float) (probs[j] / sum);
        std::vector<int32_t> order(SV);
        for (int j = 0; j < SV; ++j) order[j] = j;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
        std::vector<float> plist;
        std::vector<int32_t> ilist;
        float cum = 0.f;
        for (int j = 0; j < SV; ++j) {
            if (cum < 0.8f && (int) plist.size() < 25) {
                const float v = probs[order[j]];
                cum += v;
                plist.push_back(v);
                ilist.push_back(order[j]);
            } else break;
        }
        int32_t top = ilist[rng.multinomial(plist.data(), (int32_t) plist.size())];
        int rep = 0;
        for (int j = (int) history.size() - 1; j >= 0 && j >= (int) history.size() - 10; --j)
            if (history[j] == top) ++rep;
        if (rep >= 1) {
            ws[top] = -INFINITY;
            float mx2 = ws[0];
            for (int j = 1; j < SV; ++j) mx2 = std::max(mx2, ws[j]);
            double sum2 = 0.0;
            for (int j = 0; j < SV; ++j) {
                probs[j] = expf(ws[j] - mx2);
                sum2 += probs[j];
            }
            for (int j = 0; j < SV; ++j) probs[j] = (float) (probs[j] / sum2);
            top = rng.multinomial(probs.data(), SV);
        }
        if (top == 6561 || top == 6562 || top == 6563) break;
        history.push_back(top);
        out.tokens.push_back(top);

        // next step: the generated token embedding at position L0 + generated.size() - 1
        const int pos = L0 + (int) out.tokens.size() - 1;
        parallel_for(H, [&](int64_t j) { cur.p()[j] = speech[(size_t) top * H + j]; });
        // explicit 24-layer chain with owned tensors
        std::vector<Tensor> chain;
        chain.push_back(Tensor({1, H}));
        std::copy(cur.p(), cur.p() + H, chain[0].p());
        for (int li = 0; li < 24; ++li) {
            chain.push_back(Tensor({1, H}));
            if (!llm_layer(m, li, chain[li].p(), chain[li + 1].p(), 1, pos, false,
                           kcache.data() + li * layer_stride, vcache.data() + li * layer_stride, err)) return false;
        }
        final_hidden(chain[24].p(), 1, cur.p());
    }
    return true;
}

}  // namespace basalt::models::cosyvoice2
