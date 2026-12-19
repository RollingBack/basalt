// src/models/fishdrama3/voice.cpp - Drama 3 TTS: backbone decode + tower codes + DAC.
#include "basalt/models/fishdrama3/voice.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::models::fishdrama3 {
namespace {

bool is_semantic(const AudioGeometry& g, int64_t tok) {
    return tok >= g.semantic_start_token && tok <= g.semantic_end_token;
}

void mix_backbone_emb(const AudioGeometry& g, const TowerWeights& tw, const float* text_emb, const Frame& fr, float* out) {
    const int D = g.dim;
    const int count = g.vq_backbone_codebooks;
    std::memcpy(out, text_emb, (size_t) D * sizeof(float));
    if (!is_semantic(g, fr.ids[0]) || count < 1) return;
    const int V = g.codebook_vocab;
    const uint16_t* table = tw.codebook_embeddings.data;
    std::vector<float> extra((size_t) D, 0.f);
    for (int c = 1; c < 1 + count; ++c) {
        const int64_t code = fr.ids[(size_t) (1 + c)];
        const int64_t row = (int64_t) c * V + std::clamp(code, (int64_t) 0, (int64_t) V - 1);
        const uint16_t* e = table + row * D;
        for (int i = 0; i < D; ++i) extra[(size_t) i] += kernels::f32_from_bf16(e[i]);
    }
    const float scale = 1.0f / std::sqrt((float) (1 + count));
    for (int i = 0; i < D; ++i) out[i] = (text_emb[i] + extra[(size_t) i]) * scale;
}

bool speak_logits(model::ModelSession& sess, const AudioGeometry& g, const float* hidden, float* logits, int64_t n_vocab,
                  std::string& err) {
    const int row0 = (int) g.eos_token;
    const int nrows = (int) (g.semantic_end_token - g.eos_token + 1);
    if (row0 < 0 || nrows < 1 || (int64_t) row0 + nrows > n_vocab) {
        err = "speak: semantic head span is outside the vocabulary";
        return false;
    }
    std::vector<float> span((size_t) nrows);
    if (model::Result r = sess.head_span(hidden, row0, nrows, span.data()); !r.ok()) {
        err = r.message;
        return false;
    }
    std::fill(logits, logits + n_vocab, -std::numeric_limits<float>::infinity());
    std::memcpy(logits + row0, span.data(), (size_t) nrows * sizeof(float));
    return true;
}

bool decode_row(model::ModelSession& sess, const AudioGeometry& g, const float* emb, const float* emb_device, int64_t pos,
                float* logits, float* hidden, int64_t n_vocab, std::string& err) {
    model::DecodeRequest r;
    r.n_tokens = 1;
    r.pos = pos;
    r.embeddings = emb;
    r.embeddings_device = emb_device;
    r.hidden = hidden;
    r.skip_head = true;
    int32_t dummy = 0;
    r.tokens = &dummy;
    const model::Result res = sess.decode_window(r);
    if (!res.ok()) {
        err = res.message;
        return false;
    }
    return speak_logits(sess, g, hidden, logits, n_vocab, err);
}

bool deliver_pcm(const VoiceRequest& req, VoiceResult& out, const std::vector<float>& pcm, std::string& err) {
    if (pcm.empty()) return true;
    out.wav.insert(out.wav.end(), pcm.begin(), pcm.end());
    if (!req.emit) return true;
    if (!req.emit(pcm.data(), (int) pcm.size())) {
        err = err.empty() ? "voice: emit aborted" : err;
        return false;
    }
    return true;
}

bool enqueue_dac(DacCuda& dac, const AudioGeometry& g, const std::vector<Frame>& gen, int& emitted_frames,
                 std::string& err) {
    if (gen.empty() || (int) gen.size() <= emitted_frames) return true;
    const int T = (int) gen.size();
    const int n = T - emitted_frames;
    std::vector<int32_t> codes((size_t) g.num_codebooks * (size_t) n);
    for (int t = 0; t < n; ++t)
        for (int c = 0; c < g.num_codebooks; ++c)
            codes[(size_t) c * n + t] = (int32_t) gen[(size_t) (emitted_frames + t)].ids[(size_t) (1 + c)];
    if (dac.ok()) {
        if (!dac.push_frames_async(codes.data(), g.num_codebooks, n, err)) return false;
    } else {
        err = "voice: host DAC should use sync emit path";
        return false;
    }
    emitted_frames = T;
    return true;
}

bool poll_and_deliver(DacCuda& dac, const VoiceRequest& req, VoiceResult& out, bool wait, std::string& err) {
    if (!dac.ok()) return true;
    std::vector<float> pcm;
    if (!dac.poll_pcm(pcm, wait, err)) return false;
    if (pcm.empty()) return true;
    return deliver_pcm(req, out, pcm, err);
}

bool emit_pcm_sync(DacCuda& dac, const AudioGeometry& g, const std::vector<Frame>& gen, int& emitted_frames,
                   const VoiceRequest& req, VoiceResult& out, std::string& err) {
    if (gen.empty() || (int) gen.size() <= emitted_frames) return true;
    // Chunk large flushes (non-stream final push) so DAC scratch stays bounded.
    constexpr int kMaxPush = 8;
    while ((int) gen.size() > emitted_frames) {
        const int n = std::min(kMaxPush, (int) gen.size() - emitted_frames);
        std::vector<int32_t> codes((size_t) g.num_codebooks * (size_t) n);
        for (int t = 0; t < n; ++t)
            for (int c = 0; c < g.num_codebooks; ++c)
                codes[(size_t) c * n + t] = (int32_t) gen[(size_t) (emitted_frames + t)].ids[(size_t) (1 + c)];
        std::vector<float> pcm;
        if (!dac.push_frames(codes.data(), g.num_codebooks, n, pcm, err)) return false;
        emitted_frames += n;
        if (!deliver_pcm(req, out, pcm, err)) return false;
    }
    return true;
}

}  // namespace

bool generate_voice(model::ModelSession& sess, TowerCuda& tower, const TowerWeights& tw, DacCuda& dac,
                    const VoiceRequest& req, VoiceResult& out, std::string& err) {
    out = {};
    if (!req.frames || req.n_prompt_rows < 1) {
        err = "voice: empty prompt";
        return false;
    }
    const AudioGeometry& g = tower.geo();
    const int width = 1 + g.num_codebooks;
    const int D = req.n_embd;
    const int64_t vocab = req.n_vocab;
    tower.set_seed(req.seed);

    std::vector<Frame> all((size_t) req.n_prompt_rows);
    for (int i = 0; i < req.n_prompt_rows; ++i) {
        all[(size_t) i].ids.assign((size_t) width, 0);
        for (int c = 0; c < width; ++c) all[(size_t) i].ids[(size_t) c] = req.frames[(size_t) i * width + c];
    }

    std::vector<float> emb((size_t) D), text_emb((size_t) D), logits((size_t) vocab), hidden((size_t) D);
    std::vector<float> last_logits((size_t) vocab), last_hidden((size_t) D);
    const bool on_device = tower.ok();
    float *d_text = nullptr, *d_emb = nullptr;
    struct DeviceBufs {
        float*& a;
        float*& b;
        ~DeviceBufs() {
            if (a) cudaFree(a);
            if (b) cudaFree(b);
        }
    } bufs{d_text, d_emb};
    if (on_device) {
        const size_t bytes = (size_t) kernels::kDecMaxT * (size_t) D * sizeof(float);
        if (cudaMalloc((void**) &d_text, bytes) != cudaSuccess || cudaMalloc((void**) &d_emb, bytes) != cudaSuccess) {
            err = "voice: out of device memory for embeddings";
            return false;
        }
    }

    for (int row0 = 0; row0 < req.n_prompt_rows;) {
        const int T = std::min(kernels::kDecMaxT, req.n_prompt_rows - row0);
        basalt::core::progress_at("speak prefill", row0);
        basalt::core::progress_beat();
        if (req.stop && req.stop()) {
            out.finish = "stop";
            return true;
        }
        std::vector<int32_t> toks((size_t) T);
        std::vector<float> text((size_t) T * (size_t) D), win_emb((size_t) T * (size_t) D), win_hid((size_t) T * (size_t) D);
        for (int t = 0; t < T; ++t) toks[(size_t) t] = (int32_t) all[(size_t) (row0 + t)].ids[0];
        model::DecodeRequest r;
        r.n_tokens = T;
        r.pos = row0;
        r.tokens = toks.data();
        r.skip_head = true;
        if (on_device) {
            if (model::Result e = sess.embed_tokens_device(toks.data(), T, d_text); !e.ok()) {
                err = e.message;
                return false;
            }
            for (int t = 0; t < T; ++t) {
                if (!tower.mix_backbone(d_text + (size_t) t * (size_t) D, all[(size_t) (row0 + t)].ids.data(),
                                        d_emb + (size_t) t * (size_t) D, err))
                    return false;
            }
            r.embeddings_device = d_emb;
        } else {
            if (model::Result e = sess.embed_tokens(toks.data(), T, text.data()); !e.ok()) {
                err = e.message;
                return false;
            }
            for (int t = 0; t < T; ++t)
                mix_backbone_emb(g, tw, text.data() + (size_t) t * (size_t) D, all[(size_t) (row0 + t)],
                                 win_emb.data() + (size_t) t * (size_t) D);
            r.embeddings = win_emb.data();
            r.hidden_rows = win_hid.data();
            r.hidden = last_hidden.data();
        }
        if (model::Result d = sess.decode_window(r); !d.ok()) {
            err = d.message;
            return false;
        }
        for (int t = 0; t < T; ++t) {
            const int i = row0 + t;
            if (i + 1 < req.n_prompt_rows) {
                const float* hid = on_device ? sess.captured_hidden_device(t) : win_hid.data() + (size_t) t * (size_t) D;
                if (!hid || !tower.prefill_row(hid, i, all[(size_t) i], all[(size_t) (i + 1)], err)) {
                    if (!hid) err = "voice: missing captured hidden";
                    return false;
                }
            }
        }
        row0 += T;
    }
    if (!speak_logits(sess, g, on_device ? nullptr : last_hidden.data(), last_logits.data(), vocab, err)) return false;

    Frame prev = all.back();
    out.finish = "length";
    int emitted_frames = 0;
    if (!dac.begin_stream(err)) return false;
    const int first_every = (req.emit && req.emit_every_frames > 0) ? req.emit_every_frames : 0;
    const int steady_every =
        first_every > 0 ? (req.emit_steady_frames > 0 ? req.emit_steady_frames : req.emit_every_frames) : 0;
    int next_emit = first_every;
    int emit_stride = first_every;
    const bool async_dac = dac.ok() && first_every > 0;
    std::vector<int64_t> history;
    history.reserve((size_t) (req.n_prompt_rows + req.max_new_frames));
    for (const Frame& fr : all) history.push_back(fr.ids[0]);

    auto drain_or_abort = [&](bool wait) -> bool {
        if (!async_dac) return true;
        if (!poll_and_deliver(dac, req, out, wait, err)) {
            if (req.stop && req.stop()) {
                out.finish = "stop";
                return true;
            }
            return false;
        }
        return true;
    };

    for (int step = 0; step < req.max_new_frames; ++step) {
        basalt::core::progress_at("speak", step);
        basalt::core::progress_beat();
        if (req.stop && req.stop()) {
            out.finish = "stop";
            break;
        }
        if (!drain_or_abort(false)) return false;

        const int position = req.n_prompt_rows - 1 + step;
        Frame sampled;
        const float* hid = on_device ? sess.captured_hidden_device(-1) : last_hidden.data();
        if (!hid || !tower.decode_step(last_logits.data(), vocab, hid, position, prev, req.sampling, history.data(),
                                       (int) history.size(), sampled, err)) {
            if (!hid) err = "voice: missing captured hidden";
            return false;
        }
        if (sampled.ids[0] == g.eos_token) {
            out.finish = "eos";
            break;
        }
        out.frames.push_back(sampled);
        prev = sampled;
        history.push_back(sampled.ids[0]);

        if (first_every > 0 && (int) out.frames.size() >= next_emit) {
            basalt::core::progress_at("speak dac", (int) out.frames.size());
            basalt::core::progress_beat();
            const bool first_pcm = emitted_frames == 0;
            if (async_dac) {
                if (!drain_or_abort(true)) return out.finish == "stop";
                if (!enqueue_dac(dac, g, out.frames, emitted_frames, err)) {
                    if (req.stop && req.stop()) {
                        out.finish = "stop";
                        return true;
                    }
                    return false;
                }
                // Publish the first chunk immediately so TTFA sees emit_every (not the later steady).
                if (first_pcm && !drain_or_abort(true)) return out.finish == "stop";
            } else if (!emit_pcm_sync(dac, g, out.frames, emitted_frames, req, out, err)) {
                if (req.stop && req.stop()) {
                    out.finish = "stop";
                    return true;
                }
                return false;
            }
            // Keep a short stride until ~8 frames of audio are buffered, then steady (avoids underrun
            // after a 2-frame first emit while the next 8-frame gap is still ~RTT of generation).
            const int buffered = emitted_frames;
            emit_stride = (buffered < 8 && first_every > 0) ? first_every : steady_every;
            next_emit = (int) out.frames.size() + emit_stride;
        }

        const int32_t tok = (int32_t) sampled.ids[0];
        if (on_device) {
            if (model::Result e = sess.embed_tokens_device(&tok, 1, d_text); !e.ok()) {
                err = e.message;
                return false;
            }
            if (!tower.mix_backbone(d_text, sampled.ids.data(), d_emb, err)) return false;
            if (!decode_row(sess, g, nullptr, d_emb, /*pos=*/req.n_prompt_rows + step, last_logits.data(), nullptr, vocab,
                            err))
                return false;
        } else {
            if (model::Result e = sess.embed_tokens(&tok, 1, text_emb.data()); !e.ok()) {
                err = e.message;
                return false;
            }
            mix_backbone_emb(g, tw, text_emb.data(), sampled, emb.data());
            if (!decode_row(sess, g, emb.data(), nullptr, /*pos=*/req.n_prompt_rows + step, last_logits.data(),
                            last_hidden.data(), vocab, err))
                return false;
        }
    }

    if (out.frames.empty()) {
        err = "voice: no frames generated";
        return false;
    }
    basalt::core::progress_at("speak dac", (int) out.frames.size());
    basalt::core::progress_beat();
    if (async_dac) {
        if (!drain_or_abort(true)) return out.finish == "stop";
        if ((int) out.frames.size() > emitted_frames) {
            if (!enqueue_dac(dac, g, out.frames, emitted_frames, err)) {
                if (req.stop && req.stop()) {
                    out.finish = "stop";
                    return true;
                }
                return false;
            }
        }
        if (!drain_or_abort(true)) return out.finish == "stop";
    } else if (!emit_pcm_sync(dac, g, out.frames, emitted_frames, req, out, err)) {
        if (req.stop && req.stop()) {
            out.finish = "stop";
            return true;
        }
        return false;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
