// src/models/fishdrama3/adapter.cpp - wraps qwen35moe backbone and owns Drama 3 speech assets.
#include "basalt/models/fishdrama3/adapter.hpp"

#include "basalt/log.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/fishdrama3/dac_cuda.hpp"
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/prompt.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"
#include "basalt/models/fishdrama3/voice.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/options.hpp"
#include "dense/qwen35/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::models::fishdrama3 {
namespace {
#include "adapter_helpers.inc"


class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(std::unique_ptr<model::ModelAdapter> inner) : inner_(std::move(inner)) {}

    const char* arch() const override { return inner_->arch(); }
    std::string validate(const GgufFile& meta) const override { return inner_->validate(meta); }
    model::ModelDesc describe(const GgufFile& meta) const override { return inner_->describe(meta); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return inner_->make_model(); }
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        return inner_->shipped_profiles(key);
    }
    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc& d) const override {
        return inner_->side_tables(d);
    }
    model::TokenizerSpec tokenizer_spec() const override { return inner_->tokenizer_spec(); }
    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        return inner_->run(o, cards);
    }
    model::KvFormats kv_formats() const override { return inner_->kv_formats(); }
    int planned_spec(const program::CommonOptions& o) const override { return inner_->planned_spec(o); }
    const char* quality_flags() const override { return inner_->quality_flags(); }
    int quality_window() const override { return inner_->quality_window(); }
    int max_slots() const override { return inner_->max_slots(); }
    bool pooled_slots(const program::CommonOptions& o) const override { return inner_->pooled_slots(o); }
    bool reads_beside(const program::CommonOptions& o) const override { return inner_->reads_beside(o); }
    bool blas_own_workspaces() const override { return inner_->blas_own_workspaces(); }
    size_t kernel_stack_limit_bytes() const override { return inner_->kernel_stack_limit_bytes(); }
    program::GpuModes gpu_modes() const override { return inner_->gpu_modes(); }
    model::TokenNames token_names() const override { return inner_->token_names(); }
    PreTokenizer pretokenizer() const override { return inner_->pretokenizer(); }
    std::vector<PreTokenizer> pretokenizers() const override { return inner_->pretokenizers(); }
    program::grammar::ToolForm tool_form() const override { return inner_->tool_form(); }
    program::grammar::ToolForm tool_form(const core::ModelFile& f) const override { return inner_->tool_form(f); }
    program::grammar::ReplyForm reply_form() const override { return inner_->reply_form(); }
    program::grammar::ReplyForm reply_form(const core::ModelFile& f) const override { return inner_->reply_form(f); }
    std::unique_ptr<program::CommonOptions> make_options() const override { return inner_->make_options(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args,
                    program::CommonOptions& o, int& code) const override {
        return inner_->apply_flag(row, value, args, o, code);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override { return inner_->finish_flags(o); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        inner_->plan_memory(ask, out);
        if (!out.reason.empty() || out.cards.empty() || ask.req.paths.empty()) return;
        AudioPack pack;
        std::string err;
        if (!pack.open(ask.req.paths.front(), err)) return;
        const uint64_t tower_b = pack.tower.range.bytes ? pack.tower.range.bytes : pack.tower.range.size();
        const uint64_t codec_b = pack.codec.range.bytes ? pack.codec.range.bytes : pack.codec.range.size();
        // Device holds BF16 tower blob + FP32-folded codec (~2× section) and scratch; count sections + codec fold.
        out.cards[0].weights += tower_b + codec_b + codec_b;
        if (out.cards[0].reserve < ((uint64_t) models::kFishdrama3Reserve.mib << 20))
            out.cards[0].reserve = (uint64_t) models::kFishdrama3Reserve.mib << 20;
    }

    bool has_speech() const override { return true; }

    model::Result ensure_speech(const std::string& pack_path) const override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ready_ && pack_path_ == pack_path) return {};
        AudioPack pack;
        std::string err;
        if (!pack.open(pack_path, err)) return {model::Status::Error, err};
        if (!pack.check_tower_layout(err)) return {model::Status::Error, err};
        TowerWeights tw;
        if (!tw.load(pack, err)) return {model::Status::Error, err};
        if (!dac_.load(pack, err)) return {model::Status::Error, err};
        geo_ = pack.geo;
        tw_ = std::move(tw);
        if (!tower_.load(tw_, err)) return {model::Status::Error, err};
        slots_.clear();
        pack_path_ = pack_path;
        ready_ = true;
        return {};
    }

    model::Result speak(model::ModelSession& sess, const SpeakRequest& req, const SpeakEncode& encode_text,
                        const SpeakEmit& emit, const SpeakStop& stop, std::string& finish,
                        int& frames_out) const override {
        // Older single-request entry point: runs slot 0 through the same chunked slot machinery.
        SpeakSlotEmit semit = [&](int, const float* pcm, int n) { return !emit || emit(pcm, n); };
        SpeakSlotStop sstop = [&](int) { return stop && stop(); };
        if (const model::Result r = speak_begin(0, sess, req, encode_text); !r.ok()) return r;
        const int slot_ids[1] = {0};
        model::ModelSession* ss[1] = {&sess};
        SpeakStepResult out;
        for (int guard = 0; guard < 1000000; ++guard) {
            std::vector<SpeakStepResult> o;
            if (const model::Result r = speak_step(slot_ids, ss, 1, semit, sstop, o); !r.ok()) {
                speak_close(0);
                return r;
            }
            out = o[0];
            if (out.done) break;
        }
        speak_close(0);
        finish = out.finish;
        frames_out = out.frames;
        if (!out.error.empty()) return {model::Status::Error, out.error};
        return {};
    }

    void speak_close(int slot) const override {
        if (slot < 0 || (size_t) slot >= slots_.size() || !slots_[(size_t) slot]) return;
        slots_[(size_t) slot]->active = false;
        slots_[(size_t) slot]->done = true;
    }

    model::Result speak_begin(int slot, model::ModelSession& sess, const SpeakRequest& req,
                              const SpeakEncode& encode_text) const override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_) return {model::Status::Error, "speech assets not loaded (call ensure_speech)"};
        if (slot < 0) return {model::Status::Error, "speak: bad slot"};
        if ((size_t) slot >= slots_.size()) slots_.resize((size_t) slot + 1);
        if (!slots_[(size_t) slot]) {
            auto t = tower_.clone();
            auto d = dac_.clone();
            if (!t || !d) return {model::Status::Error, "speech assets: cannot make a slot state"};
            auto st = std::make_unique<SpeakSlot>();
            st->tower = std::move(t);
            st->dac = std::move(d);
            slots_[(size_t) slot] = std::move(st);
        }
        SpeakSlot& s = *slots_[(size_t) slot];
        s.active = false;
        s.done = false;
        s.stop_flag = false;
        s.finish.clear();
        s.error.clear();
        s.cfg = req;
        s.cfg.reference_pcm = nullptr;   // copied/encoded below
        s.cfg.reference_samples = 0;
        s.encode = encode_text;
        if (req.n_vocab < 1 || req.n_embd < 1)
            return {model::Status::Error, "speak: n_vocab/n_embd required"};
        if (req.max_new_frames < 1 || req.max_new_frames > model::ModelAdapter::kMaxSpeakFrames)
            return {model::Status::Error, "speak: max_frames must be 1.." + std::to_string(model::ModelAdapter::kMaxSpeakFrames)};
        if (!std::isfinite(req.temperature) || req.temperature < 0.0f || req.temperature > 5.0f)
            return {model::Status::Error, "speak: temperature must be in [0, 5]"};
        if (req.top_k < 1 || req.top_k > 4096)
            return {model::Status::Error, "speak: top_k must be in [1, 4096]"};
        if (!std::isfinite(req.top_p) || req.top_p <= 0.0f || req.top_p > 1.0f)
            return {model::Status::Error, "speak: top_p must be in (0, 1]"};
        s.n_vocab = req.n_vocab;
        s.n_embd = req.n_embd;
        s.max_context = req.max_context;
        s.max_new = req.max_new_frames;
        s.first_every = req.emit_every_frames > 0 ? req.emit_every_frames : 0;
        s.steady_every = s.first_every > 0 ? (req.emit_steady_frames > 0 ? req.emit_steady_frames : req.emit_every_frames) : 0;
        s.sampling.temperature = req.temperature;
        s.sampling.top_k = req.top_k;
        s.sampling.top_p = req.top_p;
        s.any_length = false;
        s.chunks = split_drama3_text(req.text);
        if (s.chunks.empty()) return {model::Status::Error, "text: text must not be empty"};
        std::string err;
        for (const std::string& c : s.chunks)
            if (!validate_drama3_text(c, "text", err)) return {model::Status::Error, err};
        s.has_ref = false;
        s.ref_codes.clear();
        s.ref_T = 0;
        if (req.reference_pcm && req.reference_samples > 0) {
            if (req.reference_rate != s.dac->sample_rate())
                return {model::Status::Error, "speak: reference sample rate must be " + std::to_string(s.dac->sample_rate())};
            if (req.reference_transcript.empty())
                return {model::Status::Error, "speak: reference_transcript is required with reference audio"};
            std::vector<float> pcm(req.reference_pcm, req.reference_pcm + req.reference_samples);
            if (!s.dac->encode_wav(pcm.data(), (int) pcm.size(), s.ref_codes, s.ref_T, err))
                return {model::Status::Error, err};
            s.ref_transcript = req.reference_transcript;
            s.has_ref = true;
        }
        if (!s.dac->begin_stream(err)) return {model::Status::Error, err};
        s.history = Drama3History();
        s.chunk_idx = 0;
        s.frames_total = 0;
        s.tower->set_seed(req.seed);
        if (!start_chunk(s, sess, geo_, tw_, err)) return {model::Status::Error, err};
        s.active = true;
        return {};
    }

    model::Result speak_step(const int* slot_ids, model::ModelSession* const* sessions, int n,
                             const SpeakSlotEmit& emit, const SpeakSlotStop& stop,
                             std::vector<SpeakStepResult>& out) const override {
        if (n <= 0) {
            out.clear();
            return {};
        }
        out.assign((size_t) n, {});
        {
            const auto now = std::chrono::steady_clock::now();
            if (g_speed.last_exit.time_since_epoch().count() != 0) {
                const double g = std::chrono::duration<double, std::milli>(now - g_speed.last_exit).count();
                if (g < 1000.0) g_speed.gap += g;
            }
        }
        RoundStamp round_stamp;
        ++g_speed.rounds;
        if (g_speed.rounds > 1 && (g_speed.rounds % 40) == 1) {
            basalt::log::info("basalt fishdrama3",
                              "speak timing: rounds=%ld frames=%ld frames/round=%.2f per-round-ms: tower=%.2f mix=%.2f back=%.2f head=%.2f flush=%.2f prefill=%.2f dac=%.2f gap=%.2f",
                              g_speed.rounds, g_speed.frames, g_speed.frames / 40.0,
                              g_speed.tower / 40.0, g_speed.mix / 40.0, g_speed.back / 40.0, g_speed.head / 40.0,
                              g_speed.flush / 40.0, g_speed.prefill / 40.0, g_speed.dac / 40.0, g_speed.gap / 40.0);
            g_speed.tower = g_speed.mix = g_speed.back = g_speed.head = g_speed.flush = g_speed.prefill = g_speed.dac = g_speed.gap = 0;
            g_speed.frames = 0;
        }
        struct Item {
            int pos;
            SpeakSlot* s;
            model::ModelSession* sess;
            bool decoded = false;
            bool failed = false;
        };
        std::vector<Item> items;
        items.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            const int sid = slot_ids[i];
            if (sid < 0 || (size_t) sid >= slots_.size() || !slots_[(size_t) sid] || !slots_[(size_t) sid]->active) {
                out[(size_t) i].done = true;
                out[(size_t) i].finish = "stop";
                continue;
            }
            items.push_back({i, slots_[(size_t) sid].get(), sessions[i]});
        }
        auto finish_chunk_or_request = [&](Item& it, bool stop_now, bool eos, bool length, const SpeakSlotEmit& em) {
            SpeakSlot& s = *it.s;
            const int sid = slot_ids[it.pos];
            bool aborted = false;
            std::string err;
            const bool async = s.dac->ok() && s.first_every > 0;
            basalt::core::progress_at("speak dac", (int) s.frames.size());
            basalt::core::progress_beat();
            {
                AddMs tm(&g_speed.flush);
                if (!flush_chunk(s, geo_, sid, em, async, aborted, err)) {
                    s.finish = "error";
                    s.error = err;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                    return;
                }
            }
            if (aborted) stop_now = true;
            if (length) s.any_length = true;
            if (!s.frames.empty()) {
                const int T = (int) s.frames.size();
                const int nc = geo_.num_codebooks;
                std::vector<int32_t> codes((size_t) nc * (size_t) T);
                for (int t = 0; t < T; ++t)
                    for (int c = 0; c < nc; ++c)
                        codes[(size_t) c * (size_t) T + (size_t) t] = (int32_t) s.frames[(size_t) t].ids[(size_t) (1 + c)];
                s.history.push(s.chunks[s.chunk_idx], std::move(codes), T);
            }
            const bool more = !stop_now && s.chunk_idx + 1 < s.chunks.size();
            if (more) {
                s.chunk_idx++;
                std::string err2;
                if (!start_chunk(s, *it.sess, geo_, tw_, err2)) {
                    s.finish = "error";
                    s.error = err2;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                }
                return;
            }
            (void) more;
            s.finish = stop_now ? "stop" : (s.any_length ? "length" : (eos ? "eos" : "length"));
            s.active = false;
            s.done = true;
            out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
        };

        // Phase A: sample frames for slots ready to sample. Device towers run all Sample slots as one
        // batched tower pass (one n-token GEMM per layer, weights read once); the host fallback keeps
        // the per-slot launch/collect split.
        std::vector<Item*> sample_items, cpu_sample_items;
        std::vector<TowerBatchItem> batch_items;
        sample_items.reserve(items.size());
        for (Item& it : items) {
            SpeakSlot& s = *it.s;
            if (s.phase != SpeakSlot::Phase::Sample) continue;
            const int sid = slot_ids[it.pos];
            bool aborted = false;
            std::string err;
            if (!s.dac->ok() || !poll_and_deliver(s, sid, emit, false, aborted, err)) {
                s.finish = "error";
                s.error = err.empty() ? "speak: DAC poll failed" : err;
                s.active = false;
                s.done = true;
                out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                continue;
            }
            if (aborted || (stop && stop(sid))) {
                finish_chunk_or_request(it, true, false, false, emit);
                continue;
            }
            basalt::core::progress_at("speak", s.step);
            basalt::core::progress_beat();
            const int position = s.rows - 1 + s.step;
            const float* hid = s.tower->ok() ? it.sess->captured_hidden_device(-1) : s.last_hidden.data();
            if (!hid) {
                s.finish = "error";
                s.error = "speak: missing captured hidden";
                s.active = false;
                s.done = true;
                out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                continue;
            }
            if (s.tower->ok()) {
                TowerBatchItem bi;
                bi.tower = s.tower.get();
                bi.logits = s.last_logits.data();
                bi.vocab = s.n_vocab;
                bi.hidden_d = hid;
                bi.position = position;
                bi.prev = &s.prev;
                bi.sampling = &s.sampling;
                bi.history = s.hist_main.data();
                bi.n_history = (int) s.hist_main.size();
                batch_items.push_back(bi);
                sample_items.push_back(&it);
            } else {
                bool launched;
                {
                    AddMs tm(&g_speed.tower);
                    launched = s.tower->decode_step_launch(s.last_logits.data(), s.n_vocab, hid, position, s.prev,
                                                           s.sampling, s.hist_main.data(), (int) s.hist_main.size(), err);
                }
                if (!launched) {
                    s.finish = "error";
                    s.error = err;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                    continue;
                }
                cpu_sample_items.push_back(&it);
            }
        }
        std::vector<std::pair<Item*, Frame>> collected;
        collected.reserve(sample_items.size() + cpu_sample_items.size());
        if (!sample_items.empty()) {
            std::vector<TowerCuda*> tws;
            tws.reserve(sample_items.size());
            for (Item* itp : sample_items) tws.push_back(itp->s->tower.get());
            std::string err;
            bool batch_ok;
            {
                AddMs tm(&g_speed.tower);
                batch_ok = (int) sample_items.size() <= TowerCuda::kMaxBatch &&
                           TowerCuda::decode_batch_launch(batch_items.data(), (int) batch_items.size(), err);
                if (!batch_ok && err.empty()) err = "speak: more tower slots than the batch limit";
                std::vector<Frame> frames(tws.size());
                if (batch_ok) {
                    batch_ok = TowerCuda::decode_batch_collect(tws.data(), (int) tws.size(), frames.data(), err);
                    if (batch_ok)
                        for (size_t i = 0; i < tws.size(); ++i)
                            collected.push_back({sample_items[i], std::move(frames[i])});
                }
            }
            if (!batch_ok) {
                for (Item* itp : sample_items) {
                    SpeakSlot& s = *itp->s;
                    s.finish = "error";
                    s.error = err.empty() ? "speak: tower batch decode failed" : err;
                    s.active = false;
                    s.done = true;
                    out[(size_t) itp->pos] = {true, s.finish, s.error, s.frames_total};
                }
            }
        }
        for (Item* itp : cpu_sample_items) {
            SpeakSlot& s = *itp->s;
            Frame sampled;
            std::string err;
            bool decoded_ok;
            {
                AddMs tm(&g_speed.tower);
                decoded_ok = s.tower->decode_step_collect(sampled, err);
            }
            if (!decoded_ok) {
                s.finish = "error";
                s.error = err;
                s.active = false;
                s.done = true;
                out[(size_t) itp->pos] = {true, s.finish, s.error, s.frames_total};
                continue;
            }
            collected.push_back({itp, std::move(sampled)});
        }
        for (auto& kv : collected) {
            Item& it = *kv.first;
            SpeakSlot& s = *it.s;
            const int sid = slot_ids[it.pos];
            bool aborted = false;
            std::string err;
            Frame sampled = std::move(kv.second);
            if (sampled.ids[0] == geo_.eos_token) {
                finish_chunk_or_request(it, false, true, false, emit);
                continue;
            }
            s.frames.push_back(sampled);
            s.hist_main.push_back(sampled.ids[0]);
            s.step++;
            s.frames_total++;
            ++g_speed.frames;
            const bool async = s.dac->ok() && s.first_every > 0;
            if (s.first_every > 0 && (int) s.frames.size() >= s.next_emit) {
                AddMs tm(&g_speed.dac);
                basalt::core::progress_at("speak dac", (int) s.frames.size());
                basalt::core::progress_beat();
                const bool first_pcm = s.emitted_frames == 0;
                std::string derr;
                if (async) {
                    if (!poll_and_deliver(s, sid, emit, true, aborted, derr) ||
                        !enqueue_async(s, geo_, s.emitted_frames, (int) s.frames.size() - s.emitted_frames, derr)) {
                        s.finish = "error";
                        s.error = derr;
                        s.active = false;
                        s.done = true;
                        out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                        continue;
                    }
                    s.emitted_frames = (int) s.frames.size();
                    if (first_pcm && !poll_and_deliver(s, sid, emit, true, aborted, derr)) {
                        s.finish = "error";
                        s.error = derr;
                        s.active = false;
                        s.done = true;
                        out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                        continue;
                    }
                } else {
                    constexpr int kMaxPush = 8;
                    while ((int) s.frames.size() > s.emitted_frames) {
                        const int cnt = std::min(kMaxPush, (int) s.frames.size() - s.emitted_frames);
                        if (!push_sync(s, geo_, s.emitted_frames, cnt, sid, emit, aborted, derr)) {
                            s.finish = "error";
                            s.error = derr;
                            s.active = false;
                            s.done = true;
                            out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                            break;
                        }
                        s.emitted_frames += cnt;
                        if (aborted) break;
                    }
                    if (s.done) continue;
                }
                if (aborted) {
                    finish_chunk_or_request(it, true, false, false, emit);
                    continue;
                }
                const int buffered = s.emitted_frames;
                s.emit_stride = (buffered < 8 && s.first_every > 0) ? s.first_every : s.steady_every;
                s.next_emit = (int) s.frames.size() + s.emit_stride;
            }
            if (s.step >= s.budget) {
                finish_chunk_or_request(it, false, false, true, emit);
                continue;
            }
            // Prepare the next backbone row from this sampled frame.
            {
            AddMs tm(&g_speed.mix);
            const int64_t* ids = sampled.ids.data();
            int32_t tok = (int32_t) ids[0];
            if (s.tower->ok()) {
                if (!ensure_device_rows(s, kernels::kDecMaxT, err)) {
                    s.finish = "error";
                    s.error = err;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                    continue;
                }
                if (model::Result e = it.sess->embed_tokens_device(&tok, 1, s.d_text); !e.ok()) {
                    s.finish = "error";
                    s.error = e.message;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                    continue;
                }
                if (!s.tower->mix_backbone(s.d_text, ids, s.d_emb, err)) {
                    s.finish = "error";
                    s.error = err;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                    continue;
                }
            } else {
                std::vector<float> text_emb((size_t) s.n_embd);
                if (model::Result e = it.sess->embed_tokens(&tok, 1, text_emb.data()); !e.ok()) {
                    s.finish = "error";
                    s.error = e.message;
                    s.active = false;
                    s.done = true;
                    out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                    continue;
                }
                mix_backbone_emb(geo_, tw_, text_emb.data(), ids, s.emb.data());
            }
            s.prev = sampled;
            s.gen_decode = true;
            s.decode_pos = s.rows + s.step - 1;
            s.phase = SpeakSlot::Phase::Decode;
            }
        }

        // Phase B: one batched backbone window for all slots that decoded their next row.
        std::vector<Item*> decode_items;
        for (Item& it : items) {
            if (out[(size_t) it.pos].done) continue;
            if (it.s->phase == SpeakSlot::Phase::Decode) decode_items.push_back(&it);
        }
        if (!decode_items.empty()) {
            std::vector<model::ModelSession*> ses;
            std::vector<model::DecodeRequest> reqs((size_t) decode_items.size());
            ses.reserve(decode_items.size());
            const int cap = decode_items[0]->sess->batch_rows();
            int used = 0;
            for (Item* itp : decode_items)
                if (itp->s->gen_decode) ++used;
            int prefill_left = 0;
            for (Item* itp : decode_items)
                if (!itp->s->gen_decode) ++prefill_left;
            for (size_t k = 0; k < decode_items.size(); ++k) {
                Item& it = *decode_items[k];
                SpeakSlot& s = *it.s;
                ses.push_back(it.sess);
                std::string err;
                if (s.gen_decode) {
                    s.win_T = 1;
                    s.win_tok.assign(1, 0);
                } else {
                    const int remain = s.rows - s.prefill_row;
                    int share = std::max(1, (cap - used) / std::max(1, prefill_left));
                    int T = std::min({remain, kernels::kDecMaxT, share, kPrefillSlice});
                    if (T < 1) T = 1;
                    if (!fill_prompt_window(s, *it.sess, geo_, tw_, s.prefill_row, T, err)) {
                        s.finish = "error";
                        s.error = err;
                        s.active = false;
                        s.done = true;
                        out[(size_t) it.pos] = {true, s.finish, s.error, s.frames_total};
                        s.win_T = 0;
                        --prefill_left;
                    } else {
                        used += T;
                        --prefill_left;
                    }
                }
            }
            bool any_live = false;
            for (size_t k = 0; k < decode_items.size(); ++k) {
                Item& it = *decode_items[k];
                SpeakSlot& s = *it.s;
                if (s.win_T < 1 || out[(size_t) it.pos].done) continue;
                any_live = true;
                model::DecodeRequest& r = reqs[k];
                r.n_tokens = s.win_T;
                r.pos = s.decode_pos;
                r.tokens = s.win_tok.data();
                if (s.tower->ok()) r.embeddings_device = s.d_emb;
                else r.embeddings = s.gen_decode ? s.emb.data() : s.win_emb.data();
                const bool last_prompt = !s.gen_decode && s.prefill_row + s.win_T >= s.rows;
                r.skip_head = true;
                if (!s.tower->ok()) {
                    r.hidden = s.last_hidden.data();
                    if (!s.gen_decode) r.hidden_rows = s.win_hid.data();
                }
                (void) last_prompt;
            }
            if (any_live) {
                // Drop failed slots from the batch so one bad embed does not kill the others.
                std::vector<model::ModelSession*> live_ses;
                std::vector<model::DecodeRequest> live_req;
                std::vector<Item*> live_it;
                for (size_t k = 0; k < decode_items.size(); ++k) {
                    if (decode_items[k]->s->win_T < 1 || out[(size_t) decode_items[k]->pos].done) continue;
                    live_ses.push_back(ses[k]);
                    live_req.push_back(reqs[k]);
                    live_it.push_back(decode_items[k]);
                }
                model::Result br;
                {
                    AddMs tm(&g_speed.back);
                    br = live_ses[0]->decode_batch(live_ses.data(), live_req.data(), (int) live_ses.size());
                }
                if (!br.ok()) {
                    for (Item* it : live_it) {
                        SpeakSlot& s = *it->s;
                        s.finish = "error";
                        s.error = br.message;
                        s.active = false;
                        s.done = true;
                        out[(size_t) it->pos] = {true, s.finish, s.error, s.frames_total};
                    }
                    return {};
                }
                // Every device-tower prompt row this round goes through one batched prefill call.
                struct PrefillRow {
                    Item* it = nullptr;
                    int t = 0;
                    int i = 0;
                    Frame pf, nf;
                };
                std::vector<PrefillRow> pre_rows;
                std::vector<Item*> pre_slots;
                for (Item* it : live_it) {
                    SpeakSlot& s = *it->s;
                    if (s.gen_decode || !s.tower->ok()) continue;
                    bool bad = false;
                    const int T = s.win_T;
                    for (int t = 0; t < T; ++t) {
                        const int i = s.prefill_row + t;
                        if (i >= s.rows - 1) continue;
                        if (!it->sess->captured_hidden_device(t)) {
                            s.finish = "error";
                            s.error = "speak: missing captured hidden";
                            s.active = false;
                            s.done = true;
                            out[(size_t) it->pos] = {true, s.finish, s.error, s.frames_total};
                            bad = true;
                            break;
                        }
                        PrefillRow pr;
                        pr.it = it;
                        pr.t = t;
                        pr.i = i;
                        pr.pf = prompt_frame(s, i);
                        pr.nf = prompt_frame(s, i + 1);
                        pre_rows.push_back(std::move(pr));
                    }
                    if (!bad) pre_slots.push_back(it);
                }
                if (!pre_rows.empty()) {
                    std::vector<TowerPrefillItem> pitems;
                    pitems.reserve(pre_rows.size());
                    for (const PrefillRow& pr : pre_rows) {
                        TowerPrefillItem pi;
                        pi.tower = pr.it->s->tower.get();
                        pi.hidden_d = pr.it->sess->captured_hidden_device(pr.t);
                        pi.position = pr.i;
                        pi.prev = &pr.pf;
                        pi.next = &pr.nf;
                        pitems.push_back(pi);
                    }
                    std::string perr;
                    bool pok;
                    {
                        AddMs tm(&g_speed.prefill);
                        pok = TowerCuda::prefill_batch(pitems.data(), (int) pitems.size(), perr);
                    }
                    if (!pok) {
                        for (Item* it : pre_slots) {
                            SpeakSlot& s = *it->s;
                            s.finish = "error";
                            s.error = perr;
                            s.active = false;
                            s.done = true;
                            out[(size_t) it->pos] = {true, s.finish, s.error, s.frames_total};
                        }
                    }
                }
                for (Item* it : live_it) {
                    SpeakSlot& s = *it->s;
                    std::string err;
                    if (!s.gen_decode) {
                        const int T = s.win_T;
                        if (s.tower->ok()) {
                            if (out[(size_t) it->pos].done) continue;
                        } else {
                            bool failed = false;
                            AddMs tm(&g_speed.prefill);
                            for (int t = 0; t < T; ++t) {
                                const int i = s.prefill_row + t;
                                if (i < s.rows - 1) {
                                    Frame pf = prompt_frame(s, i);
                                    Frame nf = prompt_frame(s, i + 1);
                                    const float* hid = s.win_hid.data() + (size_t) t * (size_t) s.n_embd;
                                    if (!s.tower->prefill_row(hid, i, pf, nf, err)) {
                                        s.finish = "error";
                                        s.error = err;
                                        s.active = false;
                                        s.done = true;
                                        out[(size_t) it->pos] = {true, s.finish, s.error, s.frames_total};
                                        failed = true;
                                        break;
                                    }
                                }
                            }
                            if (failed) continue;
                        }
                        s.prefill_row += T;
                        s.decode_pos = s.prefill_row;
                        if (s.prefill_row >= s.rows) {
                            s.prev = prompt_frame(s, s.rows - 1);
                            if (!s.tower->ok())
                                std::memcpy(s.last_hidden.data(),
                                            s.win_hid.data() + (size_t) (T - 1) * (size_t) s.n_embd,
                                            (size_t) s.n_embd * sizeof(float));
                            bool lg_ok;
                            { AddMs tm(&g_speed.head);
                              lg_ok = speak_logits(*it->sess, geo_, s.tower->ok() ? nullptr : s.last_hidden.data(),
                                                   s.last_logits.data(), s.n_vocab, err); }
                            if (!lg_ok) {
                                s.finish = "error";
                                s.error = err;
                                s.active = false;
                                s.done = true;
                                out[(size_t) it->pos] = {true, s.finish, s.error, s.frames_total};
                                continue;
                            }
                            s.phase = SpeakSlot::Phase::Sample;
                        } else {
                            s.phase = SpeakSlot::Phase::Decode;
                        }
                        s.gen_decode = false;
                    } else {
                        bool lg_ok;
                        { AddMs tm(&g_speed.head);
                          lg_ok = speak_logits(*it->sess, geo_, s.tower->ok() ? nullptr : s.last_hidden.data(),
                                               s.last_logits.data(), s.n_vocab, err); }
                        if (!lg_ok) {
                            s.finish = "error";
                            s.error = err;
                            s.active = false;
                            s.done = true;
                            out[(size_t) it->pos] = {true, s.finish, s.error, s.frames_total};
                            continue;
                        }
                        s.phase = SpeakSlot::Phase::Sample;
                        s.gen_decode = false;
                    }
                }
            }
        }
        return {};
    }

private:
    std::unique_ptr<model::ModelAdapter> inner_;
    mutable std::mutex mu_;
    mutable bool ready_ = false;
    mutable std::string pack_path_;
    mutable AudioGeometry geo_;
    mutable TowerWeights tw_;
    mutable TowerCuda tower_;
    mutable DacCuda dac_;
    mutable std::vector<std::unique_ptr<SpeakSlot>> slots_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    return std::make_unique<Adapter>(qwen35::make_family_adapter(true, "fishdrama3"));
}

}  // namespace basalt::models::fishdrama3
