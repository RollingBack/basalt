// src/models/fishdrama3/adapter.cpp - wraps qwen35moe backbone and owns Drama 3 speech assets.
#include "basalt/models/fishdrama3/adapter.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/models/fishdrama3/dac_cuda.hpp"
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/prompt.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"
#include "basalt/models/fishdrama3/voice.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/options.hpp"
#include "models/qwen35/adapter.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace basalt::models::fishdrama3 {
namespace {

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
        pack_path_ = pack_path;
        ready_ = true;
        return {};
    }

    model::Result speak(model::ModelSession& sess, const SpeakRequest& req, const SpeakEncode& encode_text,
                        const SpeakEmit& emit, const SpeakStop& stop, std::string& finish,
                        int& frames_out) const override {
        frames_out = 0;
        finish.clear();
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_) return {model::Status::Error, "speech assets not loaded (call ensure_speech)"};
        if (req.n_vocab < 1 || req.n_embd < 1)
            return {model::Status::Error, "speak: n_vocab/n_embd required"};
        if (req.max_new_frames < 1 || req.max_new_frames > ModelAdapter::kMaxSpeakFrames)
            return {model::Status::Error, "speak: max_frames must be 1.." +
                                              std::to_string(ModelAdapter::kMaxSpeakFrames)};
        if (!std::isfinite(req.temperature) || req.temperature < 0.0f || req.temperature > 5.0f)
            return {model::Status::Error, "speak: temperature must be in [0, 5]"};
        if (req.top_k < 1 || req.top_k > 4096)
            return {model::Status::Error, "speak: top_k must be in [1, 4096]"};
        if (!std::isfinite(req.top_p) || req.top_p <= 0.0f || req.top_p > 1.0f)
            return {model::Status::Error, "speak: top_p must be in (0, 1]"};

        std::vector<int32_t> ref_codes;
        int ref_T = 0;
        PromptRef pref{};
        PromptRequest preq;
        preq.text = req.text;
        if (req.reference_pcm && req.reference_samples > 0) {
            std::string err;
            std::vector<float> pcm(req.reference_pcm, req.reference_pcm + req.reference_samples);
            // Resample is not implemented; require matching rate.
            if (req.reference_rate != dac_.sample_rate())
                return {model::Status::Error, "speak: reference sample rate must be " +
                                                  std::to_string(dac_.sample_rate())};
            if (req.reference_transcript.empty())
                return {model::Status::Error, "speak: reference_transcript is required with reference audio"};
            basalt::core::progress_at("speak encode", req.reference_samples);
            basalt::core::progress_beat();
            if (!dac_.encode_wav(pcm.data(), (int) pcm.size(), ref_codes, ref_T, err))
                return {model::Status::Error, err};
            basalt::core::progress_at("speak", 0);
            basalt::core::progress_beat();
            pref.transcript = req.reference_transcript;
            pref.codes = ref_codes.data();
            pref.T = ref_T;
            preq.refs = &pref;
            preq.n_refs = 1;
        }

        std::vector<int64_t> frames;
        int rows = 0, cols = 0;
        std::string err;
        EncodeSegment enc = [&](const std::string& segment, std::vector<int32_t>& ids, std::string& e) -> bool {
            return encode_text(segment, ids, e);
        };
        if (!build_voice_frames(geo_, preq, enc, frames, rows, cols, err))
            return {model::Status::Error, err};
        if (req.max_context > 0 && rows + req.max_new_frames > req.max_context)
            return {model::Status::Error, "speak: prompt rows + max_frames (" + std::to_string(rows) + "+" +
                                              std::to_string(req.max_new_frames) + ") exceed context " +
                                              std::to_string(req.max_context)};

        const int capacity = rows + req.max_new_frames + 8;
        if (!tower_.begin(capacity, err)) return {model::Status::Error, err};

        VoiceRequest vr;
        vr.frames = frames.data();
        vr.n_prompt_rows = rows;
        vr.max_new_frames = req.max_new_frames;
        vr.n_vocab = req.n_vocab;
        vr.n_embd = req.n_embd;
        vr.sampling.temperature = req.temperature;
        vr.sampling.top_k = req.top_k;
        vr.sampling.top_p = req.top_p;
        vr.seed = req.seed;
        vr.emit_every_frames = req.emit_every_frames > 0 ? req.emit_every_frames : 0;
        vr.emit_steady_frames = req.emit_steady_frames > 0 ? req.emit_steady_frames : 0;
        vr.emit = emit;
        vr.stop = stop;

        VoiceResult vo;
        if (!generate_voice(sess, tower_, tw_, dac_, vr, vo, err)) return {model::Status::Error, err};
        finish = vo.finish;
        frames_out = (int) vo.frames.size();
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
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    return std::make_unique<Adapter>(qwen35::make_fishdrama3_adapter());
}

}  // namespace basalt::models::fishdrama3
