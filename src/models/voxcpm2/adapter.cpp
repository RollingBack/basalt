// src/models/voxcpm2/adapter.cpp - the VoxCPM2 adapter (speech-only path).
#include "basalt/models/voxcpm2/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/program/qwen_forms.hpp"

#include "models/voxcpm2/runtime.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::voxcpm2 {
namespace {

struct DummySession final : model::ModelSession {
    model::Result decode_window(const model::DecodeRequest&) override {
        return {model::Status::NotImplemented, "voxcpm2: text generation is not supported"};
    }
    model::Result prefill_chunk(const model::PrefillRequest&) override {
        return {model::Status::NotImplemented, "voxcpm2: text generation is not supported"};
    }
    model::Result prepare() override { return {}; }
};

int64_t meta_int(const GgufFile& g, const std::string& key, int64_t fallback) {
    const MetaValue* v = g.get(key);
    return v && v->is_num() ? (int64_t) v->num() : fallback;
}

// The release's tokenizer.json has no pre-tokenizer (the checkpoint loads it with the Llama class); the whole span
// between special tokens is one BPE piece, matching SentencePiece's treatment of the normalized text.
void pretok_voxcpm2(const char* /*text*/, size_t size, std::vector<size_t>& ends) {
    ends.clear();  // the pre-tokenizer contract: built-ins clear first (see pretok_qwen2)
    if (size) ends.push_back(size);
}

class Loaded final : public model::LoadedModel {
public:
    explicit Loaded(model::ModelDesc desc) : desc_(std::move(desc)) {}
    const model::ModelDesc& desc() const override { return desc_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        sessions_ = std::max(req.sessions, 1);
        return {};
    }
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        sessions.clear();
        for (int i = 0; i < sessions_; ++i) sessions.push_back(std::make_unique<DummySession>());
        return {};
    }
private:
    model::ModelDesc desc_;
    int sessions_ = 1;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "voxcpm2"; }

    std::string validate(const GgufFile& g) const override {
        const MetaValue* arch = g.get("general.architecture");
        if (!arch || arch->type != MetaType::STRING || arch->s != "voxcpm2") return "voxcpm2: not a voxcpm2 pack";
        const MetaValue* cfg = g.get("voxcpm2.config");
        if (!cfg || cfg->type != MetaType::STRING) return "voxcpm2: pack has no config";
        return {};
    }

    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.arch = "voxcpm2";
        d.n_layers = meta_int(g, "voxcpm2.block_count", 0);
        d.n_embd = meta_int(g, "voxcpm2.embedding_length", 0);
        d.n_vocab = meta_int(g, "voxcpm2.vocab_size", 0);
        d.context_length = meta_int(g, "voxcpm2.context_length", 0);
        last_desc_ = d;
        return d;
    }

    std::unique_ptr<model::LoadedModel> make_model() const override {
        return std::make_unique<Loaded>(last_desc_);
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"voxcpm2", pretok_voxcpm2, false, true}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    int max_slots() const override { return 16; }
    bool pooled_slots(const program::CommonOptions&) const override { return false; }
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    bool has_speech() const override { return true; }

    model::Result ensure_speech(const std::string& pack_path) const override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ready_ && path_ == pack_path) return {};
        std::string err;
        auto rt = std::make_unique<Runtime>();
        if (!rt->load(pack_path, err)) return {model::Status::Error, err};
        std::string werr;
        rt->warmup(werr);
        rt_ = std::move(rt);
        path_ = pack_path;
        ready_ = true;
        return {};
    }

    model::Result speak_begin(int slot, model::ModelSession&, const SpeakRequest& req,
                              const SpeakEncode& encode_text) const override {
        std::lock_guard<std::mutex> lk(job_mu_);
        if (slot < 0 || slot >= 64) return {model::Status::Error, "voxcpm2: bad speak slot"};
        Job j;
        j.req = req;
        j.encode = encode_text;
        slots_[slot] = std::move(j);
        return {};
    }

    model::Result speak_step(const int* slots, model::ModelSession* const*, int n, const SpeakSlotEmit& emit,
                             const SpeakSlotStop& stop, std::vector<SpeakStepResult>& out) const override {
        if (n <= 0) {
            out.clear();
            return {};
        }
        out.assign((size_t) n, {});
        struct Pending { bool skip = false; Job job; };
        std::vector<Pending> pend((size_t) n);
        for (int i = 0; i < n; ++i) {
            std::lock_guard<std::mutex> lk(job_mu_);
            const auto it = slots_.find(slots[i]);
            if (it == slots_.end() || it->second.done) {
                out[(size_t) i].done = true;
                pend[(size_t) i].skip = true;
                continue;
            }
            pend[(size_t) i].job = it->second;
        }
        Runtime* rt = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            rt = ready_ ? rt_.get() : nullptr;
        }
        // Synthesize slots on worker threads in parallel (Runtime keeps
        // per-thread streams/cuBLAS handles and Buf scratch is stack-local);
        // emit serially after joining so the caller's stdout stays ordered.
        struct Res { bool ok = false; std::string err; SynthOutput so; };
        std::vector<Res> res((size_t) n);
        std::mutex encode_mu;  // the tokenizer behind SpeakEncode is not thread-safe
        auto run_one = [&](int i) {
            if (pend[(size_t) i].skip) return;
            const int slot = slots[i];
            SynthParams sp = make_params(pend[(size_t) i].job.req);
            const auto stop_cb = [&]() { return stop ? stop(slot) : false; };
            if (!rt) {
                res[(size_t) i].err = "voxcpm2: speech assets are not loaded";
                return;
            }
            auto enc = pend[(size_t) i].job.encode;
            auto safe_encode = [&](const std::string& s, std::vector<int32_t>& ids, std::string& e) -> bool {
                std::lock_guard<std::mutex> lk(encode_mu);
                return enc(s, ids, e);
            };
            res[(size_t) i].ok = rt->synthesize(sp, safe_encode, res[(size_t) i].so, stop_cb,
                                                res[(size_t) i].err);
        };
        if (n <= 1) {
            run_one(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t) n);
            for (int i = 0; i < n; ++i) pool.emplace_back(run_one, i);
            for (auto& t : pool) t.join();
        }
        for (int i = 0; i < n; ++i) {
            if (pend[(size_t) i].skip) continue;
            const int slot = slots[i];
            if (!res[(size_t) i].ok) {
                out[(size_t) i].done = true;
                out[(size_t) i].error = res[(size_t) i].err;
                out[(size_t) i].finish = "error";
            } else {
                const SynthOutput& so = res[(size_t) i].so;
                bool stopped = false;
                if (!so.pcm.empty()) {
                    constexpr int kChunk = 4096;
                    for (size_t at = 0; at < so.pcm.size(); at += (size_t) kChunk) {
                        const int cnt = (int) std::min<size_t>((size_t) kChunk, so.pcm.size() - at);
                        if (emit && !emit(slot, so.pcm.data() + at, cnt)) { stopped = true; break; }
                    }
                }
                out[(size_t) i].done = true;
                out[(size_t) i].finish = stopped ? "stop" : "eos";
                out[(size_t) i].frames = so.frames;
            }
            {
                std::lock_guard<std::mutex> lk(job_mu_);
                const auto it = slots_.find(slot);
                if (it != slots_.end()) it->second.done = true;
            }
        }
        return {};
    }

    void speak_close(int slot) const override {
        std::lock_guard<std::mutex> lk(job_mu_);
        slots_.erase(slot);
    }

    int speech_sample_rate() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return (ready_ && rt_) ? rt_->sample_rate() : 48000;
    }
    const char* speech_kind() const override { return "voxcpm2"; }

    model::Result speak(model::ModelSession&, const SpeakRequest& req, const SpeakEncode& encode_text,
                        const SpeakEmit& emit, const SpeakStop& stop, std::string& finish, int& frames_out) const override {
        SynthParams sp = make_params(req);
        SynthOutput so;
        std::string err;
        Runtime* rt = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            rt = ready_ ? rt_.get() : nullptr;
        }
        bool ok;
        if (!rt) {
            err = "voxcpm2: speech assets are not loaded";
            ok = false;
        } else {
            const auto stop_cb = [&]() { return stop ? stop() : false; };
            ok = rt->synthesize(sp, encode_text, so, stop_cb, err);
        }
        if (!ok) return {model::Status::Error, err};
        if (emit) {
            constexpr int kChunk = 4096;
            for (size_t at = 0; at < so.pcm.size(); at += (size_t) kChunk) {
                const int cnt = (int) std::min<size_t>((size_t) kChunk, so.pcm.size() - at);
                if (!emit(so.pcm.data() + at, cnt)) { finish = "stop"; break; }
            }
        }
        if (finish.empty()) finish = "eos";
        frames_out = so.frames;
        return {};
    }

private:
    static SynthParams make_params(const SpeakRequest& req) {
        SynthParams sp;
        sp.text = req.text;
        sp.reference_pcm = req.reference_pcm;
        sp.reference_samples = req.reference_samples;
        sp.reference_rate = req.reference_rate;
        sp.reference_transcript = req.reference_transcript;
        sp.max_new_frames = std::clamp(req.max_new_frames, 1, 2000);
        sp.seed = req.seed;
        return sp;
    }
    struct Job {
        SpeakRequest req;
        SpeakEncode encode;
        bool done = false;
    };
    mutable model::ModelDesc last_desc_;
    mutable std::mutex mu_;
    mutable std::unique_ptr<Runtime> rt_;
    mutable bool ready_ = false;
    mutable std::string path_;
    mutable std::mutex job_mu_;
    mutable std::map<int, Job> slots_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::voxcpm2
