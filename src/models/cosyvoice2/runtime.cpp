// src/models/cosyvoice2/runtime.cpp - CosyVoice2 synthesis pipeline: prompt frontend (resample, Kaldi fbank,
// CAM++, whisper mel, SANM, matcha mel) -> Qwen2 speech-token decode -> conditional flow -> HiFT waveform.
#include "runtime.hpp"

#include "model.hpp"
#include "host.cuh"

#include "basalt/platform/cublas_library.hpp"

#include <cuda_runtime.h>

namespace basalt::models::cosyvoice2 {

struct Runtime::Impl {
    Model model;
    bool cuda_available = false;
};

Runtime::Runtime() : impl_(new Impl) {}
Runtime::~Runtime() = default;

bool Runtime::load(const std::string& pack_path, std::string& err) {
    impl_->cuda_available = false;
    loaded_ = impl_->model.load(pack_path, err);
    return loaded_;
}

bool Runtime::warmup(std::string& err) {
    if (!loaded_) { err = "cosyvoice2: runtime not loaded"; return false; }
    impl_->cuda_available = false;
    int device_count = 0;
    const cudaError_t e = cudaGetDeviceCount(&device_count);
    if (e != cudaSuccess || device_count == 0) {
        err = e == cudaSuccess ? "cosyvoice2: no CUDA device"
                                : std::string("cosyvoice2: CUDA probe failed: ") + cudaGetErrorString(e);
        return true;
    }
    const cudaError_t init = cudaFree(nullptr);
    if (init != cudaSuccess) {
        err = std::string("cosyvoice2: CUDA initialization failed: ") + cudaGetErrorString(init);
        return true;
    }
    const basalt::platform::CublasLibrary& cublas = basalt::platform::cublas_library();
    if (!cublas.loaded) {
        err = basalt::platform::cublas_missing_line(cublas);
        return true;
    }
    err.clear();
    impl_->cuda_available = true;
    return true;
}

bool Runtime::cuda_available() const {
    return loaded_ && impl_->cuda_available;
}

int Runtime::speaker_index(const std::string& name) const {
    if (!loaded_) return -1;
    for (const auto& spk : impl_->model.pack.speakers)
        if (spk.name == name) return spk.index;
    return -1;
}

bool Runtime::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                         std::string& err) {
    if (!loaded_) { err = "cosyvoice2: runtime not loaded"; return false; }
    Model& m = impl_->model;

    std::vector<int32_t> text_tokens, prompt_tokens;
    if (!encode(p.text, text_tokens, err)) return false;
    if (!encode(p.prompt_text, prompt_tokens, err)) return false;
    if (text_tokens.empty()) { err = "cosyvoice2: empty text"; return false; }

    std::vector<float> spk192(192, 0.f), prompt_feat;
    std::vector<int32_t> prompt_speech;
    int M1 = 0;
    if (p.speaker >= 0) {
        // preset speaker from spk2info: spk.<i>.<frontendZeroShotKey>
        const std::string base = "spk." + std::to_string(p.speaker) + ".";
        const float* emb = m.w(base + "llm_embedding");
        const int32_t* ptok = m.wi(base + "llm_prompt_speech_token");
        const float* feat = m.w(base + "prompt_speech_feat");
        const int32_t* ptext = m.wi(base + "prompt_text");
        if (!emb || !ptok || !feat) { err = "cosyvoice2: bad speaker index " + std::to_string(p.speaker); return false; }
        const auto es = m.shape(base + "llm_embedding");
        const auto ts = m.shape(base + "llm_prompt_speech_token");
        const auto fs = m.shape(base + "prompt_speech_feat");
        const auto ps = m.shape(base + "prompt_text");
        spk192.assign(emb, emb + 192);
        prompt_speech.assign(ptok, ptok + ts[1]);
        M1 = (int) fs[1];
        prompt_feat.assign(feat, feat + (size_t) M1 * 80);
        if (ptext && ps.size() == 2) prompt_tokens.assign(ptext, ptext + ps[1]);
    } else {
        if (!p.prompt_pcm || p.prompt_samples <= 0) {
            err = "cosyvoice2: prompt audio is required for zero-shot synthesis";
            return false;
        }
        std::vector<float> pcm16 = resample_audio(p.prompt_pcm, p.prompt_samples, p.prompt_rate, 16000);
        std::vector<float> pcm24 = resample_audio(p.prompt_pcm, p.prompt_samples, p.prompt_rate, 24000);
        if (pcm16.empty() || pcm24.empty()) { err = "cosyvoice2: prompt resampling failed"; return false; }

        std::vector<float> fbank;
        int n_frames = 0;
        kaldi_fbank(pcm16, fbank, n_frames);
        if (!campp_forward(m, fbank.data(), n_frames, spk192, err)) return false;

        const float* whisper_table = m.w("bake.whisper_mel");
        const float* matcha_table = m.w("bake.matcha_mel");
        if (!whisper_table || !matcha_table) { err = "cosyvoice2: pack is missing the baked mel tables"; return false; }
        std::vector<float> wh;
        int T = 0;
        whisper_log_mel(pcm16.data(), (int) pcm16.size(), whisper_table, wh, T);
        if (p.debug_capture) out.whisper_mel = wh;
        if (!sanm_forward(m, wh.data(), T, prompt_speech, err)) return false;

        std::vector<float> mf;
        int Tm = 0;
        matcha_mel80(pcm24.data(), (int) pcm24.size(), matcha_table, mf, Tm);
        prompt_feat = std::move(mf);
        M1 = Tm;
    }
    if (p.debug_capture) {
        out.spk_embedding = spk192;
        out.prompt_feat = prompt_feat;
    }

    CudaRng rng;
    rng.seed = p.seed ? p.seed : 1986;
    rng.draw = 0;
    LlmResult llm;
    const int max_tokens = p.max_new_tokens > 0 ? p.max_new_tokens : 20 * (int) text_tokens.size();
    if (!llm_decode(m, text_tokens, prompt_tokens, prompt_speech, max_tokens, rng, llm, err)) return false;
    if (stop && stop()) { err = "cosyvoice2: synthesis stopped"; return false; }
    if (p.debug_capture) out.llm_hidden = llm.hidden;

    FlowResult flow;
    if (!flow_forward(m, spk192.data(), prompt_speech.data(), (int) prompt_speech.size(), llm.tokens.data(),
                      (int) llm.tokens.size(), prompt_feat.data(), M1, flow, err)) return false;

    HiftResult hift;
    if (!hift_forward(m, flow.mel.data(), (int) flow.mel.size() / 80, rng, hift, err)) return false;

    out.speech_tokens = llm.tokens;
    out.mel = flow.mel;
    out.mel_frames = (int) flow.mel.size() / 80;
    out.pcm = hift.audio;
    if (p.debug_capture) {
        out.flow_mel = flow.mel;
        out.hift_audio = hift.audio;
    }
    return true;
}

bool Runtime::synthesize_cuda(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                              std::string& err) {
    if (!loaded_) { err = "cosyvoice2: runtime not loaded"; return false; }
    Model& m = impl_->model;

    std::vector<int32_t> text_tokens, prompt_tokens;
    if (!encode(p.text, text_tokens, err)) return false;
    if (!encode(p.prompt_text, prompt_tokens, err)) return false;
    if (text_tokens.empty()) { err = "cosyvoice2: empty text"; return false; }

    std::vector<float> spk192(192, 0.f), prompt_feat;
    std::vector<int32_t> prompt_speech;
    int M1 = 0;
    if (p.speaker >= 0) {
        const std::string base = "spk." + std::to_string(p.speaker) + ".";
        const float* emb = m.w(base + "llm_embedding");
        const int32_t* ptok = m.wi(base + "llm_prompt_speech_token");
        const float* feat = m.w(base + "prompt_speech_feat");
        const int32_t* ptext = m.wi(base + "prompt_text");
        if (!emb || !ptok || !feat) { err = "cosyvoice2: bad speaker index " + std::to_string(p.speaker); return false; }
        const auto ts = m.shape(base + "llm_prompt_speech_token");
        const auto fs = m.shape(base + "prompt_speech_feat");
        const auto ps = m.shape(base + "prompt_text");
        spk192.assign(emb, emb + 192);
        prompt_speech.assign(ptok, ptok + ts[1]);
        M1 = (int) fs[1];
        prompt_feat.assign(feat, feat + (size_t) M1 * 80);
        if (ptext && ps.size() == 2) prompt_tokens.assign(ptext, ptext + ps[1]);
    } else {
        if (!p.prompt_pcm || p.prompt_samples <= 0) {
            err = "cosyvoice2: prompt audio is required for zero-shot synthesis";
            return false;
        }
        std::vector<float> pcm16 = resample_audio(p.prompt_pcm, p.prompt_samples, p.prompt_rate, 16000);
        std::vector<float> pcm24 = resample_audio(p.prompt_pcm, p.prompt_samples, p.prompt_rate, 24000);
        if (pcm16.empty() || pcm24.empty()) { err = "cosyvoice2: prompt resampling failed"; return false; }

        std::vector<float> fbank;
        int n_frames = 0;
        kaldi_fbank(pcm16, fbank, n_frames);
        if (!campp_forward_cuda(m, fbank.data(), n_frames, spk192, err)) return false;

        const float* whisper_table = m.w("bake.whisper_mel");
        const float* matcha_table = m.w("bake.matcha_mel");
        if (!whisper_table || !matcha_table) { err = "cosyvoice2: pack is missing the baked mel tables"; return false; }
        std::vector<float> wh;
        int T = 0;
        whisper_log_mel(pcm16.data(), (int) pcm16.size(), whisper_table, wh, T);
        if (p.debug_capture) out.whisper_mel = wh;
        if (!sanm_forward_cuda(m, wh.data(), T, prompt_speech, err)) return false;

        std::vector<float> mf;
        int Tm = 0;
        matcha_mel80(pcm24.data(), (int) pcm24.size(), matcha_table, mf, Tm);
        prompt_feat = std::move(mf);
        M1 = Tm;
    }
    if (p.debug_capture) {
        out.spk_embedding = spk192;
        out.prompt_feat = prompt_feat;
    }

    CudaRng rng;
    rng.seed = p.seed ? p.seed : 1986;
    rng.draw = 0;
    LlmResult llm;
    const int max_tokens = p.max_new_tokens > 0 ? p.max_new_tokens : 20 * (int) text_tokens.size();
    if (!llm_decode_cuda(m, text_tokens, prompt_tokens, prompt_speech, max_tokens, rng, llm, err)) return false;
    if (stop && stop()) { err = "cosyvoice2: synthesis stopped"; return false; }
    if (p.debug_capture) out.llm_hidden = llm.hidden;

    FlowResult flow;
    if (!flow_forward_cuda(m, spk192.data(), prompt_speech.data(), (int) prompt_speech.size(), llm.tokens.data(),
                           (int) llm.tokens.size(), prompt_feat.data(), M1, flow, err)) return false;

    HiftResult hift;
    if (!hift_forward_cuda(m, flow.mel.data(), (int) flow.mel.size() / 80, rng, hift, err)) return false;

    out.speech_tokens = llm.tokens;
    out.mel = flow.mel;
    out.mel_frames = (int) flow.mel.size() / 80;
    out.pcm = hift.audio;
    if (p.debug_capture) {
        out.flow_mel = flow.mel;
        out.hift_audio = hift.audio;
    }
    return true;
}

}  // namespace basalt::models::cosyvoice2
