// src/models/fireredtts3/synthesize.cuh - shared host prompt helpers and Runtime wrappers.
inline std::string lower_copy(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

inline std::string trim_copy(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline std::string fire_language_tag(const std::string& hint, const std::string& text) {
    struct Lang { const char* name; const char* tag; };
    static const Lang langs[] = {
        {"chinese", "<|Chinese|>"}, {"zh", "<|Chinese|>"}, {"zh-cn", "<|Chinese|>"}, {"mandarin", "<|Chinese|>"},
        {"english", "<|English|>"}, {"en", "<|English|>"}, {"cantonese", "<|Cantonese|>"}, {"yue", "<|Cantonese|>"},
        {"japanese", "<|Japanese|>"}, {"ja", "<|Japanese|>"}, {"korean", "<|Korean|>"}, {"ko", "<|Korean|>"},
        {"spanish", "<|Spanish|>"}, {"es", "<|Spanish|>"}, {"french", "<|French|>"}, {"fr", "<|French|>"},
        {"russian", "<|Russian|>"}, {"ru", "<|Russian|>"}, {"arabic", "<|Arabic|>"}, {"ar", "<|Arabic|>"},
        {"turkish", "<|Turkish|>"}, {"tr", "<|Turkish|>"}, {"indonesian", "<|Indonesian|>"}, {"id", "<|Indonesian|>"},
        {"portuguese", "<|Portuguese|>"}, {"pt", "<|Portuguese|>"}, {"italian", "<|Italian|>"}, {"it", "<|Italian|>"},
        {"dutch", "<|Dutch|>"}, {"nl", "<|Dutch|>"}, {"vietnamese", "<|Vietnamese|>"}, {"vi", "<|Vietnamese|>"},
        {"german", "<|German|>"}, {"de", "<|German|>"}, {"ukrainian", "<|Ukrainian|>"}, {"uk", "<|Ukrainian|>"},
        {"thai", "<|Thai|>"}, {"th", "<|Thai|>"}, {"polish", "<|Polish|>"}, {"pl", "<|Polish|>"},
        {"romanian", "<|Romanian|>"}, {"ro", "<|Romanian|>"}, {"greek", "<|Greek|>"}, {"el", "<|Greek|>"},
        {"czech", "<|Czech|>"}, {"cs", "<|Czech|>"}, {"finnish", "<|Finnish|>"}, {"fi", "<|Finnish|>"},
        {"hindi", "<|Hindi|>"}, {"hi", "<|Hindi|>"},
    };
    static const char* dialects[] = {
        "Anhui", "Fujian", "Gansu", "Guizhou", "Hebei", "Henan", "Hubei", "Hunan", "Jiangxi", "Liaoning", "Minnan",
        "Ningxia", "Shaanxi", "Shandong", "Shanghai", "Shanxi", "Sichuan", "Tianjin", "Wenzhou", "Wu", "Yunnan"};
    const std::string raw = trim_copy(hint);
    const std::string k = lower_copy(raw);
    if (!k.empty() && k != "auto") {
        if (raw.size() > 4 && raw[0] == '<' && raw[1] == '|' && raw.substr(raw.size() - 2) == "|>") {
            const std::string inner = raw.substr(2, raw.size() - 4);
            for (const auto& l : langs)
                if (inner == std::string(l.tag).substr(2, std::string(l.tag).size() - 4)) return l.tag;
            for (const char* d : dialects)
                if (inner == std::string("ZH_") + d) return std::string("<|ZH_") + d + "|>";
            return {};
        }
        for (const auto& l : langs)
            if (k == l.name) return l.tag;
        std::string dk = k;
        if (dk.rfind("zh_", 0) == 0) dk = dk.substr(3);
        for (const char* d : dialects) {
            if (lower_copy(d) == dk || lower_copy(std::string("zh_") + d) == k)
                return std::string("<|ZH_") + d + "|>";
        }
        return {};
    }
    // Auto: Japanese/Korean script hints, otherwise CJK as Chinese and Latin as English.
    bool cjk = false, jp = false, kr = false;
    for (size_t i = 0; i + 2 < text.size();) {
        const unsigned char c = (unsigned char) text[i];
        if (c < 0x80) { ++i; continue; }
        uint32_t cp = 0;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) { cp = ((c & 0x1F) << 6) | ((unsigned char) text[i + 1] & 0x3F); len = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
            cp = ((c & 0x0F) << 12) | (((unsigned char) text[i + 1] & 0x3F) << 6) | ((unsigned char) text[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
            cp = ((c & 0x07) << 18) | (((unsigned char) text[i + 1] & 0x3F) << 12) |
                 (((unsigned char) text[i + 2] & 0x3F) << 6) | ((unsigned char) text[i + 3] & 0x3F);
            len = 4;
        }
        i += len;
        if (cp >= 0x3040 && cp <= 0x30FF) jp = true;
        else if (cp >= 0xAC00 && cp <= 0xD7A3) kr = true;
        else if (cp >= 0x4E00 && cp <= 0x9FFF) cjk = true;
    }
    if (jp) return "<|Japanese|>";
    if (kr) return "<|Korean|>";
    return cjk ? "<|Chinese|>" : "<|English|>";
}

inline std::string repeat_token(const char* tok, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) out += tok;
    return out;
}

inline std::string chatml_audio(const char* pad, int n) {
    return std::string("<|sosp|>") + repeat_token(pad, n) + "<|eosp|>\n";
}

inline std::string convert_to_chatml(const std::string& text_in, int latent_in_len, const std::string& text_out,
                                     int latent_out_len) {
    std::string out = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    out += "<|im_start|>user\n";
    if (latent_in_len > 0) out += chatml_audio("<|image_pad|>", latent_in_len);
    out += text_in + " /no_think";
    out += "<|im_end|>\n";
    out += "<|im_start|>assistant\n";
    out += "<think>\n\n</think>\n\n" + text_out;
    if (latent_out_len > 0) out += chatml_audio("<|video_pad|>", latent_out_len);
    out += "<|im_end|>\n";
    return out;
}

inline std::string strip_suffix(std::string s, const std::string& suffix) {
    if (s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0)
        s.erase(s.size() - suffix.size());
    return s;
}

inline std::string compose_tts_input(int prompt_patches, const std::string& prompt_text, const std::string& text) {
    const std::string text_in = "Convert text to speech.\n" + prompt_text + text;
    return strip_suffix(convert_to_chatml(text_in, 0, "", prompt_patches), "<|eosp|>\n<|im_end|>\n");
}

inline std::string compose_voice_design_input(const std::string& instruction, const std::string& text) {
    const std::string text_in = instruction +
        "\n\n\xE6\xA0\xB9\xE6\x8D\xAE\xE4\xB8\x8A\xE8\xBF\xB0\xE9\x9F\xB3\xE8\x89\xB2\xE6\x8F\x8F\xE8\xBF\xB0\xEF\xBC\x8C\xE9\xA6\x96\xE5\x85\x88\xE6\x95\xB4\xE7\x90\x86\xE6\x88\x90\xE8\xAF\xAD\xE9\x9F\xB3\xE5\xB1\x9E\xE6\x80\xA7\xEF\xBC\x8C\xE5\x86\x8D\xE5\x90\x88\xE6\x88\x90\xE4\xBB\xA5\xE4\xB8\x8B\xE6\x96\x87\xE6\x9C\xAC\xE5\xAF\xB9\xE5\xBA\x94\xE7\x9A\x84\xE9\x9F\xB3\xE9\xA2\x91\xEF\xBC\x9A\n" + text;
    return strip_suffix(convert_to_chatml(text_in, 0, "<|sot|>", 0), "<|im_end|>\n");
}

inline std::string compose_semantic_edit_input(const std::string& instruction, int in_patches) {
    const std::string text_in = "Identify the content of the audio. " + trim_copy(instruction);
    return strip_suffix(convert_to_chatml(text_in, in_patches, "<|sot|>", 0), "<|im_end|>\n");
}

inline std::string compose_acoustic_edit_input(const std::string& instruction, int in_patches) {
    return strip_suffix(convert_to_chatml(instruction, in_patches, "", 1),
                        "<|video_pad|><|eosp|>\n<|im_end|>\n");
}

inline bool prepare_prompt_audio(const float* pcm, int samples, int rate, std::vector<float>& padded,
                                 int align, std::string& err) {
    if (!pcm || samples <= 0) { err = "fireredtts3: reference audio is empty"; return false; }
    if (rate <= 0) { err = "fireredtts3: reference sample rate must be positive"; return false; }
    std::vector<float> wav;
    if (rate == 24000) wav.assign(pcm, pcm + samples);
    else wav = core::resample_audio(pcm, samples, rate, 24000);
    if (wav.empty()) { err = "fireredtts3: reference audio resampling failed"; return false; }
    const int pad = (align - ((int) wav.size() % align)) % align;
    padded.assign((size_t) pad, 0.f);
    padded.insert(padded.end(), wav.begin(), wav.end());
    return true;
}

bool Runtime::Impl::encode_waveform_padded(const float* pcm, int samples, std::vector<float>& latents,
                                           int& n_latents, std::string& err) {
    if (samples <= 0) { err = "fireredtts3: empty audio"; return false; }
    Buf audio, lat;
    if (!audio.ensure((size_t) samples * 4, err) || !lat.ensure((size_t) (samples / 960) * 64 * 4, err)) return false;
    CK(cudaMemcpyAsync(audio.p, pcm, (size_t) samples * 4, cudaMemcpyHostToDevice, stream()));
    if (!redae_encode_dev(audio.f(), samples, lat.f(), n_latents, err)) return false;
    if (n_latents <= 0) { err = "fireredtts3: empty RedAE encoding"; return false; }
    latents.resize((size_t) n_latents * 64);
    CK(cudaMemcpyAsync(latents.data(), lat.p, latents.size() * 4, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    // Reference RedAE.encode runs under bf16 autocast; its bf16 result is stored.
    for (float& v : latents) v = host_bf16_round(v);
    return true;
}

Runtime::Runtime() = default;
Runtime::~Runtime() = default;

bool Runtime::load(const std::string& pack_path, std::string& err) {
    loaded_ = false;
    impl_ = std::make_unique<Impl>();
    if (!impl_->init(err) || !impl_->load_pack(pack_path, err)) return false;
    sample_rate_ = impl_->pack.sample_rate;
    latent_dim_ = impl_->pack.redae_dim;
    is_base_ = impl_->pack.base();
    speaker_dim_ = impl_->pack.speaker_dim;
    impl_->loaded = true;
    loaded_ = true;
    return true;
}

bool Runtime::warmup(std::string& err) {
    (void) err;
    return loaded_;
}

bool Runtime::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                         std::string& err) {
    if (!loaded_ || !impl_) { err = "fireredtts3: runtime is not loaded"; return false; }
    if (impl_->pack.base()) return impl_->synth_base(p, encode, out, stop, err);
    return impl_->synth_instruct(p, encode, out, stop, err);
}

bool Runtime::speaker_embedding(const float* pcm, int samples, int rate, std::vector<float>& out,
                                std::string& err) {
    if (!loaded_ || !impl_) { err = "fireredtts3: runtime is not loaded"; return false; }
    return impl_->speaker_embed_dev(pcm, samples, rate, out, err);
}

bool Runtime::encode_waveform(const float* wav, int samples, int rate, std::vector<float>& latents, int& n_latents,
                              std::string& err) {
    if (!loaded_ || !impl_) { err = "fireredtts3: runtime is not loaded"; return false; }
    const int align = impl_->pack.downsample_rate * impl_->pack.patch_size;
    std::vector<float> padded;
    if (!prepare_prompt_audio(wav, samples, rate, padded, align, err)) return false;
    return impl_->encode_waveform_padded(padded.data(), (int) padded.size(), latents, n_latents, err);
}

#include "synth_base.cuh"
#include "synth_instruct.cuh"
