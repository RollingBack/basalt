// src/models/ming/synthesize_lingv3.cuh - Ming-3.0-tts-tiny synthesis: base_v1 prompt contract, CPU-range flow noise,
// LingV3 backbone loop, shared AudioVAE decode and CAM++ speaker conditioning.

namespace {
std::string trim_ascii(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

std::string caption_tiny(const std::string& style, const std::string& ip) {
    auto q = [](const std::string& v) { return v.empty() ? std::string("null") : json_quote(v); };
    return "{\"audio_sequence\": [{\"\xE5\xBA\x8F\xE5\x8F\xB7\": 1, \"\xE8\xAF\xB4\xE8\xAF\x9D\xE4\xBA\xBA\": "
           "\"speaker_1\", \"\xE6\x96\xB9\xE8\xA8\x80\": null, \"\xE6\x83\x85\xE6\x84\x9F\": null, "
           "\"\xE9\xA3\x8E\xE6\xA0\xBC\": " + q(style) + ", \"\xE8\xAF\xAD\xE9\x80\x9F\": null, "
           "\"\xE5\x9F\xBA\xE9\xA2\x91\": null, \"\xE9\x9F\xB3\xE9\x87\x8F\": null, \"BGM\": {\"Genre\": null, "
           "\"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}, \"IP\": " +
           q(ip) + "}]}";
}

bool text_has_han(const std::string& s) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = p[i];
        if (c < 0x80) { ++i; continue; }
        uint32_t cp = 0;
        size_t n = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) { cp = ((c & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu); n = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu); n = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) | ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
            n = 4;
        }
        if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF)) return true;
        i += n;
    }
    return false;
}
}  // namespace

bool Runtime::Impl::lingv3_encode_prompt_latent(const float* pcm, int samples, int rate, uint64_t seed,
                                                float* out_latents, int& n_patch, std::string& err) {
    std::vector<float> wav;
    if (rate == kSampleRate) wav.assign(pcm, pcm + samples);
    else wav = resample_audio(pcm, samples, rate, kSampleRate);
    const int align = kHop * kPatch;
    const int pad = (align - ((int) wav.size() % align)) % align;
    wav.resize(wav.size() + (size_t) pad, 0.f);
    const int F = (int) wav.size() / kHop;
    if (F <= 0) { err = "ming: reference audio too short"; return false; }
    n_patch = (F + kPatch - 1) / kPatch;
    std::vector<float> noise((size_t) n_patch * 64);
    fill_philox_randn(noise.data(), noise.size(), seed, 0, true);
    if (!encode_waveform_dev(wav.data(), (int) wav.size(), noise.data(), out_latents, n_patch, err)) return false;
    std::vector<float> host((size_t) n_patch * 64);
    CK(cudaMemcpyAsync(host.data(), out_latents, host.size() * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    for (float& v : host) v = host_bf16_round(v);
    CK(cudaMemcpyAsync(out_latents, host.data(), host.size() * 4, cudaMemcpyHostToDevice, stream));
    return true;
}

bool Runtime::Impl::lingv3_synth_fragment(const SynthParams& p, bool include_lang, const TextEncode& encode,
                                          SynthOutput& out, const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    const uint64_t seed = p.seed != 0 ? p.seed : 1234ull;
    const bool has_ref = p.reference_pcm && p.reference_samples > 0;
    const bool has_transcript = has_ref && !p.reference_transcript.empty();

    std::vector<float> ref_spk;
    Buf prompt_lat_dev;
    int P = 0;
    if (has_ref) {
        if (!pack.has_campplus) { err = "ming: pack has no CAM++ speaker encoder"; return false; }
        if (!speaker_embed(p.reference_pcm, p.reference_samples, p.reference_rate, ref_spk, err)) return false;
        if (has_transcript) {
            if (!prompt_lat_dev.ensure((size_t) 512 * 64 * 4, err)) return false;
            if (!lingv3_encode_prompt_latent(p.reference_pcm, p.reference_samples, p.reference_rate, seed,
                                             prompt_lat_dev.f(), P, err)) return false;
            if (P > 400) { err = "ming: reference audio is too long"; return false; }
        }
    }

    const std::string speaker_ip = (p.speaker.empty() || lower_str(p.speaker) == "default" ||
                                    lower_str(p.speaker) == "auto") ? std::string() : p.speaker;
    const std::string style = trim_ascii(p.instruct);
    std::string instruction;
    if (!style.empty()) {
        if (style[0] == '{' || style.rfind("Speaking instruction:", 0) == 0) instruction = style;
        else instruction = caption_tiny(style, speaker_ip);
    } else if (!speaker_ip.empty()) {
        instruction = caption_tiny("", speaker_ip);
    }
    std::string lang_line;
    if (include_lang) {
        const std::string lh = lower_str(p.language);
        if (!lh.empty() && lh != "auto") {
            lang_line = language_instruction(p.language);
        }
        if (lang_line.empty()) {
            const std::string zh = text_has_han(p.text) ? "Chinese" : "English";
            lang_line = "Target language: " + zh + ".\n";
        }
    }

    auto enc = [&](const std::string& s, std::vector<int>& ids) -> bool {
        std::vector<int32_t> v;
        if (!encode(s, v, err)) return false;
        ids.insert(ids.end(), v.begin(), v.end());
        return true;
    };
    std::vector<int> ids;
    std::string user_prefix = "<role>HUMAN</role>Please generate speech based on the following description.\n";
    user_prefix += lang_line;
    user_prefix += "  speaker_1:";
    if (!enc(user_prefix, ids)) return false;
    ids.push_back(157175);
    const int speaker_pos = (int) ids.size();
    ids.push_back(157164);
    ids.push_back(157176);
    if (!enc("\n Text input:\n", ids)) return false;
    if (has_transcript) {
        if (!enc(p.reference_transcript, ids)) return false;
    }
    if (!enc(p.text, ids)) return false;
    if (!enc("<role>ASSISTANT</role>", ids)) return false;
    if (!instruction.empty()) {
        if (!enc(instruction, ids)) return false;
        ids.push_back(156895);
    }
    ids.push_back(157165);
    for (int i = 0; i < P; ++i) ids.push_back(157164);

    const int S = (int) ids.size();
    if (S >= pack.max_pos - 1) { err = "ming: prompt exceeds the position cache"; return false; }
    const int latent = pack.latent_dim;
    int max_steps = p.max_new_frames > 0 ? p.max_new_frames : 250;
    max_steps = std::min(max_steps, pack.max_pos - S);
    if (max_steps <= 0) { err = "ming: no decode budget left"; return false; }

    Buf ids_dev, embeds, hidden, z_diff, spk_in, spk_row, next_emb, noise_dev, lat_dev, hist_buf;
    if (!ids_dev.ensure((size_t) S * 4, err) || !embeds.ensure((size_t) S * kLingH * 4, err) ||
        !hidden.ensure((size_t) S * kLingH * 4, err) || !z_diff.ensure((size_t) kLingH * 4, err) ||
        !spk_in.ensure(192 * 4, err) || !spk_row.ensure((size_t) kLingH * 4, err) ||
        !next_emb.ensure((size_t) kLingH * 4, err) ||
        !noise_dev.ensure((size_t) max_steps * latent * 4, err) ||
        !lat_dev.ensure((size_t) max_steps * latent * 4, err) || !hist_buf.ensure((size_t) latent * 4, err))
        return false;
    CK(cudaMemcpyAsync(ids_dev.p, ids.data(), (size_t) S * 4, cudaMemcpyHostToDevice, stream));
    {
        dim3 grid((unsigned) S, 8);
        k_gather_embed_f32<<<grid, 128, 0, stream>>>(ling.embed, reinterpret_cast<const int32_t*>(ids_dev.p),
                                                      embeds.f(), S, kLingH);
    }
    auto round_bf16 = [&](float* x, size_t n) {
        k_ling_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream>>>(
            x, n);
    };
    if (!has_ref) {
        k_set_zero_f32<<<1, 256, 0, stream>>>(embeds.f() + (size_t) speaker_pos * kLingH, (size_t) kLingH);
    } else {
        CK(cudaMemcpyAsync(spk_in.p, ref_spk.data(), 192 * 4, cudaMemcpyHostToDevice, stream));
        if (!linear_f32(spk_in.f(), 1, 192, spk_head_w, kLingH, spk_head_b, spk_row.f(), err)) return false;
        round_bf16(spk_row.f(), (size_t) kLingH);
        CK(cudaMemcpyAsync(embeds.f() + (size_t) speaker_pos * kLingH, spk_row.p, (size_t) kLingH * 4,
                           cudaMemcpyDeviceToDevice, stream));
    }
    if (P > 0) {
        const int latent_pos = S - P;
        float* dst = embeds.f() + (size_t) latent_pos * kLingH;
        if (!aggregator_forward(prompt_lat_dev.f(), P, dst, err)) return false;
        round_bf16(dst, (size_t) P * kLingH);
    }

    LingState st;
    if (!st.ensure(S + max_steps, err)) return false;
    CK(cudaMemsetAsync(st.kda.p, 0, (size_t) 18 * kLingKdaStride * 4, stream));
    if (!lingv3_forward(embeds.f(), S, 0, st, hidden.f(), err)) return false;
    CK(cudaMemcpyAsync(z_diff.p, hidden.f() + (size_t) (S - 1) * kLingH, (size_t) kLingH * 4,
                       cudaMemcpyDeviceToDevice, stream));
    if (P > 0) {
        CK(cudaMemcpyAsync(hist_buf.p, prompt_lat_dev.f() + (size_t) (P - 1) * latent, (size_t) latent * 4,
                           cudaMemcpyDeviceToDevice, stream));
    } else {
        k_set_zero_f32<<<1, 64, 0, stream>>>(hist_buf.f(), (size_t) latent);
    }

    TorchCpuRng rng;
    rng.seed(seed);
    std::vector<float> noise_host((size_t) max_steps * latent);
    for (int s = 0; s < max_steps; ++s) rng.fill_normal(noise_host.data() + (size_t) s * latent, latent);
    CK(cudaMemcpyAsync(noise_dev.p, noise_host.data(), noise_host.size() * 4, cudaMemcpyHostToDevice, stream));

    int frames = 0;
    const int min_steps = 13;
    constexpr float kStopThreshold = 0.5f;
    for (int step = 0; step < max_steps; ++step) {
        if (stop && stop()) break;
        const float* hist = step == 0 ? hist_buf.f() : lat_dev.f() + (size_t) (step - 1) * latent;
        float* out_lat = lat_dev.f() + (size_t) step * latent;
        if (!flow_sample(z_diff.f(), hist, noise_dev.f() + (size_t) step * latent, out_lat, err)) return false;
        ++frames;
        float sp = 0.f;
        if (!stop_prob(z_diff.f(), sp, err)) return false;
        if (frames >= min_steps && sp > kStopThreshold) break;
        if (step + 1 >= max_steps) break;
        if (!aggregator_forward(out_lat, 1, next_emb.f(), err)) return false;
        round_bf16(next_emb.f(), (size_t) kLingH);
        if (!lingv3_forward(next_emb.f(), 1, S + step, st, z_diff.f(), err)) return false;
    }
    if (frames <= 0) { err = "ming: no latent frames generated"; return false; }
    out.frames = frames;
    out.latents.resize((size_t) frames * latent);
    CK(cudaMemcpyAsync(out.latents.data(), lat_dev.p, out.latents.size() * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    if (!decode_audio(out.latents, frames, out.pcm, err)) return false;
    if (p.trim_silence) trim_trailing_silence(out.pcm, out.sample_rate);
    return true;
}

bool Runtime::Impl::synthesize_lingv3(const SynthParams& p, const TextEncode& encode, SynthOutput& out,
                                      const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    if (p.text.empty()) { err = "ming: text is empty"; return false; }
    std::vector<std::string> fragments;
    if (!split_text(p.text, 24, fragments, err)) return false;
    const bool user_ref = p.reference_pcm && p.reference_samples > 0;
    const bool include_lang = user_ref && !p.reference_transcript.empty();
    // Reference api: split Voice Design/Freeform fragments after the first run with the first fragment as AudioVAE
    // prompt continuation (and its transcript); plain/ip tasks synthesize each fragment independently.
    const bool anchor_first = !user_ref && !trim_ascii(p.instruct).empty() && fragments.size() > 1;
    SynthOutput acc;
    acc.sample_rate = pack.sample_rate;
    std::vector<float> first_pcm;
    for (size_t i = 0; i < fragments.size(); ++i) {
        if (stop && stop()) break;
        SynthParams pi = p;
        pi.text = fragments[i];
        pi.seed = p.seed != 0 ? p.seed : 1234ull;
        if (anchor_first && i > 0) {
            pi.reference_pcm = first_pcm.data();
            pi.reference_samples = (int) first_pcm.size();
            pi.reference_rate = pack.sample_rate;
            pi.reference_transcript = fragments[0];
        }
        SynthOutput one;
        if (!lingv3_synth_fragment(pi, include_lang, encode, one, stop, err)) return false;
        if (i == 0) first_pcm = one.pcm;
        acc.frames += one.frames;
        acc.latents.insert(acc.latents.end(), one.latents.begin(), one.latents.end());
        acc.pcm.insert(acc.pcm.end(), one.pcm.begin(), one.pcm.end());
        if (stop && stop()) break;
    }
    out = std::move(acc);
    return true;
}
