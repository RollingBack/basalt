// src/models/ming/synthesize_lingv3.cuh - Ming-3.0-tts-tiny synthesis: base_v1 single/multi-speaker prompts, CPU-range
// flow noise, LingV3 backbone loop, shared AudioVAE decode and CAM++ speaker conditioning.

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
    // Reference `_target_language_line`: ignore inline controls and speaker labels before the any-Han test.
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    auto utf8_at = [&](size_t i, uint32_t& cp, size_t& n) -> bool {
        const unsigned char c = p[i];
        if (c < 0x80) { cp = c; n = 1; return true; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu); n = 2; return true;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu); n = 3; return true;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) | ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
            n = 4; return true;
        }
        cp = 0; n = 1; return false;
    };
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = p[i];
        if (c == '[') {
            size_t j = i + 1;
            while (j < s.size() && j - i <= 128 && p[j] != ']' && p[j] != '\n') ++j;
            if (j < s.size() && p[j] == ']' && j > i + 1) { i = j + 1; continue; }
        } else if (c == '(' && i + 1 < s.size() && ((p[i + 1] >= 'A' && p[i + 1] <= 'Z') ||
                                                    (p[i + 1] >= 'a' && p[i + 1] <= 'z'))) {
            size_t j = i + 1;
            while (j < s.size() && j - i <= 128 && p[j] != ')' && p[j] != '\n') ++j;
            if (j < s.size() && p[j] == ')' && j > i + 1) { i = j + 1; continue; }
        }
        uint32_t cp = 0;
        size_t n = 1;
        utf8_at(i, cp, n);
        if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF)) return true;
        i += n;
    }
    return false;
}

bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }

bool canonicalize_podcast_script(const std::string& text, int speakers, std::string& out, std::string& err,
                                 int* min_frames_out, int* max_frames_out) {
    out.clear();
    std::vector<bool> seen((size_t) speakers + 1, false);
    int total_min = 0, total_max = 0;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const size_t end = nl == std::string::npos ? text.size() : nl;
        std::string line = text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = end == text.size() ? text.size() + 1 : end + 1;
        size_t a = 0, b = line.size();
        while (a < b && is_ws((unsigned char) line[a])) ++a;
        while (b > a && is_ws((unsigned char) line[b - 1])) --b;
        if (a == b) {
            if (end == text.size()) break;
            continue;
        }
        const std::string trimmed = line.substr(a, b - a);
        if (trimmed.rfind("speaker_", 0) != 0) {
            err = "ming: every podcast line must start with speaker_N:";
            return false;
        }
        size_t p = 8;
        if (p >= trimmed.size() || trimmed[p] < '0' || trimmed[p] > '9') {
            err = "ming: every podcast line must start with speaker_N:";
            return false;
        }
        int id = 0;
        while (p < trimmed.size() && trimmed[p] >= '0' && trimmed[p] <= '9') {
            id = id * 10 + (trimmed[p] - '0');
            if (id > 1000) break;
            ++p;
        }
        while (p < trimmed.size() && is_ws((unsigned char) trimmed[p])) ++p;
        if (p >= trimmed.size() || trimmed[p] != ':') {
            err = "ming: every podcast line must start with speaker_N:";
            return false;
        }
        ++p;
        while (p < trimmed.size() && is_ws((unsigned char) trimmed[p])) ++p;
        const std::string turn = trimmed.substr(p);
        if (turn.empty()) {
            err = "ming: podcast turns must not be empty";
            return false;
        }
        if (id < 1 || id > speakers) {
            err = "ming: podcast speaker IDs must match the reference speakers 1.." + std::to_string(speakers);
            return false;
        }
        seen[(size_t) id] = true;
        out += " speaker_" + std::to_string(id) + ":" + turn + "\n";
        // Reference podcast_generation_frame_bounds: ASCII turns count words, others count all code points.
        bool ascii = true;
        int cp_count = 0;
        for (unsigned char c : turn) {
            if (c >= 0x80) ascii = false;
            if ((c & 0xC0) != 0x80) ++cp_count;
        }
        if (ascii) {
            int words = 0;
            bool in = false;
            for (unsigned char c : turn) {
                if (c == ' ' || c == '\t') in = false;
                else if (!in) { in = true; ++words; }
            }
            total_min += words;
            total_max += words * 8;
        } else {
            total_min += cp_count;
            total_max += cp_count * 4;
        }
    }
    for (int i = 1; i <= speakers; ++i) {
        if (!seen[(size_t) i]) {
            err = "ming: podcast speaker IDs must match the reference speakers 1.." + std::to_string(speakers);
            return false;
        }
    }
    if (min_frames_out || max_frames_out) {
        int mx = std::max(8, std::min(600, total_max));
        int mn = std::min(mx, std::max(8, total_min));
        if (min_frames_out) *min_frames_out = mn;
        if (max_frames_out) *max_frames_out = mx;
    }
    return true;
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
    return true;
}

bool Runtime::Impl::lingv3_synth_fragment(const SynthParams& p, bool include_lang, const TextEncode& encode,
                                          SynthOutput& out, const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    const bool podcast = !p.references.empty();
    if (podcast && p.references.size() < 2) {
        err = "ming: podcast requires at least two reference speakers";
        return false;
    }
    const uint64_t seed = p.seed != 0 ? p.seed : (podcast ? 1235ull : 1234ull);
    const bool has_ref = !podcast && p.reference_pcm && p.reference_samples > 0;
    const bool has_transcript = has_ref && !p.reference_transcript.empty();
    std::string target_text = p.text;
    std::string prompt_transcript;
    std::vector<int> speaker_positions;
    std::vector<float> ref_spk;
    Buf prompt_lat_dev;
    int P = 0;
    int podcast_min_frames = 0, podcast_max_frames = 0;
    int n_speakers = 1;
    if (podcast) {
        n_speakers = (int) p.references.size();
        if (!trim_ascii(p.instruct).empty()) { err = "ming: podcast does not accept an instruction"; return false; }
        if (!pack.has_campplus) { err = "ming: pack has no CAM++ speaker encoder"; return false; }
        if (!canonicalize_podcast_script(p.text, n_speakers, target_text, err, &podcast_min_frames,
                                         &podcast_max_frames)) return false;
        std::vector<float> concat;
        for (size_t i = 0; i < p.references.size(); ++i) {
            const SynthReference& r = p.references[i];
            if (!r.pcm || r.samples <= 0) { err = "ming: podcast reference audio is empty"; return false; }
            const std::string transcript = trim_ascii(r.transcript);
            if (transcript.empty()) { err = "ming: podcast reference_transcript is empty"; return false; }
            prompt_transcript += " speaker_" + std::to_string(i + 1) + ":" + transcript + "\n";
            if (r.rate == kSampleRate) concat.insert(concat.end(), r.pcm, r.pcm + r.samples);
            else {
                const std::vector<float> res = resample_audio(r.pcm, r.samples, r.rate, kSampleRate);
                concat.insert(concat.end(), res.begin(), res.end());
            }
            std::vector<float> one;
            if (!speaker_embed(r.pcm, r.samples, r.rate, one, err)) return false;
            for (float& v : one) v = host_bf16_round(v);   // reference casts CAM++ rows to BF16 before spk_head
            ref_spk.insert(ref_spk.end(), one.begin(), one.end());
        }
        if (!prompt_lat_dev.ensure((size_t) 512 * 64 * 4, err)) return false;
        if (!lingv3_encode_prompt_latent(concat.data(), (int) concat.size(), kSampleRate, seed, prompt_lat_dev.f(), P,
                                         err)) return false;
        if (P > 400) { err = "ming: reference audio is too long"; return false; }
    } else if (has_ref) {
        if (!pack.has_campplus) { err = "ming: pack has no CAM++ speaker encoder"; return false; }
        if (!speaker_embed(p.reference_pcm, p.reference_samples, p.reference_rate, ref_spk, err)) return false;
        for (float& v : ref_spk) v = host_bf16_round(v);   // reference casts CAM++ row to BF16 before spk_head
        if (has_transcript) {
            if (!prompt_lat_dev.ensure((size_t) 512 * 64 * 4, err)) return false;
            if (!lingv3_encode_prompt_latent(p.reference_pcm, p.reference_samples, p.reference_rate, seed,
                                             prompt_lat_dev.f(), P, err)) return false;
            if (P > 400) { err = "ming: reference audio is too long"; return false; }
        }
    }
    // Python keeps the prompt latent float32 for the Flow history, while the Aggregator's autocast input is BF16.
    std::vector<float> prompt_hist;
    if (P > 0) {
        std::vector<float> host((size_t) P * 64);
        CK(cudaMemcpyAsync(host.data(), prompt_lat_dev.f(), host.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        prompt_hist.assign(host.end() - 64, host.end());
        for (float& v : host) v = host_bf16_round(v);
        CK(cudaMemcpyAsync(prompt_lat_dev.f(), host.data(), host.size() * 4, cudaMemcpyHostToDevice, stream));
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
    if (podcast || include_lang) {
        const std::string lh = podcast ? std::string("auto") : lower_str(p.language);
        if (!lh.empty() && lh != "auto") {
            lang_line = language_instruction(p.language);
        }
        if (lang_line.empty()) {
            const std::string zh = text_has_han(podcast ? target_text : p.text) ? "Chinese" : "English";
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
    if (podcast) {
        if (!enc("<role>HUMAN</role>Please generate speech based on the following description.\n" + lang_line, ids))
            return false;
        for (int i = 1; i <= n_speakers; ++i) {
            if (!enc((i == 1 ? "" : "\n") + std::string("  speaker_") + std::to_string(i) + ":", ids)) return false;
            ids.push_back(157175);
            speaker_positions.push_back((int) ids.size());
            ids.push_back(157164);
            ids.push_back(157176);
        }
        if (!enc("\n Text input:\n", ids)) return false;
        if (!enc(prompt_transcript, ids)) return false;
        if (!enc(target_text, ids)) return false;
        if (!enc("<role>ASSISTANT</role>", ids)) return false;
        ids.push_back(157165);
        for (int i = 0; i < P; ++i) ids.push_back(157164);
    } else {
        std::string user_prefix = "<role>HUMAN</role>Please generate speech based on the following description.\n";
        user_prefix += lang_line;
        user_prefix += "  speaker_1:";
        if (!enc(user_prefix, ids)) return false;
        ids.push_back(157175);
        const int speaker_pos = (int) ids.size();
        speaker_positions.push_back(speaker_pos);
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
    }

    const int S = (int) ids.size();
    if (S >= pack.max_pos - 1) { err = "ming: prompt exceeds the position cache"; return false; }
    const int latent = pack.latent_dim;
    // Podcast derives its 12.5 Hz frame budget from the canonical dialogue; callers cannot override it.
    int max_steps = podcast ? podcast_max_frames : (p.max_new_frames > 0 ? p.max_new_frames : 250);
    max_steps = std::min(max_steps, pack.max_pos - S);
    if (max_steps <= 0) { err = "ming: no decode budget left"; return false; }
    const int min_steps = podcast ? podcast_min_frames : 13;

    Buf ids_dev, embeds, hidden, z_diff, spk_in, spk_row, next_emb, noise_dev, lat_dev, hist_buf;
    if (!ids_dev.ensure((size_t) S * 4, err) || !embeds.ensure((size_t) S * kLingH * 4, err) ||
        !hidden.ensure((size_t) S * kLingH * 4, err) || !z_diff.ensure((size_t) kLingH * 4, err) ||
        !spk_in.ensure((size_t) n_speakers * 192 * 4, err) ||
        !spk_row.ensure((size_t) n_speakers * kLingH * 4, err) ||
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
    if (podcast) {
        CK(cudaMemcpyAsync(spk_in.p, ref_spk.data(), ref_spk.size() * 4, cudaMemcpyHostToDevice, stream));
        if (!linear_f32(spk_in.f(), n_speakers, 192, spk_head_w, kLingH, spk_head_b, spk_row.f(), err)) return false;
        round_bf16(spk_row.f(), (size_t) n_speakers * kLingH);
        for (int i = 0; i < n_speakers; ++i) {
            CK(cudaMemcpyAsync(embeds.f() + (size_t) speaker_positions[(size_t) i] * kLingH,
                               spk_row.f() + (size_t) i * kLingH, (size_t) kLingH * 4, cudaMemcpyDeviceToDevice,
                               stream));
        }
    } else if (!has_ref) {
        k_set_zero_f32<<<1, 256, 0, stream>>>(embeds.f() + (size_t) speaker_positions[0] * kLingH, (size_t) kLingH);
    } else {
        CK(cudaMemcpyAsync(spk_in.p, ref_spk.data(), 192 * 4, cudaMemcpyHostToDevice, stream));
        if (!linear_f32(spk_in.f(), 1, 192, spk_head_w, kLingH, spk_head_b, spk_row.f(), err)) return false;
        round_bf16(spk_row.f(), (size_t) kLingH);
        CK(cudaMemcpyAsync(embeds.f() + (size_t) speaker_positions[0] * kLingH, spk_row.p, (size_t) kLingH * 4,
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
    std::fill(st.kda_host.begin(), st.kda_host.end(), 0.f);
    if (!lingv3_forward(embeds.f(), S, 0, st, hidden.f(), err)) return false;
    CK(cudaMemcpyAsync(z_diff.p, hidden.f() + (size_t) (S - 1) * kLingH, (size_t) kLingH * 4,
                       cudaMemcpyDeviceToDevice, stream));
    if (P > 0) {
        CK(cudaMemcpyAsync(hist_buf.p, prompt_hist.data(), (size_t) latent * 4, cudaMemcpyHostToDevice, stream));
    } else {
        k_set_zero_f32<<<1, 64, 0, stream>>>(hist_buf.f(), (size_t) latent);
    }

    TorchCpuRng rng;
    rng.seed(seed);
    std::vector<float> noise_host((size_t) max_steps * latent);
    for (int s = 0; s < max_steps; ++s) rng.fill_normal(noise_host.data() + (size_t) s * latent, latent);
    CK(cudaMemcpyAsync(noise_dev.p, noise_host.data(), noise_host.size() * 4, cudaMemcpyHostToDevice, stream));

    int frames = 0;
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
    if (!p.references.empty()) {
        SynthParams pi = p;
        return lingv3_synth_fragment(pi, false, encode, out, stop, err);
    }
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
