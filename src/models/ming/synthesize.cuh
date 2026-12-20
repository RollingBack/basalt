bool Runtime::Impl::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                               std::string& err) {
    if (pack.tiny()) return synthesize_lingv3(p, encode, out, stop, err);
    if (!p.references.empty()) {
        err = "ming: multi-speaker podcast is only supported by Ming-3.0-tts-tiny";
        return false;
    }
    out = {};
    out.sample_rate = pack.sample_rate;
    if (p.text.empty()) { err = "ming: text is empty"; return false; }
    size_t budget = (size_t) text_chunk_budget(p.text);
    std::vector<std::string> fragments;
    if (!split_text(p.text, budget, fragments, err)) return false;
    if (fragments.size() > 1 && budget > 120) {
        if (!split_text(p.text, 120, fragments, err)) return false;
    }
    const uint64_t base_seed = p.seed != 0 ? p.seed : 1895ull;
    const bool user_ref = p.reference_pcm && p.reference_samples > 0;
    SynthOutput acc;
    acc.sample_rate = pack.sample_rate;
    std::vector<float> anchor_pcm;
    for (size_t i = 0; i < fragments.size(); ++i) {
        if (stop && stop()) break;
        SynthParams pi = p;
        pi.text = fragments[i];
        pi.seed = base_seed + (uint64_t) i;
        if (i > 0 && !user_ref && !anchor_pcm.empty()) {
            pi.reference_pcm = anchor_pcm.data();
            pi.reference_samples = (int) anchor_pcm.size();
            pi.reference_rate = pack.sample_rate;
            pi.reference_transcript = fragments[0];
        }
        SynthOutput one;
        if (!synthesize_fragment(pi, encode, one, stop, err)) return false;
        if (i == 0) anchor_pcm = one.pcm;
        acc.frames += one.frames;
        acc.latents.insert(acc.latents.end(), one.latents.begin(), one.latents.end());
        acc.pcm.insert(acc.pcm.end(), one.pcm.begin(), one.pcm.end());
        if (stop && stop()) break;
    }
    out = std::move(acc);
    return true;
}

bool Runtime::Impl::synthesize_fragment(const SynthParams& p, const TextEncode& encode, SynthOutput& out,
                                        const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    const bool has_ref_audio = p.reference_pcm && p.reference_samples > 0;
    const uint64_t seed = p.seed != 0 ? p.seed : 1895ull;
    std::vector<float> ref_spk;
    Buf prompt_lat_dev;
    int P = 0;
    uint64_t rng_offset = 0;
    if (has_ref_audio) {
        if (!p.reference_transcript.empty()) {
            if (!prompt_lat_dev.ensure((size_t) 512 * 64 * 4, err)) return false;
            if (!encode_prompt_latent(p.reference_pcm, p.reference_samples, p.reference_rate, seed,
                                      prompt_lat_dev.f(), P, rng_offset, err)) return false;
            if (P > 200) { err = "ming: reference audio is too long for the 512-token cache"; return false; }
        }
        if (!pack.has_campplus) { err = "ming: pack has no CAM++ speaker encoder"; return false; }
        if (!speaker_embed(p.reference_pcm, p.reference_samples, p.reference_rate, ref_spk, err)) return false;
    }
    const bool use_instruct = !p.instruct.empty();
    const std::string speaker_ip = (p.speaker.empty() || lower_str(p.speaker) == "default" ||
                                    lower_str(p.speaker) == "auto") ? std::string() : p.speaker;
    const bool has_speaker = has_ref_audio || use_instruct || !speaker_ip.empty();
    std::string prompt = "Please generate speech based on the following description.\n";
    const std::string lang_line = language_instruction(p.language);
    if (!lang_line.empty()) prompt += lang_line;
    std::string instruction;
    if (use_instruct) {
        if (!p.instruct.empty() && p.instruct[0] == '{') instruction = p.instruct;
        else instruction = structured_caption(p.instruct, speaker_ip);
    } else if (!speaker_ip.empty()) {
        instruction = structured_caption("", speaker_ip);
    }

    auto enc = [&](const std::string& s, std::vector<int>& ids) -> bool {
        std::vector<int32_t> v;
        if (!encode(s, v, err)) return false;
        ids.assign(v.begin(), v.end());
        return true;
    };
    std::vector<int> ids;
    const std::string sys = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    const std::string upre = "<|im_start|>user\n";
    const std::string usuf = "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<int> tmp;
    if (!enc(sys, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    if (!enc(upre, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    if (!enc(prompt, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    if (has_speaker) {
        if (!enc("  speaker_1:", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
        if (!enc("<|vision_start|>", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
        if (!enc("<|vision_pad|>", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
        if (!enc("<|vision_end|>\n", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    }
    const std::string bgm_markers[5] = {"Genre: ", "Mood: ", "Instrument: ", "Theme: ", "Duration: "};
    bool is_bgm = true;
    for (const auto& m : bgm_markers) if (p.text.find(m) == std::string::npos) is_bgm = false;
    if (!is_bgm) { if (!enc(" Text input:\n", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end()); }
    if (P > 0) {
        if (!enc(p.reference_transcript, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    }
    if (!enc(p.text, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    if (!enc(usuf, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    if (!instruction.empty()) {
        if (!enc(instruction, tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
        if (!enc("<|im_end|>", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    }
    if (!enc("<audio>", tmp)) return false; ids.insert(ids.end(), tmp.begin(), tmp.end());
    const int latent_pos = (int) ids.size();
    for (int i = 0; i < P; ++i) ids.push_back(151705);
    int speaker_pos = -1;
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        if (ids[i] == 151652 && ids[i + 1] == 151654) { speaker_pos = (int) i + 1; break; }
    }
    if (has_speaker && speaker_pos < 0) { err = "ming: speaker slot missing from prompt"; return false; }
    const int S = (int) ids.size();
    if (S > kMaxCache - 1) { err = "ming: prompt exceeds the 512-token cache"; return false; }
    const int max_steps = std::min(p.max_new_frames, kMaxCache - S);
    if (max_steps <= 0) { err = "ming: no decode budget left"; return false; }

    Buf ids_dev, embeds, spk_in, spk_row;
    if (!ids_dev.ensure((size_t) S * 4, err) || !embeds.ensure((size_t) S * 896 * 4, err) ||
        !spk_in.ensure(192 * 4, err) || !spk_row.ensure(896 * 4, err)) return false;
    CK(cudaMemcpyAsync(ids_dev.p, ids.data(), (size_t) S * 4, cudaMemcpyHostToDevice, stream));
    {
        dim3 grid((unsigned) S, 8);
        k_gather_embed_f32<<<grid, 128, 0, stream>>>(llm.embed, reinterpret_cast<const int32_t*>(ids_dev.p),
                                                      embeds.f(), S, 896);
    }
    if (has_speaker) {
        if (!ref_spk.empty()) {
            CK(cudaMemcpyAsync(spk_in.p, ref_spk.data(), 192 * 4, cudaMemcpyHostToDevice, stream));
            if (!linear_f32(spk_in.f(), 1, 192, spk_head_w, 896, spk_head_b, spk_row.f(), err)) return false;
            CK(cudaMemcpyAsync(embeds.f() + (size_t) speaker_pos * 896, spk_row.p, 896 * 4,
                               cudaMemcpyDeviceToDevice, stream));
        } else {
            // conditioned tasks without a cloned voice use the protocol's zero speaker row
            k_set_zero_f32<<<1, 256, 0, stream>>>(embeds.f() + (size_t) speaker_pos * 896, 896);
        }
    }
    if (P > 0) {
        if (!aggregator_forward(prompt_lat_dev.f(), P, embeds.f() + (size_t) latent_pos * 896, err)) return false;
    }
    Buf kc, vc, hidden, z_diff, latents_dev, noise_dev, history, next_emb, stop_tmp;
    const int kv_dim = pack.audio_kv * pack.audio_head_dim;
    if (!kc.ensure((size_t) pack.n_layers * kMaxCache * kv_dim * 4, err) ||
        !vc.ensure((size_t) pack.n_layers * kMaxCache * kv_dim * 4, err) ||
        !hidden.ensure((size_t) S * 896 * 4, err) || !z_diff.ensure(896 * 4, err) ||
        !latents_dev.ensure((size_t) max_steps * 64 * 4, err) || !noise_dev.ensure((size_t) max_steps * 64 * 4, err) ||
        !history.ensure(64 * 4, err) || !next_emb.ensure(896 * 4, err)) return false;
    const std::vector<float> noise = ming_noise_stream(seed, max_steps, rng_offset);
    CK(cudaMemcpyAsync(noise_dev.p, noise.data(), noise.size() * 4, cudaMemcpyHostToDevice, stream));
    if (P > 0) CK(cudaMemcpyAsync(history.p, prompt_lat_dev.f() + (size_t) (P - 1) * 64, 64 * 4,
                                  cudaMemcpyDeviceToDevice, stream));
    else k_set_zero_f32<<<1, 64, 0, stream>>>(history.f(), 64);
    if (!qwen_forward(llm, embeds.f(), S, 0, kc.f(), vc.f(), kMaxCache, hidden.f(), err)) return false;
    CK(cudaMemcpyAsync(z_diff.p, hidden.f() + (size_t) (S - 1) * 896, 896 * 4, cudaMemcpyDeviceToDevice, stream));
    int frames = 0;
    bool stopped = false;
    for (int step = 0; step < max_steps; ++step) {
        if (stop && stop()) { stopped = true; break; }
        const float* hist = step == 0 ? history.f() : latents_dev.f() + (size_t) (step - 1) * 64;
        float* out_lat = latents_dev.f() + (size_t) step * 64;
        if (!flow_sample(z_diff.f(), hist, noise_dev.f() + (size_t) step * 64, out_lat, err)) return false;
        ++frames;
        float sp = 0.f;
        if (!stop_prob(z_diff.f(), sp, err)) return false;
        if (sp > 0.5f && step > 3) break;
        if (step + 1 >= max_steps) break;
        if (!aggregator_forward(out_lat, 1, next_emb.f(), err)) return false;
        if (!qwen_forward(llm, next_emb.f(), 1, S + step, kc.f(), vc.f(), kMaxCache, z_diff.f(), err)) return false;
    }
    (void) stopped;
    out.frames = frames;
    out.latents.resize((size_t) frames * 64);
    CK(cudaMemcpyAsync(out.latents.data(), latents_dev.p, out.latents.size() * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    if (!decode_audio(out.latents, frames, out.pcm, err)) return false;
    if (p.trim_silence) trim_trailing_silence(out.pcm, out.sample_rate);
    return true;
}

bool Runtime::Impl::encode_waveform(const float* wav, int samples, const float* noise, int noise_len,
                                    std::vector<float>& latents, std::string& err) {
    if (samples <= 0 || !wav) { err = "ming: empty reference audio"; return false; }
    const int F = (samples + kHop - 1) / kHop;
    const int n_patch = (F + kPatch - 1) / kPatch;
    if (!noise || noise_len < n_patch * 64) { err = "ming: posterior noise too short"; return false; }
    Buf out_dev;
    if (!out_dev.ensure((size_t) n_patch * 64 * 4, err)) return false;
    int got_patch = 0;
    if (!encode_waveform_dev(wav, samples, noise, out_dev.f(), got_patch, err)) return false;
    latents.resize((size_t) n_patch * 64);
    CK(cudaMemcpyAsync(latents.data(), out_dev.p, latents.size() * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return true;
}

bool Runtime::Impl::warmup(std::string& err) {
    if (pack.tiny()) return true;
    SynthParams wp;
    wp.text = "warmup";
    wp.language = "Auto";
    wp.max_new_frames = 2;
    wp.seed = 1895;
    wp.trim_silence = false;
    SynthOutput wo;
    std::string werr;
    auto encode = [](const std::string&, std::vector<int32_t>& ids, std::string&) -> bool {
        ids = {5501, 6923, 8806, 3118, 389, 279, 2701, 4008, 624};
        return true;
    };
    (void) synthesize(wp, encode, wo, [] { return false; }, werr);
    (void) err;
    return true;
}

Runtime::Runtime() : impl_(new Impl) {}
Runtime::~Runtime() = default;

bool Runtime::load(const std::string& pack_path, std::string& err) {
    if (loaded_) return true;
    if (!impl_->init(err)) return false;
    if (!impl_->load_pack(pack_path, err)) return false;
    loaded_ = true;
    sample_rate_ = impl_->pack.sample_rate;
    return true;
}

bool Runtime::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                         std::string& err) {
    if (!loaded_) { err = "ming: model is not loaded"; return false; }
    return impl_->synthesize(p, encode, out, stop, err);
}

bool Runtime::warmup(std::string& err) {
    if (!loaded_) { err = "ming: model is not loaded"; return false; }
    return impl_->warmup(err);
}

bool Runtime::speaker_embedding(const float* pcm, int samples, int rate, std::vector<float>& out, std::string& err) {
    if (!loaded_) { err = "ming: model is not loaded"; return false; }
    return impl_->speaker_embed(pcm, samples, rate, out, err);
}

bool Runtime::encode_waveform(const float* wav, int samples, const float* noise, int noise_len,
                              std::vector<float>& latents, std::string& err) {
    if (!loaded_) { err = "ming: model is not loaded"; return false; }
    return impl_->encode_waveform(wav, samples, noise, noise_len, latents, err);
}

