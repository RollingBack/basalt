// src/models/fireredtts3/synth_base.cuh - FireRedTTS3-Base voice cloning flow.
bool Runtime::Impl::synth_base(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                               std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    if (!pack.base()) { err = "fireredtts3: not a base pack"; return false; }
    if (!p.reference_pcm || p.reference_samples <= 0) {
        err = "fireredtts3: base voice-clone models require reference audio";
        return false;
    }
    if (p.text.empty()) { err = "fireredtts3: text is empty"; return false; }
    const std::string tag = fire_language_tag(p.language, p.text);
    if (tag.empty()) { err = "fireredtts3: unsupported language '" + p.language + "'"; return false; }
    const std::string input_text = tag + "<|sot|>" + p.reference_transcript + p.text + "<|eot|>";
    std::vector<int32_t> ids32;
    if (!encode(input_text, ids32, err)) return false;
    if (ids32.empty()) { err = "fireredtts3: prompt is empty"; return false; }
    const int S_text = (int) ids32.size();
    const int align = pack.downsample_rate * pack.patch_size;
    std::vector<float> padded;
    if (!prepare_prompt_audio(p.reference_pcm, p.reference_samples, p.reference_rate, padded, align, err))
        return false;
    const int padded_samples = (int) padded.size();
    std::vector<float> prompt_latents;
    int P = 0;
    if (!encode_waveform_padded(padded.data(), padded_samples, prompt_latents, P, err)) return false;
    if (P % pack.patch_size) { err = "fireredtts3: prompt latent count is not a patch multiple"; return false; }
    const int prompt_patches = P / pack.patch_size;
    std::vector<float> spk;
    if (!speaker_embed_dev(padded.data(), padded_samples, 24000, spk, err)) return false;
    if (spk.size() != 512) { err = "fireredtts3: speaker embedding is not 512-wide"; return false; }

    const int H = bb.H;
    const int prompt_rows = 1 + S_text + prompt_patches;
    int max_gen_steps = p.max_gen_steps > 0 ? p.max_gen_steps : (p.max_new_frames > 0 ? p.max_new_frames : 400);
    max_gen_steps = std::max(1, std::min(max_gen_steps, 2048));
    const int max_seq = prompt_rows + max_gen_steps + 4;
    const int kvdim = bb.NKV * bb.HD;
    const float cfg = p.inference_cfg >= 0.f ? p.inference_cfg : 2.0f;
    const int n_t = p.n_timesteps > 0 ? p.n_timesteps : 10;
    const uint64_t seed = p.seed != 0 ? p.seed : 1234ull;

    Buf ids_dev, text_emb, spk_in, spk_llm, spk_dit, prompt_lat_dev, patch_prompt, input_embeds, backbone_hidden;
    Buf kc, vc, cond_ring, dit_cond, cond_dev, hist, xt, x_in, vt, gen_lat, one_hidden, next_embed, stop_out;
    if (!ids_dev.ensure((size_t) S_text * 4, err) || !text_emb.ensure((size_t) S_text * H * 4, err) ||
        !spk_in.ensure(512 * 4, err) || !spk_llm.ensure((size_t) H * 4, err) ||
        !spk_dit.ensure(512 * 4, err) || !prompt_lat_dev.ensure((size_t) P * 64 * 4, err) ||
        !patch_prompt.ensure((size_t) prompt_patches * H * 4, err) ||
        !input_embeds.ensure((size_t) prompt_rows * H * 4, err) ||
        !backbone_hidden.ensure((size_t) prompt_rows * H * 4, err) ||
        !kc.ensure((size_t) bb.n_layers * max_seq * kvdim * 4, err) ||
        !vc.ensure((size_t) bb.n_layers * max_seq * kvdim * 4, err) ||
        !cond_ring.ensure((size_t) 3 * H * 4, err) || !dit_cond.ensure((size_t) 3 * 1024 * 4, err) ||
        !cond_dev.ensure((size_t) 12 * 1536 * 4, err) || !hist.ensure(8 * 64 * 4, err) ||
        !xt.ensure(12 * 64 * 4, err) || !x_in.ensure((size_t) 2 * 12 * 1600 * 4, err) ||
        !vt.ensure((size_t) 2 * 12 * 64 * 4, err) ||
        !gen_lat.ensure((size_t) max_gen_steps * 4 * 64 * 4, err) || !one_hidden.ensure((size_t) H * 4, err) ||
        !next_embed.ensure((size_t) H * 4, err) || !stop_out.ensure(4, err))
        return false;
    CK(cudaMemcpyAsync(ids_dev.p, ids32.data(), (size_t) S_text * 4, cudaMemcpyHostToDevice, stream()));
    k_gather_table_f32<<<dim3((unsigned) S_text, 1), 256, 0, stream()>>>(
        embed_table, ids_dev.i32(), text_emb.f(), S_text, H);
    CK(cudaMemcpyAsync(spk_in.p, spk.data(), 512 * 4, cudaMemcpyHostToDevice, stream()));
    if (!linear_f32(spk_in.f(), 1, 512, spk_llm_w, H, spk_llm_b, spk_llm.f(), err)) return false;
    if (!linear_f32(spk_in.f(), 1, 512, spk_dit_w, 512, spk_dit_b, spk_dit.f(), err)) return false;
    CK(cudaMemcpyAsync(prompt_lat_dev.p, prompt_latents.data(), (size_t) P * 64 * 4, cudaMemcpyHostToDevice, stream()));
    if (!patch_encoder_apply(prompt_lat_dev.f(), P, patch_prompt.f(), err)) return false;
    size_t ro = 0;
    CK(cudaMemcpyAsync(input_embeds.f() + ro * H, spk_llm.f(), (size_t) H * 4, cudaMemcpyDeviceToDevice, stream()));
    ++ro;
    CK(cudaMemcpyAsync(input_embeds.f() + ro * H, text_emb.f(), (size_t) S_text * H * 4, cudaMemcpyDeviceToDevice, stream()));
    ro += (size_t) S_text;
    CK(cudaMemcpyAsync(input_embeds.f() + ro * H, patch_prompt.f(), (size_t) prompt_patches * H * 4,
                       cudaMemcpyDeviceToDevice, stream()));

    // Initial history = last 8 rows of [8 zero rows + prompt_latents].
    std::vector<float> hist_host(8 * 64, 0.f);
    if (P >= 8)
        std::memcpy(hist_host.data(), prompt_latents.data() + (size_t) (P - 8) * 64, 8 * 64 * 4);
    else
        std::memcpy(hist_host.data() + (size_t) (8 - P) * 64, prompt_latents.data(), (size_t) P * 64 * 4);
    CK(cudaMemcpyAsync(hist.p, hist_host.data(), 8 * 64 * 4, cudaMemcpyHostToDevice, stream()));
    std::vector<float> spk_dit_host(512);
    CK(cudaMemcpyAsync(spk_dit_host.data(), spk_dit.p, 512 * 4, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    CK(cudaMemsetAsync(cond_ring.p, 0, (size_t) 3 * H * 4, stream()));

    std::vector<float> t_span((size_t) n_t + 1);
    for (int i = 0; i <= n_t; ++i) {
        const float raw = (float) i / (float) n_t;
        const float ang = raw * 0.5f * kPi;
        t_span[(size_t) i] = 1.0f - cosf(ang);
    }
    std::vector<float> cond_host((size_t) 12 * 1536);
    std::vector<float> noise_host(256);
    uint64_t rng_offset = 0;
    int frames = 0;
    int pos = 0;
    for (int step = 0; step < max_gen_steps; ++step) {
        if (stop && stop()) break;
        const float* hidden_base = nullptr;
        const float* hidden_last = nullptr;
        if (step == 0) {
            if (!qwen3_prefill_cached(bb, input_embeds.f(), prompt_rows, kc.f(), vc.f(), max_seq,
                                      backbone_hidden.f(), err))
                return false;
            pos = prompt_rows;
            hidden_base = backbone_hidden.f();
            hidden_last = backbone_hidden.f() + (size_t) (prompt_rows - 1) * H;
        } else {
            if (!qwen3_step_cached(bb, next_embed.f(), pos, kc.f(), vc.f(), max_seq, one_hidden.f(), err)) return false;
            ++pos;
            hidden_base = one_hidden.f();
            hidden_last = one_hidden.f();
        }
        if (!linear_f32(hidden_last, 1, H, stop_w, 1, stop_b, stop_out.f(), err)) return false;
        float stop_logit = 0.f;
        CK(cudaMemcpyAsync(&stop_logit, stop_out.p, 4, cudaMemcpyDeviceToHost, stream()));
        CK(cudaStreamSynchronize(stream()));
        const float stop_score = 1.0f / (1.0f + expf(-stop_logit));
        if (stop_score >= p.stop_threshold && step >= p.min_gen_steps) break;

        const int add = step == 0 ? prompt_patches : 1;
        const float* add_rows = step == 0 ? hidden_base + (size_t) (prompt_rows - prompt_patches) * H : hidden_base;
        if (add >= 3) {
            CK(cudaMemcpyAsync(cond_ring.p, add_rows + (size_t) (add - 3) * H, (size_t) 3 * H * 4,
                               cudaMemcpyDeviceToDevice, stream()));
        } else {
            for (int r = 0; r < 3 - add; ++r)
                CK(cudaMemcpyAsync(cond_ring.f() + (size_t) r * H, cond_ring.f() + (size_t) (r + add) * H,
                                   (size_t) H * 4, cudaMemcpyDeviceToDevice, stream()));
            CK(cudaMemcpyAsync(cond_ring.f() + (size_t) (3 - add) * H, add_rows, (size_t) add * H * 4,
                               cudaMemcpyDeviceToDevice, stream()));
        }
        if (!linear_f32(cond_ring.f(), 3, H, dit_head_w, 1024, dit_head_b, dit_cond.f(), err)) return false;
        std::vector<float> dit_cond_host(3 * 1024);
        CK(cudaMemcpyAsync(dit_cond_host.data(), dit_cond.p, 3 * 1024 * 4, cudaMemcpyDeviceToHost, stream()));
        CK(cudaStreamSynchronize(stream()));
        for (int pc = 0; pc < 3; ++pc) {
            for (int r = 0; r < 4; ++r) {
                const int row = pc * 4 + r;
                std::memcpy(cond_host.data() + (size_t) row * 1536, dit_cond_host.data() + (size_t) pc * 1024,
                            1024 * 4);
                std::memcpy(cond_host.data() + (size_t) row * 1536 + 1024, spk_dit_host.data(), 512 * 4);
            }
        }
        CK(cudaMemcpyAsync(cond_dev.p, cond_host.data(), cond_host.size() * 4, cudaMemcpyHostToDevice, stream()));

        CK(cudaMemcpyAsync(xt.p, hist.p, 8 * 64 * 4, cudaMemcpyDeviceToDevice, stream()));
        fill_philox_randn(noise_host.data(), 256, seed, rng_offset, false);
        rng_offset += offset_blocks_increment(256);
        CK(cudaMemcpyAsync(xt.f() + 8 * 64, noise_host.data(), 256 * 4, cudaMemcpyHostToDevice, stream()));
        for (int ti = 0; ti < n_t; ++ti) {
            k_pack_dit_input_f32<<<(unsigned) ((2 * 12 * 1600 + 255) / 256), 256, 0, stream()>>>(
                x_in.f(), xt.f(), cond_dev.f(), 12, 64, 1536);
            const float t_pair[2] = {t_span[(size_t) ti], t_span[(size_t) ti]};
            if (!dit_forward_dev(x_in.f(), 2, 12, t_pair, vt.f(), err)) return false;
            const float dt = t_span[(size_t) ti + 1] - t_span[(size_t) ti];
            const float* v0 = vt.f() + (size_t) (0 * 12 + 8) * 64;
            const float* v1 = vt.f() + (size_t) (1 * 12 + 8) * 64;
            k_flow_combine_update_f32<<<1, 256, 0, stream()>>>(v0, v1, xt.f() + 8 * 64, cfg, dt, 4 * 64);
        }
        const float* one_lat = xt.f() + 8 * 64;
        CK(cudaMemcpyAsync(gen_lat.f() + (size_t) frames * 4 * 64, one_lat, 4 * 64 * 4,
                           cudaMemcpyDeviceToDevice, stream()));
        k_history_shift_append_f32<<<1, 256, 0, stream()>>>(hist.f(), one_lat, 8, 4, 64);
        if (!patch_encoder_apply(one_lat, 4, next_embed.f(), err)) return false;
        ++frames;
    }

    out.frames = frames;
    out.latents.resize((size_t) frames * 4 * 64);
    if (frames > 0) {
        CK(cudaMemcpyAsync(out.latents.data(), gen_lat.p, out.latents.size() * 4, cudaMemcpyDeviceToHost, stream()));
        CK(cudaStreamSynchronize(stream()));
    }
    std::vector<float> all_lat = prompt_latents;
    all_lat.insert(all_lat.end(), out.latents.begin(), out.latents.end());
    if (!all_lat.empty()) {
        Buf all_dev;
        if (!all_dev.ensure(all_lat.size() * 4, err)) return false;
        CK(cudaMemcpyAsync(all_dev.p, all_lat.data(), all_lat.size() * 4, cudaMemcpyHostToDevice, stream()));
        if (!redae_decode_dev(all_dev.f(), P + frames * 4, out.pcm, err)) return false;
        if ((int) out.pcm.size() > padded_samples)
            out.pcm.erase(out.pcm.begin(), out.pcm.begin() + padded_samples);
        else
            out.pcm.clear();
    }
    return true;
}
