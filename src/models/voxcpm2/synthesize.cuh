// src/models/voxcpm2/synthesize.cuh - the zero-shot and continuation generation pipeline, a direct port of
// VoxCPM2Model._generate + _inference + the trailing VAE decode of generate(). The reference-isolated
// branches (_make_ref_prefix with ref_audio tokens) and the streaming paths are not implemented.

bool Runtime::Impl::synth_impl(const SynthParams& p, const TextEncode& encode, SynthOutput& out,
                               const StopPoll& stop, std::string& err) {
    const uint64_t seed = p.seed ? p.seed : 1986;
    uint64_t philox_offset = 0;
    const int H = pack.hidden, P = pack.patch_size, D = pack.latent_dim, EC = pack.enc_hidden;
    if (p.reference_pcm && p.reference_rate <= 0) {
        err = "voxcpm2: reference sample rate must be positive";
        return false;
    }
    if (p.reference_pcm && p.reference_transcript.empty()) {
        err = "voxcpm2: reference audio without a transcript uses the isolated-ref path, not supported";
        return false;
    }

    // The reference tokenizes through mask_multichar_chinese_tokens: pieces that are multi-character CJK
    // vocab entries become their characters' ids (the pack ships the pair table as voxcpm2.cjk_split).
    std::unordered_map<int32_t, std::vector<int32_t>> remap;
    for (const auto& kv : pack.cjk_split) remap.emplace(kv.first, kv.second);
    auto enc = [&](const std::string& s, std::vector<int32_t>& v, std::string& e) -> bool {
        // HF's spm normalizer puts a leading U+2581 on the whole string; the C++ spm mode maps ' ' to the same
        // space-token id, so a leading space reproduces it.
        if (!encode(" " + s, v, e)) return false;
        std::vector<int32_t> outv;
        outv.reserve(v.size());
        for (int32_t id : v) {
            const auto it = remap.find(id);
            if (it == remap.end() || it->second.empty()) outv.push_back(id);
            else outv.insert(outv.end(), it->second.begin(), it->second.end());
        }
        v.swap(outv);
        return true;
    };

    // ---- token layout (_generate continuation / zero-shot branches)
    std::vector<int32_t> target_ids;
    if (!enc(p.text, target_ids, err) || target_ids.empty()) {
        if (err.empty()) err = "voxcpm2: empty text encoding";
        return false;
    }
    const bool continuation = p.reference_pcm && p.reference_samples > 0;
    std::vector<int32_t> ids;
    if (continuation) {
        if (!enc(p.reference_transcript + p.text, ids, err) || ids.empty()) {
            if (err.empty()) err = "voxcpm2: empty prompt+target encoding";
            return false;
        }
    } else {
        ids = target_ids;
    }
    ids.push_back(pack.audio_start_id);
    const int text_length = (int) ids.size();
    const int max_len =
        std::min((int) ((double) target_ids.size() * 6.0 + 10.0),
                 p.max_gen_steps > 0 ? p.max_gen_steps : p.max_new_frames);

    // ---- prompt latents (continuation): left-padded 16 kHz waveform -> (prompt_patches, 4, 64) rows
    std::vector<float> prompt_rows;
    int prompt_patches = 0;
    if (continuation) {
        std::vector<float> wav16;
        const float* pcm16 = p.reference_pcm;
        int n16 = p.reference_samples;
        if (p.reference_rate != pack.encode_rate) {
            wav16 = core::resample_audio(p.reference_pcm, p.reference_samples, p.reference_rate, pack.encode_rate);
            if (wav16.empty()) { err = "voxcpm2: reference audio resampling failed"; return false; }
            pcm16 = wav16.data();
            n16 = (int) wav16.size();
        }
        std::vector<float> lat;
        int steps = 0;
        if (!encode_waveform_padded(pcm16, n16, lat, steps, err)) return false;
        prompt_patches = steps / P;
        prompt_rows.swap(lat);
    }

    const int T = text_length + prompt_patches;
    if (T + max_len > pack.max_length) {
        err = "voxcpm2: prefill + generated steps exceed the KV arena (" + std::to_string(pack.max_length) + ")";
        return false;
    }

    // audio_feat rows: [zeros(text_length), prompt rows]. LocEnc runs over ALL rows, like the reference.
    std::vector<float> feats((size_t) T * P * D, 0.f);
    if (prompt_patches)
        memcpy(feats.data() + (size_t) text_length * P * D, prompt_rows.data(), prompt_rows.size() * 4);
    Buf feat_dev;  // (T, P, D)
    if (!feat_dev.ensure(feats.size() * 4, err)) return false;
    CK(cudaMemcpyAsync(feat_dev.f(), feats.data(), feats.size() * 4, cudaMemcpyHostToDevice, stream()));

    Buf feat_enc, feat_embed;  // (T, EC) -> (T, H)
    if (!feat_enc.ensure((size_t) T * EC * 4, err) || !feat_embed.ensure((size_t) T * H * 4, err)) return false;
    if (!locenc_rows(feat_dev.f(), T, feat_enc.f(), err)) return false;
    if (!apply_lin(enc_to_lm, feat_enc.f(), T, feat_embed.f(), err)) return false;

    // combined_embed = text_embed on [0, text_length), feat_embed on the audio tail (the masks are
    // complementary 0/1 over contiguous spans, so the multiply-add reduces to two row copies).
    Buf ids_dev, text_emb, combined;
    if (!ids_dev.ensure((size_t) T * 4, err) || !text_emb.ensure((size_t) T * H * 4, err) ||
        !combined.ensure((size_t) T * H * 4, err))
        return false;
    ids.resize((size_t) T, 0);  // token id 0 pads the audio slots
    CK(cudaMemcpyAsync(ids_dev.f(), ids.data(), (size_t) T * 4, cudaMemcpyHostToDevice, stream()));
    k_gather_embed_bf16<<<(unsigned) T, 256, 0, stream()>>>(embed, ids_dev.i32(), text_emb.f(), text_length, H);
    CK(cudaMemcpyAsync(combined.f(), text_emb.f(), (size_t) text_length * H * 4, cudaMemcpyDeviceToDevice,
                       stream()));
    if (prompt_patches)
        CK(cudaMemcpyAsync(combined.f() + (size_t) text_length * H,
                           feat_embed.f() + (size_t) text_length * H, (size_t) prompt_patches * H * 4,
                           cudaMemcpyDeviceToDevice, stream()));

    // ---- base LM prefill (causal, fills the KV arena rows [0, T))
    float* const base_vc = base_kv + (size_t) base_lm.n_layers * kv_layer_stride;
    float* const res_vc = res_kv + (size_t) residual_lm.n_layers * kv_layer_stride;
    Buf enc_out, enc_sel, res_in, res_out;
    if (!enc_out.ensure((size_t) T * H * 4, err) || !enc_sel.ensure((size_t) T * H * 4, err) ||
        !res_in.ensure((size_t) T * 2 * H * 4, err) || !res_out.ensure((size_t) T * H * 4, err))
        return false;
    if (!mcpm_seq(base_lm, combined.f(), 1, T, 1, enc_out.f(), base_kv, base_vc, err)) return false;

    // enc_outputs = FSQ(enc_outputs)*feat_mask + enc_outputs*text_mask -> FSQ rows on the audio tail.
    if (!fsq_apply(enc_out.f(), T, enc_sel.f(), err)) return false;
    CK(cudaMemcpyAsync(enc_sel.f(), enc_out.f(), (size_t) text_length * H * 4, cudaMemcpyDeviceToDevice, stream()));
    const float* lm_hidden = enc_sel.f() + (size_t) (T - 1) * H;

    // residual prefill inputs = fusion(cat(enc_outputs_masked, feat_mask * feat_embed)).
    const dim3 hg((unsigned) std::max(1, (H + 127) / 128), (unsigned) T);
    k_set_zero_f32<<<vox_grid1d((size_t) T * 2 * H), 256, 0, stream()>>>(res_in.f(), (size_t) T * 2 * H);
    k_pack_rows_f32<<<hg, 128, 0, stream()>>>(res_in.f(), enc_sel.f(), 2 * H, 0, 0, H, 0, 0, T, H);
    if (prompt_patches) {
        const dim3 ag((unsigned) std::max(1, (H + 127) / 128), (unsigned) prompt_patches);
        k_pack_rows_f32<<<ag, 128, 0, stream()>>>(res_in.f(), feat_embed.f(), 2 * H, text_length, H, H,
                                                  text_length, 0, prompt_patches, H);
    }
    if (!apply_lin(fusion, res_in.f(), T, res_out.f(), err)) return false;
    if (!mcpm_seq(residual_lm, res_out.f(), 1, T, 1, res_out.f(), res_kv, res_vc, err)) return false;
    const float* residual_hidden = res_out.f() + (size_t) (T - 1) * H;

    // ---- generation loop (_inference lines 1060-1102): patch first, stop before the LM step
    const int context_len = continuation ? std::min(3, prompt_patches) : 0;
    Buf mu, prefix_dev, patch_dev, curr_embed, lm1, res1, res_step_in, dit1k;
    const size_t mu_w = (size_t) H;  // one CFG row: lm_to_dit(1024) + res_to_dit(1024)
    if (!mu.ensure(2 * mu_w * 4, err) || !prefix_dev.ensure((size_t) D * P * 4, err) ||
        !patch_dev.ensure((size_t) D * P * 4, err) || !curr_embed.ensure((size_t) H * 4, err) ||
        !lm1.ensure((size_t) H * 4, err) || !res1.ensure((size_t) H * 4, err) ||
        !res_step_in.ensure((size_t) 2 * H * 4, err) || !dit1k.ensure((size_t) EC * 4, err))
        return false;
    // mu row 1 (the CFG unconditional row) stays zero for the whole run; the t/dt/cond/x rows are
    // rebuilt inside the estimator each call.
    k_set_zero_f32<<<vox_grid1d(mu_w), 256, 0, stream()>>>(mu.f() + mu_w, mu_w);

    // prefix_feat_cond = feat[:, -1]: the last prompt patch (transposed to (64,4)) or zeros.
    std::vector<float> prefix_host((size_t) D * P, 0.f);
    if (prompt_patches)
        for (int c = 0; c < D; ++c)
            for (int q = 0; q < P; ++q)
                prefix_host[(size_t) c * P + q] = prompt_rows[((size_t) (prompt_patches - 1) * P + q) * D + c];
    CK(cudaMemcpyAsync(prefix_dev.f(), prefix_host.data(), prefix_host.size() * 4, cudaMemcpyHostToDevice,
                       stream()));

    // pred_feat_seq seeds with the trailing context patches of the prompt (continuation mode only).
    std::vector<float> patches;  // (context_len + frames, P, D) rows
    for (int c = 0; c < context_len; ++c) {
        const float* row = prompt_rows.data() + (size_t) (prompt_patches - context_len + c) * P * D;
        patches.insert(patches.end(), row, row + (size_t) P * D);
    }

    std::vector<float> host_patch((size_t) D * P);  // single-patch D2H staging
    int frames = 0;
    for (int i = 0; i < max_len; ++i) {
        if (stop && stop()) { err = "voxcpm2: cancelled"; return false; }
        // dit_hidden = cat(lm_to_dit(lm_hidden), res_to_dit(residual_hidden))
        if (!apply_lin(lm_to_dit, lm_hidden, 1, mu.f(), err)) return false;
        if (!apply_lin(res_to_dit, residual_hidden, 1, mu.f() + pack.dit_hidden, err)) return false;
        if (p.debug_capture && i == 0) {  // test parity hook: the prefill hiddens for this first mu
            dbg.assign((size_t) 2 * H + 2 * pack.dit_hidden, 0.f);
            CK(cudaMemcpyAsync(dbg.data(), lm_hidden, (size_t) H * 4, cudaMemcpyDeviceToHost, stream()));
            CK(cudaMemcpyAsync(dbg.data() + H, residual_hidden, (size_t) H * 4, cudaMemcpyDeviceToHost, stream()));
            CK(cudaMemcpyAsync(dbg.data() + 2 * H, mu.f(), (size_t) 2 * pack.dit_hidden * 4,
                               cudaMemcpyDeviceToHost, stream()));
            CK(cudaStreamSynchronize(stream()));
        }
        // CFM sample one patch (64,4), then it becomes the next cond.
        if (!cfm_sample(mu.f(), prefix_dev.f(), seed, &philox_offset, p.n_timesteps, p.inference_cfg,
                        patch_dev.f(), err))
            return false;
        CK(cudaMemcpyAsync(prefix_dev.f(), patch_dev.f(), (size_t) D * P * 4, cudaMemcpyDeviceToDevice, stream()));
        CK(cudaMemcpyAsync(host_patch.data(), patch_dev.f(), (size_t) D * P * 4, cudaMemcpyDeviceToHost, stream()));
        CK(cudaStreamSynchronize(stream()));
        for (int q = 0; q < P; ++q)  // (64,4) -> the (4,64) row-major patch appended to the latent sequence
            for (int c = 0; c < D; ++c) patches.push_back(host_patch[(size_t) c * P + q]);
        ++frames;

        int stop_flag = 0;
        if (!stop_predict(lm_hidden, stop_flag, err)) return false;
        if (i > p.min_gen_steps && stop_flag == 1) break;

        // curr_embed = enc_to_lm(feat_encoder(patch))
        CK(cudaMemcpyAsync(feat_enc.f(), patches.data() + patches.size() - (size_t) P * D, (size_t) P * D * 4,
                           cudaMemcpyHostToDevice, stream()));
        if (!locenc_rows(feat_enc.f(), 1, dit1k.f(), err)) return false;  // (1, EC)
        if (!apply_lin(enc_to_lm, dit1k.f(), 1, curr_embed.f(), err)) return false;

        // lm step at position T + i (the reference's kv_cache.step() counter), then FSQ, then residual.
        if (!mcpm_step(base_lm, curr_embed.f(), T + i, base_kv, base_vc, lm1.f(), err)) return false;
        if (!fsq_apply(lm1.f(), 1, lm1.f(), err)) return false;
        lm_hidden = lm1.f();
        {
            const dim3 h1((unsigned) std::max(1, (H + 127) / 128), 1);
            k_pack_rows_f32<<<h1, 128, 0, stream()>>>(res_step_in.f(), lm1.f(), 2 * H, 0, 0, H, 0, 0, 1, H);
            k_pack_rows_f32<<<h1, 128, 0, stream()>>>(res_step_in.f(), curr_embed.f(), 2 * H, 0, H, H, 0, 0, 1, H);
        }
        if (!apply_lin(fusion, res_step_in.f(), 1, res1.f(), err)) return false;
        if (!mcpm_step(residual_lm, res1.f(), T + i, res_kv, res_vc, res1.f(), err)) return false;
        residual_hidden = res1.f();
    }
    if (frames == 0) { err = "voxcpm2: zero patches generated"; return false; }

    // ---- decode (generate() tail): full latent sequence -> 48 kHz, then drop the context head
    const int total_steps = (int) patches.size() / D;
    std::vector<float> chan_major((size_t) D * total_steps);
    for (int c = 0; c < D; ++c)
        for (int s = 0; s < total_steps; ++s)
            chan_major[(size_t) c * total_steps + s] = patches[(size_t) s * D + c];
    Buf lat_dev;
    if (!lat_dev.ensure(chan_major.size() * 4, err)) return false;
    CK(cudaMemcpyAsync(lat_dev.f(), chan_major.data(), chan_major.size() * 4, cudaMemcpyHostToDevice, stream()));
    std::vector<float> pcm;
    if (!vae_decode_dev(lat_dev.f(), total_steps, pcm, err)) return false;
    const int trim = context_len * P * pack.decode_hop;
    out.codes.clear();
    out.frames = frames;
    out.pcm.assign(pcm.begin() + trim, pcm.end());
    out.latents.assign(patches.begin() + (size_t) context_len * P * D, patches.end());
    return true;
}

Runtime::Runtime() = default;
Runtime::~Runtime() = default;

bool Runtime::load(const std::string& pack_path, std::string& err) {
    loaded_ = false;
    impl_ = std::make_unique<Impl>();
    if (!impl_->init(err) || !impl_->load_pack(pack_path, err)) return false;
    sample_rate_ = impl_->pack.sample_rate;
    latent_dim_ = impl_->pack.latent_dim;
    patch_size_ = impl_->pack.patch_size;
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
    if (!loaded_ || !impl_) { err = "voxcpm2: runtime is not loaded"; return false; }
    return impl_->synth_impl(p, encode, out, stop, err);
}

bool Runtime::encode_waveform(const float* wav, int samples, int rate, std::vector<float>& latents, int& n_latents,
                              std::string& err) {
    if (!loaded_ || !impl_) { err = "voxcpm2: runtime is not loaded"; return false; }
    if (!wav || samples <= 0 || rate <= 0) { err = "voxcpm2: reference audio is empty"; return false; }
    std::vector<float> wav16;
    if (rate != impl_->pack.encode_rate) {
        wav16 = core::resample_audio(wav, samples, rate, impl_->pack.encode_rate);
        if (wav16.empty()) { err = "voxcpm2: reference audio resampling failed"; return false; }
        wav = wav16.data();
        samples = (int) wav16.size();
    }
    return impl_->encode_waveform_padded(wav, samples, latents, n_latents, err);
}

bool Runtime::decode_latents(const float* latents, int steps, std::vector<float>& pcm, std::string& err) {
    if (!loaded_ || !impl_) { err = "voxcpm2: runtime is not loaded"; return false; }
    const int D = impl_->pack.latent_dim;
    std::vector<float> chan_major((size_t) D * steps);
    for (int c = 0; c < D; ++c)
        for (int f = 0; f < steps; ++f) chan_major[(size_t) c * steps + f] = latents[(size_t) f * D + c];
    Buf lat_dev;
    if (!lat_dev.ensure(chan_major.size() * 4, err)) return false;
    CK(cudaMemcpyAsync(lat_dev.f(), chan_major.data(), chan_major.size() * 4, cudaMemcpyHostToDevice,
                       impl_->stream()));
    return impl_->vae_decode_dev(lat_dev.f(), steps, pcm, err);
}

bool Runtime::debug_hiddens(std::vector<float>& lm, std::vector<float>& res, std::vector<float>& dit) const {
    if (!loaded_ || !impl_ || impl_->dbg.size() < 3u * impl_->pack.hidden) return false;
    const size_t H = impl_->pack.hidden;
    lm.assign(impl_->dbg.begin(), impl_->dbg.begin() + H);
    res.assign(impl_->dbg.begin() + H, impl_->dbg.begin() + 2 * H);
    dit.assign(impl_->dbg.begin() + 2 * H, impl_->dbg.end());
    return true;
}
