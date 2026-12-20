// src/models/fireredtts3/synth_instruct.cuh - FireRedTTS3-Instruct voice design, clone and speech edit.
bool Runtime::Impl::synth_instruct(const SynthParams& p, const TextEncode& encode, SynthOutput& out,
                                   const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    if (pack.base()) { err = "fireredtts3: not an instruct pack"; return false; }
    enum Task { TtsClone, VoiceDesign, SemanticEdit, AcousticEdit };
    const bool has_ref = p.reference_pcm && p.reference_samples > 0;
    const std::string inst_trim = trim_copy(p.instruct);
    const bool has_inst = !inst_trim.empty();
    Task task = VoiceDesign;
    if (has_ref) {
        if (!has_inst) {
            task = TtsClone;
        } else {
            const std::string il = lower_copy(p.instruct);
            auto has_any = [&](std::initializer_list<const char*> words) {
                for (const char* w : words)
                    if (il.find(w) != std::string::npos) return true;
                return false;
            };
            if (has_any({"semantic edit", "semantic"})) task = SemanticEdit;
            else if (has_any({"acoustic edit", "acoustic", "speed", "pitch", "volume", "faster", "slower", "louder",
                              "quieter", "prosody", "slowly", "quickly", "loudly", "softly", "tempo", "rhythm", "tone", "emotion", "\xE8\xAF\xAD\xE9\x80\x9F", "\xE9\x9F\xB3\xE9\xAB\x98", "\xE9\x9F\xB3\xE9\x87\x8F", "\xE5\xBF\xAB\xE4\xB8\x80\xE7\x82\xB9", "\xE6\x85\xA2\xE4\xB8\x80\xE7\x82\xB9", "\xE5\xA4\xA7\xE5\xA3\xB0", "\xE5\xB0\x8F\xE5\xA3\xB0"}))
                task = AcousticEdit;
            else
                task = SemanticEdit;
        }
    } else if (!has_inst) {
        err = "fireredtts3: instruct model needs instructions or reference audio";
        return false;
    }
    const bool needs_in = task == SemanticEdit || task == AcousticEdit;
    const bool has_latents_out = task == TtsClone;
    const bool infer_text = task == VoiceDesign || task == SemanticEdit;
    const bool sample_text = task == VoiceDesign;
    const bool need_text = task == TtsClone || task == VoiceDesign;
    if (need_text && p.text.empty()) { err = "fireredtts3: text is empty"; return false; }

    std::vector<float> latents_scaled;
    int P = 0;
    int patches = 0;
    int padded_samples = 0;
    if (has_ref && (task == TtsClone || needs_in)) {
        const int align = pack.downsample_rate * pack.patch_size;
        std::vector<float> padded;
        if (!prepare_prompt_audio(p.reference_pcm, p.reference_samples, p.reference_rate, padded, align, err))
            return false;
        padded_samples = (int) padded.size();
        std::vector<float> lat;
        int n_lat = 0;
        if (!encode_waveform_padded(padded.data(), padded_samples, lat, n_lat, err)) return false;
        if (n_lat % pack.patch_size) { err = "fireredtts3: prompt latent count is not a patch multiple"; return false; }
        P = n_lat;
        patches = P / pack.patch_size;
        latents_scaled.resize(lat.size());
        for (size_t i = 0; i < lat.size(); ++i)
            latents_scaled[i] = host_bf16_round(host_bf16_round(lat[i]) * 0.4f);
    }
    std::string prompt;
    if (task == TtsClone)
        prompt = compose_tts_input(patches, p.reference_transcript, p.text);
    else if (task == VoiceDesign)
        prompt = compose_voice_design_input(p.instruct, p.text);
    else if (task == SemanticEdit)
        prompt = compose_semantic_edit_input(p.instruct, patches);
    else
        prompt = compose_acoustic_edit_input(p.instruct, patches);
    std::vector<int32_t> ids;
    if (!encode(prompt, ids, err)) return false;
    if (ids.empty()) { err = "fireredtts3: prompt is empty"; return false; }
    const int S = (int) ids.size();
    std::vector<int> in_pos, out_pos;
    for (int i = 0; i < S; ++i) {
        if (ids[(size_t) i] == pack.image_pad_id) in_pos.push_back(i);
        if (ids[(size_t) i] == pack.video_pad_id) out_pos.push_back(i);
    }
    if (needs_in && (int) in_pos.size() != patches) {
        err = "fireredtts3: prompt image-pad count does not match input patches";
        return false;
    }
    if (has_latents_out && (int) out_pos.size() != patches) {
        err = "fireredtts3: prompt video-pad count does not match prompt patches";
        return false;
    }
    if (!needs_in && !in_pos.empty()) { err = "fireredtts3: unexpected audio input pad in prompt"; return false; }
    if (!has_latents_out && !out_pos.empty()) { err = "fireredtts3: unexpected audio output pad in prompt"; return false; }

    const int H = bb.H;
    int max_gen_steps = p.max_gen_steps > 0 ? p.max_gen_steps : (p.max_new_frames > 0 ? p.max_new_frames : 400);
    max_gen_steps = std::max(1, std::min(max_gen_steps, 2048));
    const int max_seq = S + (infer_text ? 204 : 0) + max_gen_steps + 8;
    const int kvdim = bb.NKV * bb.HD;
    const float cfg = p.inference_cfg >= 0.f ? p.inference_cfg : (task == TtsClone ? 2.0f : 1.2f);
    const int n_t = p.n_timesteps > 0 ? p.n_timesteps : 10;
    uint64_t seed = p.seed;
    if (seed == 0) seed = task == VoiceDesign ? 2ull : 1234ull;

    Buf ids_dev, embeds, prompt_lat_dev, patch_emb, pos_dev, hidden_all, kc, vc, next_tok_embed, one_hidden;
    Buf logits, cond_ring, dit_cond, cond_dev, hist, xt, x_in, vt, gen_lat, next_embed, stop_out;
    if (!ids_dev.ensure((size_t) S * 4, err) || !embeds.ensure((size_t) S * H * 4, err) ||
        !hidden_all.ensure((size_t) S * H * 4, err) || !kc.ensure((size_t) bb.n_layers * max_seq * kvdim * 4, err) ||
        !vc.ensure((size_t) bb.n_layers * max_seq * kvdim * 4, err) || !next_tok_embed.ensure((size_t) H * 4, err) ||
        !one_hidden.ensure((size_t) H * 4, err) || !logits.ensure((size_t) pack.vocab * 4, err) ||
        !cond_ring.ensure((size_t) 3 * H * 4, err) || !dit_cond.ensure((size_t) 3 * 1024 * 4, err) ||
        !cond_dev.ensure((size_t) 12 * 1024 * 4, err) || !hist.ensure(8 * 64 * 4, err) ||
        !xt.ensure(12 * 64 * 4, err) || !x_in.ensure((size_t) 2 * 12 * 1088 * 4, err) ||
        !vt.ensure((size_t) 2 * 12 * 64 * 4, err) || !gen_lat.ensure((size_t) max_gen_steps * 4 * 64 * 4, err) ||
        !next_embed.ensure((size_t) H * 4, err) || !stop_out.ensure(4, err))
        return false;
    CK(cudaMemcpyAsync(ids_dev.p, ids.data(), (size_t) S * 4, cudaMemcpyHostToDevice, stream));
    k_gather_table_f32<<<dim3((unsigned) S, 1), 256, 0, stream>>>(embed_table, ids_dev.i32(), embeds.f(), S, H);
    if (patches > 0) {
        if (!prompt_lat_dev.ensure((size_t) P * 64 * 4, err) || !patch_emb.ensure((size_t) patches * H * 4, err) ||
            !pos_dev.ensure((size_t) std::max<size_t>(1, needs_in ? in_pos.size() : out_pos.size()) * 4, err))
            return false;
        CK(cudaMemcpyAsync(prompt_lat_dev.p, latents_scaled.data(), (size_t) P * 64 * 4, cudaMemcpyHostToDevice, stream));
        if (!patch_encoder_apply(prompt_lat_dev.f(), P, patch_emb.f(), err)) return false;
        if (needs_in) {
            std::vector<int32_t> p32(in_pos.begin(), in_pos.end());
            CK(cudaMemcpyAsync(pos_dev.p, p32.data(), p32.size() * 4, cudaMemcpyHostToDevice, stream));
            k_scatter_rows_f32<<<dim3((unsigned) patches, 1), 256, 0, stream>>>(
                embeds.f(), patch_emb.f(), pos_dev.i32(), patches, H);
        } else {
            std::vector<int32_t> p32(out_pos.begin(), out_pos.end());
            CK(cudaMemcpyAsync(pos_dev.p, p32.data(), p32.size() * 4, cudaMemcpyHostToDevice, stream));
            k_scatter_rows_f32<<<dim3((unsigned) patches, 1), 256, 0, stream>>>(
                embeds.f(), patch_emb.f(), pos_dev.i32(), patches, H);
        }
    }
    // History initial: last 8 rows of [8 zeros + latents_out] (zero when there is no prompt latents).
    std::vector<float> hist_host(8 * 64, 0.f);
    if (has_latents_out) {
        if (P >= 8)
            std::memcpy(hist_host.data(), latents_scaled.data() + (size_t) (P - 8) * 64, 8 * 64 * 4);
        else
            std::memcpy(hist_host.data() + (size_t) (8 - P) * 64, latents_scaled.data(), (size_t) P * 64 * 4);
    }
    CK(cudaMemcpyAsync(hist.p, hist_host.data(), 8 * 64 * 4, cudaMemcpyHostToDevice, stream));
    CK(cudaMemsetAsync(cond_ring.p, 0, (size_t) 3 * H * 4, stream));

    int pos = 0;
    std::vector<int32_t> text_gen_ids;
    if (infer_text) {
        std::vector<float> logits_host((size_t) pack.vocab);
        int32_t next_token = -1;
        for (int iter = 0; iter < 200; ++iter) {
            const float* hidden_ptr = nullptr;
            if (iter == 0) {
                if (!qwen3_prefill_cached(bb, embeds.f(), S, kc.f(), vc.f(), max_seq, hidden_all.f(), err))
                    return false;
                pos = S;
                hidden_ptr = hidden_all.f() + (size_t) (S - 1) * H;
            } else {
                if (!qwen3_step_cached(bb, next_tok_embed.f(), pos, kc.f(), vc.f(), max_seq, one_hidden.f(), err))
                    return false;
                ++pos;
                hidden_ptr = one_hidden.f();
            }
            if (!linear_f32(hidden_ptr, 1, H, embed_table, pack.vocab, nullptr, logits.f(), err)) return false;
            CK(cudaMemcpyAsync(logits_host.data(), logits.p, (size_t) pack.vocab * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            if (!sample_text) {
                int best = 0;
                float bv = logits_host[0];
                for (int i = 1; i < pack.vocab; ++i) {
                    if (logits_host[(size_t) i] > bv) { bv = logits_host[(size_t) i]; best = i; }
                }
                next_token = best;
            } else {
                const float inv_t = 1.0f / 0.7f;
                std::vector<std::pair<float, int>> top;
                top.reserve(20);
                for (int i = 0; i < pack.vocab; ++i) {
                    const float v = logits_host[(size_t) i] * inv_t;
                    if ((int) top.size() < 20) {
                        top.push_back({v, i});
                        if ((int) top.size() == 20)
                            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    } else if (v > top.back().first) {
                        top.back() = {v, i};
                        for (size_t j = top.size() - 1; j > 0 && top[j].first > top[j - 1].first; --j)
                            std::swap(top[j], top[j - 1]);
                    }
                }
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                float mx = top[0].first;
                double sum = 0.0;
                std::vector<double> pr(top.size());
                for (size_t j = 0; j < top.size(); ++j) {
                    pr[j] = std::exp((double) (top[j].first - mx));
                    sum += pr[j];
                }
                double cum = 0.0;
                size_t keep = 0;
                for (; keep < top.size(); ++keep) {
                    const double pj = pr[keep] / sum;
                    pr[keep] = pj;
                    cum += pj;
                    if (cum >= 0.8) { ++keep; break; }
                }
                double renorm = 0.0;
                for (size_t j = 0; j < keep; ++j) renorm += pr[j];
                std::mt19937_64 rng(seed ^ (0x9E3779B97F4A7C15ull * (uint64_t) (iter + 1)));
                std::uniform_real_distribution<double> uni(0.0, 1.0);
                double draw = uni(rng) * renorm;
                int pick = 0;
                for (size_t j = 0; j < keep; ++j) {
                    draw -= pr[j];
                    if (draw <= 0.0) { pick = (int) j; break; }
                    pick = (int) j;
                }
                next_token = top[(size_t) pick].second;
            }
            k_gather_table_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                embed_table, next_token, next_tok_embed.f(), H);
            if (next_token == pack.text_eot_id) break;
            text_gen_ids.push_back(next_token);
        }
        // Finalize: consume EOT (or last token), then <|sosp|>; audio step 0 consumes <|sosp|> again.
        if (!qwen3_step_cached(bb, next_tok_embed.f(), pos, kc.f(), vc.f(), max_seq, one_hidden.f(), err)) return false;
        ++pos;
        k_gather_table_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
            embed_table, pack.audio_sos_id, next_tok_embed.f(), H);
        if (!qwen3_step_cached(bb, next_tok_embed.f(), pos, kc.f(), vc.f(), max_seq, one_hidden.f(), err)) return false;
        ++pos;
    }
    out.codes = text_gen_ids;

    std::vector<float> t_span((size_t) n_t + 1);
    for (int i = 0; i <= n_t; ++i) {
        const float raw = (float) i / (float) n_t;
        t_span[(size_t) i] = 1.0f - cosf(raw * 0.5f * kPi);
    }
    std::vector<float> cond_host((size_t) 12 * 1024);
    std::vector<float> noise_host(256);
    uint64_t rng_offset = 0;
    int frames = 0;
    for (int step = 0; step < max_gen_steps; ++step) {
        if (stop && stop()) break;
        const float* hidden_base = nullptr;
        const float* hidden_last = nullptr;
        if (infer_text && step == 0) {
            if (!qwen3_step_cached(bb, next_tok_embed.f(), pos, kc.f(), vc.f(), max_seq, one_hidden.f(), err))
                return false;
            ++pos;
            hidden_base = one_hidden.f();
            hidden_last = hidden_base;
        } else if (!infer_text && step == 0) {
            if (!qwen3_prefill_cached(bb, embeds.f(), S, kc.f(), vc.f(), max_seq, hidden_all.f(), err)) return false;
            pos = S;
            hidden_base = hidden_all.f();
            hidden_last = hidden_all.f() + (size_t) (S - 1) * H;
        } else {
            if (!qwen3_step_cached(bb, next_embed.f(), pos, kc.f(), vc.f(), max_seq, one_hidden.f(), err)) return false;
            ++pos;
            hidden_base = one_hidden.f();
            hidden_last = one_hidden.f();
        }
        if (!linear_f32(hidden_last, 1, H, stop_w, 1, stop_b, stop_out.f(), err)) return false;
        float stop_logit = 0.f;
        CK(cudaMemcpyAsync(&stop_logit, stop_out.p, 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        const float stop_score = 1.0f / (1.0f + expf(-stop_logit));
        if (stop_score >= p.stop_threshold && step >= p.min_gen_steps) break;

        int add = 1;
        const float* add_rows = hidden_base;
        if (step == 0 && has_latents_out) {
            add = patches;
            add_rows = hidden_base + (size_t) (S - patches) * H;
        } else if (step == 0 && !infer_text) {
            add_rows = hidden_last;
        }
        if (add >= 3) {
            CK(cudaMemcpyAsync(cond_ring.p, add_rows + (size_t) (add - 3) * H, (size_t) 3 * H * 4,
                               cudaMemcpyDeviceToDevice, stream));
        } else {
            for (int r = 0; r < 3 - add; ++r)
                CK(cudaMemcpyAsync(cond_ring.f() + (size_t) r * H, cond_ring.f() + (size_t) (r + add) * H,
                                   (size_t) H * 4, cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(cond_ring.f() + (size_t) (3 - add) * H, add_rows, (size_t) add * H * 4,
                               cudaMemcpyDeviceToDevice, stream));
        }
        if (!linear_f32(cond_ring.f(), 3, H, dit_head_w, 1024, dit_head_b, dit_cond.f(), err)) return false;
        std::vector<float> dit_cond_host(3 * 1024);
        CK(cudaMemcpyAsync(dit_cond_host.data(), dit_cond.p, 3 * 1024 * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        for (int pc = 0; pc < 3; ++pc)
            for (int r = 0; r < 4; ++r)
                std::memcpy(cond_host.data() + (size_t) (pc * 4 + r) * 1024, dit_cond_host.data() + (size_t) pc * 1024,
                            1024 * 4);
        CK(cudaMemcpyAsync(cond_dev.p, cond_host.data(), cond_host.size() * 4, cudaMemcpyHostToDevice, stream));

        CK(cudaMemcpyAsync(xt.p, hist.p, 8 * 64 * 4, cudaMemcpyDeviceToDevice, stream));
        fill_philox_randn(noise_host.data(), 256, seed, rng_offset, false);
        rng_offset += offset_blocks_increment(256);
        CK(cudaMemcpyAsync(xt.f() + 8 * 64, noise_host.data(), 256 * 4, cudaMemcpyHostToDevice, stream));
        for (int ti = 0; ti < n_t; ++ti) {
            k_pack_dit_input_f32<<<(unsigned) ((2 * 12 * 1088 + 255) / 256), 256, 0, stream>>>(
                x_in.f(), xt.f(), cond_dev.f(), 12, 64, 1024);
            const float t_pair[2] = {t_span[(size_t) ti], t_span[(size_t) ti]};
            if (!dit_forward_dev(x_in.f(), 2, 12, t_pair, vt.f(), err)) return false;
            const float dt = t_span[(size_t) ti + 1] - t_span[(size_t) ti];
            const float* v0 = vt.f() + (size_t) (0 * 12 + 8) * 64;
            const float* v1 = vt.f() + (size_t) (1 * 12 + 8) * 64;
            k_flow_combine_update_f32<<<1, 256, 0, stream>>>(v0, v1, xt.f() + 8 * 64, cfg, dt, 4 * 64);
        }
        const float* one_lat = xt.f() + 8 * 64;
        CK(cudaMemcpyAsync(gen_lat.f() + (size_t) frames * 4 * 64, one_lat, 4 * 64 * 4,
                           cudaMemcpyDeviceToDevice, stream));
        k_history_shift_append_f32<<<1, 256, 0, stream>>>(hist.f(), one_lat, 8, 4, 64);
        if (!patch_encoder_apply(one_lat, 4, next_embed.f(), err)) return false;
        ++frames;
    }

    out.frames = frames;
    out.latents.resize((size_t) frames * 4 * 64);
    if (frames > 0) {
        CK(cudaMemcpyAsync(out.latents.data(), gen_lat.p, out.latents.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
    }
    std::vector<float> dec_lat = has_latents_out ? latents_scaled : std::vector<float>();
    dec_lat.insert(dec_lat.end(), out.latents.begin(), out.latents.end());
    for (float& v : dec_lat) v = v / 0.4f;
    if (!dec_lat.empty()) {
        Buf dec_dev;
        if (!dec_dev.ensure(dec_lat.size() * 4, err)) return false;
        CK(cudaMemcpyAsync(dec_dev.p, dec_lat.data(), dec_lat.size() * 4, cudaMemcpyHostToDevice, stream));
        if (!redae_decode_dev(dec_dev.f(), (int) (dec_lat.size() / 64), out.pcm, err)) return false;
        if (has_latents_out) {
            const int trim = padded_samples;
            if ((int) out.pcm.size() > trim) out.pcm.erase(out.pcm.begin(), out.pcm.begin() + trim);
            else out.pcm.clear();
        }
    }
    return true;
}
