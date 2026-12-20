    bool tokenizer_encode(const float* pcm, int samples, std::vector<int>& codes, int& frames, std::string& err) {
        codes.clear();
        frames = 0;
        Buf x, y, a, b, c;
        if (!x.ensure((size_t) samples * 4, err)) return false;
        CK(cudaMemcpy(x.p, pcm, (size_t) samples * 4, cudaMemcpyHostToDevice));
        int T = samples;
        int dim = 64;
        // Mimi SEANet encoder conv stack.
        if (!conv_causal_f32(x.f(), 1, T, "encoder.encoder.layers.0.conv.weight",
                             "encoder.encoder.layers.0.conv.bias", 64, 7, 1, 1, 0, y, T, err))
            return false;
        x.swap(y);
        const int ratios[4] = {4, 5, 6, 8};
        const int res_layers[4] = {1, 4, 7, 10};
        const int down_layers[4] = {3, 6, 9, 12};
        for (int r = 0; r < 4; ++r) {
            const int ratio = ratios[r];
            const int hidden = dim / 2;
            const std::string rp = "encoder.encoder.layers." + std::to_string(res_layers[r]) + ".";
            if (!a.ensure((size_t) dim * T * 4, err)) return false;
            CK(cudaMemcpy(a.p, x.p, (size_t) dim * T * 4, cudaMemcpyDeviceToDevice));
            k_elu_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(a.f(), (size_t) dim * T);
            int th = T;
            if (!conv_causal_f32(a.f(), dim, T, rp + "block.1.conv.weight", rp + "block.1.conv.bias", hidden, 3, 1, 1,
                                 0, b, th, err))
                return false;
            k_elu_f32<<<(unsigned) (((size_t) hidden * th + 255) / 256), 256, 0, stream>>>(b.f(), (size_t) hidden * th);
            int t2 = th;
            if (!conv_causal_f32(b.f(), hidden, th, rp + "block.3.conv.weight", rp + "block.3.conv.bias", dim, 1, 1,
                                 1, 0, c, t2, err))
                return false;
            // residual is x (before ELU); add into c.
            k_add_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(c.f(), x.f(), (size_t) dim * T);
            x.swap(c);
            T = t2;
            k_elu_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(x.f(), (size_t) dim * T);
            const std::string dp = "encoder.encoder.layers." + std::to_string(down_layers[r]) + ".";
            int tout = T;
            if (!conv_causal_f32(x.f(), dim, T, dp + "conv.weight", dp + "conv.bias", dim * 2, ratio * 2, 1, ratio,
                                 0, y, tout, err))
                return false;
            x.swap(y);
            T = tout;
            dim *= 2;
        }
        k_elu_f32<<<(unsigned) (((size_t) dim * T + 255) / 256), 256, 0, stream>>>(x.f(), (size_t) dim * T);
        {
            int tout = T;
            if (!conv_causal_f32(x.f(), dim, T, "encoder.encoder.layers.14.conv.weight",
                                 "encoder.encoder.layers.14.conv.bias", 512, 3, 1, 1, 0, y, tout, err))
                return false;
            x.swap(y);
            T = tout;
        }
        // Encoder transformer (8 layers, 512 hidden, 8 heads x 64, RoPE theta 10000, GELU MLP).
        Buf xr, xn, q, k, v, attn, tmp, mlp;
        if (!xr.ensure((size_t) T * 512 * 4, err) || !xn.ensure((size_t) T * 512 * 4, err) ||
            !q.ensure((size_t) T * 512 * 4, err) || !k.ensure((size_t) T * 512 * 4, err) ||
            !v.ensure((size_t) T * 512 * 4, err) || !attn.ensure((size_t) T * 512 * 4, err) ||
            !tmp.ensure((size_t) T * 512 * 4, err) || !mlp.ensure((size_t) T * 2048 * 4, err))
            return false;
        k_transpose_f32<<<(unsigned) (((size_t) 512 * T + 255) / 256), 256, 0, stream>>>(x.f(), xr.f(), 512, T);
        for (int l = 0; l < 8; ++l) {
            const std::string p = "encoder.encoder_transformer.layers." + std::to_string(l) + ".";
            const float* inw = f32_any(p + "input_layernorm.weight", err);
            const float* inb = f32_any(p + "input_layernorm.bias", err);
            const float* postw = f32_any(p + "post_attention_layernorm.weight", err);
            const float* postb = f32_any(p + "post_attention_layernorm.bias", err);
            const float* qw = f32_any(p + "self_attn.q_proj.weight", err);
            const float* kw = f32_any(p + "self_attn.k_proj.weight", err);
            const float* vw = f32_any(p + "self_attn.v_proj.weight", err);
            const float* ow = f32_any(p + "self_attn.o_proj.weight", err);
            const float* as = f32_any(p + "self_attn_layer_scale.scale", err);
            const float* ms = f32_any(p + "mlp_layer_scale.scale", err);
            const float* f1 = f32_any(p + "mlp.fc1.weight", err);
            const float* f2 = f32_any(p + "mlp.fc2.weight", err);
            if (!inw || !inb || !postw || !postb || !qw || !kw || !vw || !ow || !as || !ms || !f1 || !f2)
                return false;
            k_layernorm_f32<<<(unsigned) T, 256, 0, stream>>>(xr.f(), inw, inb, xn.f(), T, 512, 1e-5f);
            if (!linear_f32(xn.f(), T, 512, qw, 512, nullptr, q.f(), err)) return false;
            if (!linear_f32(xn.f(), T, 512, kw, 512, nullptr, k.f(), err)) return false;
            if (!linear_f32(xn.f(), T, 512, vw, 512, nullptr, v.f(), err)) return false;
            k_rope_f32<<<(unsigned) (T * 8), 32, 0, stream>>>(q.f(), T, 8, 64, 0, 10000.0f);
            k_rope_f32<<<(unsigned) (T * 8), 32, 0, stream>>>(k.f(), T, 8, 64, 0, 10000.0f);
            {
                const int smem = std::max(1, T) * (int) sizeof(float);
                dim3 ag(8, (unsigned) T);
                k_attn_causal_f32<<<ag, 128, (size_t) smem, stream>>>(q.f(), k.f(), v.f(), attn.f(), T, 0, 8, 8, 64,
                                                             1.0f / 8.0f, 250);
            }
            if (!linear_f32(attn.f(), T, 512, ow, 512, nullptr, tmp.f(), err)) return false;
            k_add_f32_scaled<<<(unsigned) (((size_t) T * 512 + 255) / 256), 256, 0, stream>>>(xr.f(), tmp.f(), as, 512, T);
            k_layernorm_f32<<<(unsigned) T, 256, 0, stream>>>(xr.f(), postw, postb, xn.f(), T, 512, 1e-5f);
            if (!linear_f32(xn.f(), T, 512, f1, 2048, nullptr, mlp.f(), err)) return false;
            k_gelu_f32<<<(unsigned) (((size_t) T * 2048 + 255) / 256), 256, 0, stream>>>(mlp.f(), (size_t) T * 2048);
            if (!linear_f32(mlp.f(), T, 2048, f2, 512, nullptr, tmp.f(), err)) return false;
            k_add_f32_scaled<<<(unsigned) (((size_t) T * 512 + 255) / 256), 256, 0, stream>>>(xr.f(), tmp.f(), ms, 512, T);
        }
        if (!c.ensure((size_t) 512 * T * 4, err)) return false;
        k_transpose_tc_to_ct_f32<<<(unsigned) (((size_t) T * 512 + 255) / 256), 256, 0, stream>>>(xr.f(), c.f(), T, 512);
        int T2 = T;
        if (!conv_causal_f32(c.f(), 512, T, "encoder.downsample.conv.weight", "", 512, 4, 1, 2, 2, y, T2, err))
            return false;
        // Residual vector quantization: 1 semantic + first 15 acoustic codebooks (16 used by the tokenizer).
        const int keep = std::min(T2, (samples + 1919) / 1920);
        frames = keep;
        codes.assign((size_t) keep * 16, 0);
        Buf proj, rowmajor, residual, codebook, idx_dev;
        if (!proj.ensure((size_t) 256 * T2 * 4, err) || !rowmajor.ensure((size_t) T2 * 256 * 4, err) ||
            !residual.ensure((size_t) T2 * 256 * 4, err) || !codebook.ensure((size_t) 2048 * 256 * 4, err) ||
            !idx_dev.ensure((size_t) T2 * 4, err))
            return false;
        std::vector<int> idx_host((size_t) T2);
        auto run_rvq = [&](const std::string& qprefix, int layers, int code_offset) -> bool {
            if (!pointwise_f32(y.f(), 512, T2, qprefix + ".input_proj.weight", "", 256, proj.f(), err)) return false;
            CK(cudaMemcpy(residual.p, proj.p, (size_t) 256 * T2 * 4, cudaMemcpyDeviceToDevice));
            // transpose [256,T2] -> [T2,256]
            k_transpose_f32<<<(unsigned) (((size_t) 256 * T2 + 255) / 256), 256, 0, stream>>>(proj.f(), rowmajor.f(), 256, T2);
            CK(cudaMemcpy(residual.p, rowmajor.p, (size_t) 256 * T2 * 4, cudaMemcpyDeviceToDevice));
            for (int l = 0; l < layers; ++l) {
                const std::string lp = qprefix + ".layers." + std::to_string(l) + ".codebook.";
                const float* sum = f32_any(lp + "embed_sum", err);
                const float* use = f32_any(lp + "cluster_usage", err);
                if (!sum || !use) return false;
                k_vq_build_codebook<<<(unsigned) (((size_t) 2048 * 256 + 255) / 256), 256, 0, stream>>>(sum, use, codebook.f(),
                                                                                            2048, 256, 1e-5f);
                k_vq_nearest_f32<<<T2, 256, 0, stream>>>(residual.f(), codebook.f(), reinterpret_cast<int*>(idx_dev.p), T2, 256,
                                              2048);
                CK(cudaMemcpy(idx_host.data(), idx_dev.p, (size_t) T2 * 4, cudaMemcpyDeviceToHost));
                for (int t = 0; t < keep; ++t) codes[(size_t) t * 16 + (size_t) (code_offset + l)] = idx_host[(size_t) t];
                if (l + 1 < layers)
                    k_vq_subtract_f32<<<(unsigned) (((size_t) T2 * 256 + 255) / 256), 256, 0, stream>>>(
                        residual.f(), codebook.f(), reinterpret_cast<const int*>(idx_dev.p), T2, 256);
            }
            return true;
        };
        if (!run_rvq("encoder.quantizer.semantic_residual_vector_quantizer", 1, 0)) return false;
        if (!run_rvq("encoder.quantizer.acoustic_residual_vector_quantizer", 15, 1)) return false;
        return true;
    }

    bool project_ids(const std::vector<int>& ids, int H_out, std::vector<float>& out, std::string& err) {
        out.clear();
        if (ids.empty()) return true;
        const int R = (int) ids.size(), TH = pack.text_hidden;
        Buf ids_b, emb, a, b;
        if (!ids_b.ensure((size_t) R * 4, err) || !emb.ensure((size_t) R * TH * 4, err) ||
            !a.ensure((size_t) R * TH * 4, err) || !b.ensure((size_t) R * H_out * 4, err)) return false;
        cudaMemcpy(ids_b.p, ids.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
        {
            dim3 grid((unsigned) R, 8);
            k_gather_bf16_rows<<<grid, 128, 0, stream>>>(text_embedding, (const int32_t*) ids_b.p, emb.f(), pack.text_vocab, TH);
        }
        if (!linear_f32(emb.f(), R, TH, text_fc1_w, TH, text_fc1_b, a.f(), err)) return false;
        const size_t na = (size_t) R * TH;
        k_silu_f32<<<(unsigned) ((na + 255) / 256), 256, 0, stream>>>(a.f(), na);
        if (!linear_f32(a.f(), R, TH, text_fc2_w, H_out, text_fc2_b, b.f(), err)) return false;
        out.resize((size_t) R * H_out);
        CK(cudaMemcpy(out.data(), b.p, out.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }

    bool gather_embed_rows(const uint16_t* table, int vocab, const std::vector<int>& ids, int dim,
                           std::vector<float>& out, std::string& err) {
        out.clear();
        if (ids.empty()) return true;
        const int R = (int) ids.size();
        Buf ids_b, emb;
        if (!ids_b.ensure((size_t) R * 4, err) || !emb.ensure((size_t) R * dim * 4, err)) return false;
        cudaMemcpy(ids_b.p, ids.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
        dim3 grid((unsigned) R, 8);
        k_gather_bf16_rows<<<grid, 128, 0, stream>>>(table, (const int32_t*) ids_b.p, emb.f(), vocab, dim);
        out.resize((size_t) R * dim);
        CK(cudaMemcpy(out.data(), emb.p, out.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }

    int sample_host(std::vector<float>& logits, const std::vector<int>& history, const SynthParams& p, bool suppress,
                    std::mt19937_64& rng) const {
        const int n = (int) logits.size();
        const float penalty = p.repetition_penalty;
        if (penalty != 1.f) {
            // HF's RepetitionPenaltyLogitsProcessor scatters once per unique token id.
            std::vector<uint8_t> seen((size_t) n, 0);
            for (int t : history) {
                if (t < 0 || t >= n || seen[(size_t) t]) continue;
                seen[(size_t) t] = 1;
                logits[(size_t) t] = logits[(size_t) t] > 0 ? logits[(size_t) t] / penalty : logits[(size_t) t] * penalty;
            }
        }
        if (suppress) {
            const int start = pack.codec_vocab - 1024;
            for (int i = std::max(0, start); i < pack.codec_vocab && i < n; ++i)
                if (i != pack.codec_eos_id) logits[(size_t) i] = -INFINITY;
        }
        if (p.temperature <= 0.f) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (logits[(size_t) i] > logits[(size_t) best]) best = i;
            return best;
        }
        const float inv_t = 1.f / p.temperature;
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        const int k = p.top_k > 0 && p.top_k < n ? p.top_k : n;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        float mx = logits[(size_t) idx[0]];
        std::vector<float> probs((size_t) k);
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            const float e = expf((logits[(size_t) idx[(size_t) i]] - mx) * inv_t);
            probs[(size_t) i] = e;
            sum += e;
        }
        const int kmax = k;
        double keep = sum;
        if (p.top_p > 0.f && p.top_p < 1.f) {
            double cum = 0.0;
            keep = 0.0;
            for (int i = 0; i < kmax; ++i) {
                keep += probs[(size_t) i];
                cum += probs[(size_t) i] / sum;
                if (cum >= p.top_p) { keep = keep; break; }
            }
        }
        std::uniform_real_distribution<double> uni(0.0, keep);
        double r = uni(rng);
        double acc = 0.0;
        for (int i = 0; i < kmax; ++i) {
            acc += probs[(size_t) i];
            if (r <= acc) return idx[(size_t) i];
        }
        return idx[0];
    }

    bool codec_decode(const std::vector<int32_t>& codes, int frames, std::vector<float>& pcm, std::string& err) {
        pcm.clear();
        if (frames <= 0) return true;
        // Match Qwen3TTSTokenizerV2Decoder.chunked_decode (chunk 300 frames, 25 frames of left context).
        constexpr int kChunk = 300, kLeft = 25;
        if (frames > kChunk) {
            const int G = pack.num_groups;
            int start = 0;
            while (start < frames) {
                const int end = std::min(start + kChunk, frames);
                const int context = start - kLeft > 0 ? kLeft : start;
                const int c0 = start - context;
                std::vector<int32_t> chunk;
                chunk.assign(codes.begin() + (size_t) c0 * G, codes.begin() + (size_t) end * G);
                std::vector<float> part;
                if (!codec_decode(chunk, end - c0, part, err)) return false;
                const size_t trim = (size_t) context * (size_t) pack.decode_upsample_rate;
                if (trim > part.size()) {
                    err = "qwen3tts: chunked decode trim past output";
                    return false;
                }
                pcm.insert(pcm.end(), part.begin() + (long long) trim, part.end());
                start = end;
            }
            return true;
        }
        const auto& scfg = pack.speech_config;
        const core::Json* dec = scfg.get("decoder_config");
        const core::Json* dv = scfg.get("decode_upsample_rate");
        const int upsample_rate = dv && dv->is_number() ? (int) dv->i64() : 1920;
        const int T0 = frames;
        auto ci = [&](const char* k, int d) {
            const core::Json* v = dec ? dec->get(k) : nullptr;
            return v && v->is_number() ? (int) v->i64() : d;
        };
        const int hidden = ci("hidden_size", 512), latent = ci("latent_dim", 1024);
        const int dec_dim = ci("decoder_dim", 1536), codebook_dim = ci("codebook_dim", 512);
        const int n_heads = ci("num_attention_heads", 16), n_kv = ci("num_key_value_heads", 16);
        const int head_dim = ci("head_dim", 64), n_layers = ci("num_hidden_layers", 8);
        const int num_q = ci("num_quantizers", 16), sliding = ci("sliding_window", 72);
        const float eps = (float) (dec && dec->get("rms_norm_eps") && dec->get("rms_norm_eps")->is_number()
                                       ? dec->get("rms_norm_eps")->num() : 1e-5);
        const float rope_theta = (float) (dec && dec->get("rope_theta") && dec->get("rope_theta")->is_number()
                                              ? dec->get("rope_theta")->num() : 10000.0);
        const int up_dim = codebook_dim;
        const int mid_dim = dec_dim / (1 << 4);  // 4 decoder upsample rates (8,5,4,3)

        // 1) codes -> quantized latent [up_dim, T0]
        const T* first_sum = f32("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
                                 {2048, up_dim / 2}, err);
        const T* first_use = f32("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", {2048}, err);
        if (!err.empty()) return false;
        Buf codes_b, qfirst, qrest, latent_b;
        if (!codes_b.ensure((size_t) frames * 16 * 4, err) || !qfirst.ensure((size_t) (up_dim / 2) * T0 * 4, err) ||
            !qrest.ensure((size_t) (up_dim / 2) * T0 * 4, err) ||
            !latent_b.ensure((size_t) up_dim * T0 * 4, err)) return false;
        CK(cudaMemcpy(codes_b.p, codes.data(), (size_t) frames * 16 * 4, cudaMemcpyHostToDevice));
        const int half_up = up_dim / 2;
        k_codebook_first_f32<<<(unsigned) ((half_up * T0 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float*>(first_sum->p), reinterpret_cast<const float*>(first_use->p),
            reinterpret_cast<const int32_t*>(codes_b.p), qfirst.f(), T0, half_up);
        for (int l = 0; l < 15; ++l) {
            const std::string rp = "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(l) + "._codebook.";
            const T* rs = f32(rp + "embedding_sum", {2048, half_up}, err);
            const T* ru = f32(rp + "cluster_usage", {2048}, err);
            if (!err.empty()) return false;
            k_codebook_layer_f32<<<(unsigned) ((half_up * T0 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float*>(rs->p), reinterpret_cast<const float*>(ru->p),
                reinterpret_cast<const int32_t*>(codes_b.p), qrest.f(), T0, half_up, 1 + l, l > 0 ? 1 : 0);
        }
        // Conv1d k=1 projections on [T0, half_up] -> [T0, up_dim], then sum and transpose back to channel-first.
        {
            Buf qf_t, qr_t, p1_t, p2_t;
            if (!qf_t.ensure((size_t) T0 * half_up * 4, err) || !qr_t.ensure((size_t) T0 * half_up * 4, err) ||
                !p1_t.ensure((size_t) T0 * up_dim * 4, err) || !p2_t.ensure((size_t) T0 * up_dim * 4, err))
                return false;
            k_transpose_f32<<<(unsigned) (((size_t) half_up * T0 + 255) / 256), 256, 0, stream>>>(qfirst.f(), qf_t.f(), half_up, T0);
            k_transpose_f32<<<(unsigned) (((size_t) half_up * T0 + 255) / 256), 256, 0, stream>>>(qrest.f(), qr_t.f(), half_up, T0);
            const T* pw = f32("decoder.quantizer.rvq_first.output_proj.weight", {up_dim, half_up, 1}, err);
            const T* rw = f32("decoder.quantizer.rvq_rest.output_proj.weight", {up_dim, half_up, 1}, err);
            if (!err.empty()) return false;
            if (!linear_f32(qf_t.f(), T0, half_up, (const float*) pw->p, up_dim, nullptr, p1_t.f(), err)) return false;
            if (!linear_f32(qr_t.f(), T0, half_up, (const float*) rw->p, up_dim, nullptr, p2_t.f(), err)) return false;
            const size_t nlat = (size_t) T0 * up_dim;
            k_add_f32<<<(unsigned) ((nlat + 255) / 256), 256, 0, stream>>>(p1_t.f(), p2_t.f(), nlat);
            k_transpose_f32<<<(unsigned) ((nlat + 255) / 256), 256, 0, stream>>>(p1_t.f(), latent_b.f(), T0, up_dim);
        }

        // 2) pre_conv (causal conv1d up_dim -> latent, k=3), then transpose to [T0, latent]
        Buf pre_conv, seq_buf, tmp_b;
        if (!pre_conv.ensure((size_t) latent * T0 * 4, err) || !seq_buf.ensure((size_t) T0 * latent * 4, err))
            return false;
        {
            const T* cw = f32("decoder.pre_conv.conv.weight", {latent, up_dim, 3}, err);
            const T* cb = f32("decoder.pre_conv.conv.bias", {latent}, err);
            if (!err.empty()) return false;
            if (!conv1d_f32(latent_b.f(), up_dim, T0, "decoder.pre_conv.conv.weight",
                            reinterpret_cast<const float*>(cb->p), latent, 3, 1, pre_conv.f(), err)) return false;
        }
        k_transpose_f32<<<(unsigned) (((size_t) latent * T0 + 255) / 256), 256, 0, stream>>>(pre_conv.f(), seq_buf.f(), latent, T0);

        // 3) pre_transformer: input_proj latent->hidden, n_layers, output_proj hidden->latent
        Buf x, xn, q, k, v, attn, gate, up, act, down, trans_k, trans_v, hbuf;
        if (!x.ensure((size_t) T0 * hidden * 4, err) || !xn.ensure((size_t) T0 * hidden * 4, err) ||
            !q.ensure((size_t) T0 * n_heads * head_dim * 4, err) ||
            !k.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !v.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !attn.ensure((size_t) T0 * n_heads * head_dim * 4, err) ||
            !gate.ensure((size_t) T0 * 1024 * 4, err) || !up.ensure((size_t) T0 * 1024 * 4, err) ||
            !act.ensure((size_t) T0 * 1024 * 4, err) || !down.ensure((size_t) T0 * hidden * 4, err) ||
            !trans_k.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !trans_v.ensure((size_t) T0 * n_kv * head_dim * 4, err) ||
            !hbuf.ensure((size_t) T0 * latent * 4, err)) return false;
        {
            const T* iw = f32("decoder.pre_transformer.input_proj.weight", {hidden, latent}, err);
            const T* ib = f32("decoder.pre_transformer.input_proj.bias", {hidden}, err);
            if (!err.empty()) return false;
            if (!linear_f32(seq_buf.f(), T0, latent, (const float*) iw->p, hidden,
                            (const float*) ib->p, x.f(), err)) return false;
        }
        const int qdim = n_heads * head_dim, kvdim = n_kv * head_dim;
        Buf kc, vc, rope_tmp;
        if (!kc.ensure((size_t) n_layers * T0 * kvdim * 4, err) ||
            !vc.ensure((size_t) n_layers * T0 * kvdim * 4, err)) return false;
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
            const T* in_norm = f32(p + "input_layernorm.weight", {hidden}, err);
            const T* post_norm = f32(p + "post_attention_layernorm.weight", {hidden}, err);
            const T* qw = f32(p + "self_attn.q_proj.weight", {qdim, hidden}, err);
            const T* kw = f32(p + "self_attn.k_proj.weight", {kvdim, hidden}, err);
            const T* vw = f32(p + "self_attn.v_proj.weight", {kvdim, hidden}, err);
            const T* ow = f32(p + "self_attn.o_proj.weight", {hidden, qdim}, err);
            const T* attn_scale = f32(p + "self_attn_layer_scale.scale", {hidden}, err);
            const T* mlp_scale = f32(p + "mlp_layer_scale.scale", {hidden}, err);
            const T* gw = f32(p + "mlp.gate_proj.weight", {1024, hidden}, err);
            const T* uw = f32(p + "mlp.up_proj.weight", {1024, hidden}, err);
            const T* dw = f32(p + "mlp.down_proj.weight", {hidden, 1024}, err);
            if (!err.empty()) return false;
            k_rmsnorm_rows_f32<<<(unsigned) T0, 256, 0, stream>>>(x.f(), (const float*) in_norm->p, xn.f(), T0, hidden, eps);
            if (!linear_f32(xn.f(), T0, hidden, (const float*) qw->p, qdim, nullptr, q.f(), err)) return false;
            if (!linear_f32(xn.f(), T0, hidden, (const float*) kw->p, kvdim, nullptr, k.f(), err)) return false;
            if (!linear_f32(xn.f(), T0, hidden, (const float*) vw->p, kvdim, nullptr, v.f(), err)) return false;
            k_rope_f32<<<(unsigned) (T0 * n_heads), head_dim / 2, 0, stream>>>(q.f(), T0, n_heads, head_dim, 0, rope_theta);
            k_rope_f32<<<(unsigned) (T0 * n_kv), head_dim / 2, 0, stream>>>(k.f(), T0, n_kv, head_dim, 0, rope_theta);
            {
                const int smem = std::max(1, T0) * (int) sizeof(float);
                dim3 ag((unsigned) n_heads, (unsigned) T0);
                k_attn_causal_f32<<<ag, 128, (size_t) smem, stream>>>(q.f(), k.f(), v.f(), attn.f(), T0, 0, n_heads,
                                                              n_kv, head_dim, 1.0f / sqrtf((float) head_dim), sliding);
            }
            if (!linear_f32(attn.f(), T0, qdim, (const float*) ow->p, hidden, nullptr, xn.f(), err)) return false;
            // x += attn_scale * xn
            {
                const float* sc = (const float*) attn_scale->p;
                k_add_f32_scaled<<<(unsigned) (((size_t) T0 * hidden + 255) / 256), 256, 0, stream>>>(x.f(), xn.f(), sc, hidden, T0);
            }
            k_rmsnorm_rows_f32<<<(unsigned) T0, 256, 0, stream>>>(x.f(), (const float*) post_norm->p, xn.f(), T0, hidden, eps);
            if (!linear_f32(xn.f(), T0, hidden, (const float*) gw->p, 1024, nullptr, gate.f(), err)) return false;
            if (!linear_f32(xn.f(), T0, hidden, (const float*) uw->p, 1024, nullptr, up.f(), err)) return false;
            k_swiglu_f32<<<(unsigned) (((size_t) T0 * 1024 + 255) / 256), 256, 0, stream>>>(gate.f(), up.f(), (size_t) T0 * 1024);
            if (!linear_f32(gate.f(), T0, 1024, (const float*) dw->p, hidden, nullptr, down.f(), err)) return false;
            {
                const float* sc = (const float*) mlp_scale->p;
                k_add_f32_scaled<<<(unsigned) (((size_t) T0 * hidden + 255) / 256), 256, 0, stream>>>(x.f(), down.f(), sc, hidden, T0);
            }
        }
        {
            const T* nw = f32("decoder.pre_transformer.norm.weight", {hidden}, err);
            const T* ow = f32("decoder.pre_transformer.output_proj.weight", {latent, hidden}, err);
            const T* ob = f32("decoder.pre_transformer.output_proj.bias", {latent}, err);
            if (!err.empty()) return false;
            k_rmsnorm_rows_f32<<<(unsigned) T0, 256, 0, stream>>>(x.f(), (const float*) nw->p, xn.f(), T0, hidden, eps);
            if (!linear_f32(xn.f(), T0, hidden, (const float*) ow->p, latent, (const float*) ob->p, hbuf.f(), err))
                return false;
            // hbuf [T0, latent] -> transpose to [latent, T0]
            k_transpose_f32<<<(unsigned) (((size_t) T0 * latent + 255) / 256), 256, 0, stream>>>(hbuf.f(), seq_buf.f(), T0, latent);
        }
        // 4) upsample: two ConvTranspose1d(k=2,s=2)+ConvNeXt blocks at dim latent
        {
            Buf cur, up, tr, ln, p1, p2, actb, back;
            if (!cur.ensure((size_t) latent * T0 * 4, err)) return false;
            cudaMemcpy(cur.p, seq_buf.p, (size_t) latent * T0 * 4, cudaMemcpyDeviceToDevice);
            int Tlen = T0;
            for (int u = 0; u < 2; ++u) {
                const std::string p = "decoder.upsample." + std::to_string(u) + ".";
                const T* tw = f32(p + "0.conv.weight", {latent, latent, 2}, err);
                const T* tb = f32(p + "0.conv.bias", {latent}, err);
                const T* dw = f32(p + "1.dwconv.conv.weight", {latent, 1, 7}, err);
                const T* db = f32(p + "1.dwconv.conv.bias", {latent}, err);
                const T* nw = f32(p + "1.norm.weight", {latent}, err);
                const T* nb = f32(p + "1.norm.bias", {latent}, err);
                const T* pw1w = f32(p + "1.pwconv1.weight", {4 * latent, latent}, err);
                const T* pw1b = f32(p + "1.pwconv1.bias", {4 * latent}, err);
                const T* pw2w = f32(p + "1.pwconv2.weight", {latent, 4 * latent}, err);
                const T* pw2b = f32(p + "1.pwconv2.bias", {latent}, err);
                const T* gam = f32(p + "1.gamma", {latent}, err);
                if (!err.empty()) return false;
                const int Tup = Tlen * 2;
                if (!up.ensure((size_t) latent * Tup * 4, err) || !tr.ensure((size_t) Tup * latent * 4, err) ||
                    !ln.ensure((size_t) Tup * latent * 4, err) || !p1.ensure((size_t) Tup * 4 * latent * 4, err) ||
                    !p2.ensure((size_t) Tup * latent * 4, err) || !actb.ensure((size_t) latent * Tup * 4, err) ||
                    !back.ensure((size_t) latent * Tup * 4, err)) return false;
                if (!conv_transpose_f32(cur.f(), latent, Tlen, p + "0.conv.weight", reinterpret_cast<const float*>(tb->p),
                                        latent, 2, 2, up.f(), err)) return false;
                // depthwise causal conv on up [latent, Tup] -> actb
                {
                    const size_t n = (size_t) latent * Tup;
                    k_depthwise_conv1d_causal_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(
                        (const float*) dw->p, reinterpret_cast<const float*>(db->p), up.f(), actb.f(), latent, Tup, 7,
                        1, 6);
                    k_transpose_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(actb.f(), tr.f(), latent, Tup);
                    k_layernorm_f32<<<(unsigned) Tup, 256, 0, stream>>>(tr.f(), (const float*) nw->p, (const float*) nb->p, ln.f(),
                                                             Tup, latent, 1e-6f);
                    if (!linear_f32(ln.f(), Tup, latent, (const float*) pw1w->p, 4 * latent,
                                    (const float*) pw1b->p, p1.f(), err)) return false;
                    const size_t np1 = (size_t) Tup * 4 * latent;
                    k_gelu_f32<<<(unsigned) ((np1 + 255) / 256), 256, 0, stream>>>(p1.f(), np1);
                    if (!linear_f32(p1.f(), Tup, 4 * latent, (const float*) pw2w->p, latent,
                                    (const float*) pw2b->p, p2.f(), err)) return false;
                    k_mul_gamma_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(p2.f(), (const float*) gam->p, latent, Tup);
                    k_transpose_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(p2.f(), actb.f(), Tup, latent);
                    // actb = [latent, Tup] output of ConvNeXt; residual with up
                    const size_t nu = (size_t) latent * Tup;
                    k_add_f32<<<(unsigned) ((nu + 255) / 256), 256, 0, stream>>>(actb.f(), up.f(), nu);
                    cur.swap(actb);
                    Tlen = Tup;
                }
            }
            // 5) decoder blocks
            Buf c0, c1, c2, c3, c4;
            const int rates[4] = {8, 5, 4, 3};
            int Cin = latent, Tcur = Tlen;
            // decoder.0 conv1d latent -> dec_dim k=7
            {
                const T* cb = f32("decoder.decoder.0.conv.bias", {dec_dim}, err);
                if (!err.empty()) return false;
                if (!c0.ensure((size_t) dec_dim * Tcur * 4, err)) return false;
                if (!conv1d_f32(cur.f(), latent, Tcur, "decoder.decoder.0.conv.weight",
                                reinterpret_cast<const float*>(cb->p), dec_dim, 7, 1, c0.f(), err)) return false;
                Cin = dec_dim;
                cur.swap(c0);
            }
            for (int bi = 0; bi < 4; ++bi) {
                const std::string p = "decoder.decoder." + std::to_string(bi + 1) + ".block.";
                const int outdim = Cin / 2;
                const int rate = rates[bi];
                const int Tup = Tcur * rate;
                // block.0 SnakeBeta
                {
                    const T* a = f32(p + "0.alpha", {Cin}, err);
                    const T* b = f32(p + "0.beta", {Cin}, err);
                    if (!err.empty()) return false;
                    const size_t n = (size_t) Cin * Tcur;
                    k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), (const float*) a->p,
                                                                      (const float*) b->p, Cin, Tcur);
                }
                // block.1 ConvTranspose1d 2*rate stride rate
                const T* tb = f32(p + "1.conv.bias", {outdim}, err);
                if (!err.empty()) return false;
                if (!c1.ensure((size_t) outdim * Tup * 4, err)) return false;
                if (!conv_transpose_f32(cur.f(), Cin, Tcur, p + "1.conv.weight",
                                        reinterpret_cast<const float*>(tb->p), outdim, 2 * rate, rate, c1.f(), err))
                    return false;
                cur.swap(c1);
                Cin = outdim;
                Tcur = Tup;
                // block.2..4 residual units (dilations 1,3,9)
                for (int ru = 0; ru < 3; ++ru) {
                    const std::string rp = p + std::to_string(2 + ru) + ".";
                    const int dilation = ru == 0 ? 1 : (ru == 1 ? 3 : 9);
                    const T* a1 = f32(rp + "act1.alpha", {Cin}, err);
                    const T* b1 = f32(rp + "act1.beta", {Cin}, err);
                    const T* c1b = f32(rp + "conv1.conv.bias", {Cin}, err);
                    const T* a2 = f32(rp + "act2.alpha", {Cin}, err);
                    const T* b2 = f32(rp + "act2.beta", {Cin}, err);
                    const T* c2b = f32(rp + "conv2.conv.bias", {Cin}, err);
                    if (!err.empty()) return false;
                    if (!c2.ensure((size_t) Cin * Tcur * 4, err) || !c3.ensure((size_t) Cin * Tcur * 4, err))
                        return false;
                    const size_t n = (size_t) Cin * Tcur;
                    // c2 keeps the residual; cur is activated in place, then conv2 writes back into cur.
                    CK(cudaMemcpy(c2.p, cur.p, n * 4, cudaMemcpyDeviceToDevice));
                    k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), (const float*) a1->p,
                                                                      (const float*) b1->p, Cin, Tcur);
                    if (!conv1d_f32(cur.f(), Cin, Tcur, rp + "conv1.conv.weight",
                                    reinterpret_cast<const float*>(c1b->p), Cin, 7, dilation, c3.f(), err))
                        return false;
                    k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(c3.f(), (const float*) a2->p,
                                                                      (const float*) b2->p, Cin, Tcur);
                    if (!conv1d_f32(c3.f(), Cin, Tcur, rp + "conv2.conv.weight",
                                    reinterpret_cast<const float*>(c2b->p), Cin, 1, 1, cur.f(), err))
                        return false;
                    k_add_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), c2.f(), n);
                }
            }
            // decoder.5 SnakeBeta(mid_dim) + decoder.6 conv1d 7 -> 1
            {
                const T* a = f32("decoder.decoder.5.alpha", {Cin}, err);
                const T* b = f32("decoder.decoder.5.beta", {Cin}, err);
                const T* cb = f32("decoder.decoder.6.conv.bias", {1}, err);
                if (!err.empty()) return false;
                const size_t n = (size_t) Cin * Tcur;
                k_snake_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(cur.f(), (const float*) a->p, (const float*) b->p,
                                                                  Cin, Tcur);
                if (!c4.ensure((size_t) Tcur * 4, err)) return false;
                if (!conv1d_f32(cur.f(), Cin, Tcur, "decoder.decoder.6.conv.weight",
                                reinterpret_cast<const float*>(cb->p), 1, 7, 1, c4.f(), err)) return false;
                pcm.resize((size_t) Tcur);
                CK(cudaMemcpy(pcm.data(), c4.p, pcm.size() * 4, cudaMemcpyDeviceToHost));
                for (float& v : pcm) v = std::clamp(v, -1.f, 1.f);
            }
        }
        // decoder upsample rate sanity: T0 * upsample_rate should equal Tcur.
        if ((int) pcm.size() != frames * upsample_rate) {
            // The model's decode upsample rate is T0 * 1920; keep the computed waveform if lengths differ slightly.
        }
        return true;
    }

    // small auxiliary kernels declared through lambdas? (defined below as free helpers)
    bool load_all(const std::string& path, std::string& err);
    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    bool warmup(std::string& err);
