// src/models/fireredtts3/ops.cuh - Qwen3 transformer, RedAE codec, PatchEncoder, DiT and CAM++ forwards.
bool Runtime::Impl::qwen3_forward_seq(const QwenModelW& m, const float* input, int B, int S, float* out,
                                      std::string& err) {
    const int rows = B * S;
    const int qdim = m.NH * m.HD, kvdim = m.NKV * m.HD;
    Buf cur, norm, q, k, v, attn, gate, up, down;
    if (!cur.ensure((size_t) rows * m.H * 4, err) || !norm.ensure((size_t) rows * m.H * 4, err) ||
        !q.ensure((size_t) rows * qdim * 4, err) || !k.ensure((size_t) rows * kvdim * 4, err) ||
        !v.ensure((size_t) rows * kvdim * 4, err) || !attn.ensure((size_t) rows * qdim * 4, err) ||
        !gate.ensure((size_t) rows * m.FF * 4, err) || !up.ensure((size_t) rows * m.FF * 4, err) ||
        !down.ensure((size_t) rows * m.H * 4, err))
        return false;
    CK(cudaMemcpyAsync(cur.p, input, (size_t) rows * m.H * 4, cudaMemcpyDeviceToDevice, stream()));
    const int maxkeys = (m.window > 0 && S > m.window) ? m.window : S;
    const size_t smem = (size_t) maxkeys * sizeof(float);
    for (int l = 0; l < m.n_layers; ++l) {
        const QwenLayerW& w = m.layers[(size_t) l];
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.attn_norm, norm.f(), rows, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, rows));
        if (!linear_w(norm.f(), rows, m.H, w.q, qdim, nullptr, q.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), rows, m.H, w.k, kvdim, nullptr, k.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), rows, m.H, w.v, kvdim, nullptr, v.f(), m.bf16_linears, err)) return false;
        k_qk_norm_rope_f32<<<(unsigned) (rows * (m.NH + m.NKV)), 128, 0, stream()>>>(
            q.f(), k.f(), w.q_norm, w.k_norm, m.rope_inv, rows, m.NH, m.NKV, m.HD, S, m.theta, m.eps,
            m.cos_bf16 ? 1 : 0, m.bf16_linears ? 1 : 0);
        if (m.bf16_linears) {
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * qdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(q.f(), (size_t) rows * qdim);
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * kvdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(k.f(), (size_t) rows * kvdim);
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * kvdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(v.f(), (size_t) rows * kvdim);
            if (!attention_math_dev(q.f(), k.f(), v.f(), attn.f(), B, S, m.NH, m.NKV, m.HD, qdim, kvdim, m.window,
                                    std::pow((double) m.HD, -0.5), err))
                return false;
        } else {
            dim3 ag((unsigned) (B * m.NH), (unsigned) S);
            k_attn_seq_f32<<<ag, 128, smem, stream()>>>(q.f(), k.f(), v.f(), attn.f(), B, S, m.NH, m.NKV, m.HD,
                                                     1.0f / sqrtf((float) m.HD), m.window);
        }
        if (m.bf16_linears)
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * qdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(attn.f(), (size_t) rows * qdim);
        if (!linear_w(attn.f(), rows, qdim, w.o, m.H, nullptr, norm.f(), m.bf16_linears, err)) return false;
        k_add_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0, stream()>>>(
            cur.f(), norm.f(), (size_t) rows * m.H);
        if (m.hidden_bf16)
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0,
                                       stream()>>>(cur.f(), (size_t) rows * m.H);
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.ffn_norm, norm.f(), rows, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, rows));
        if (!linear_w(norm.f(), rows, m.H, w.gate, m.FF, nullptr, gate.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), rows, m.H, w.up, m.FF, nullptr, up.f(), m.bf16_linears, err)) return false;
        k_swiglu_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.FF + 255) / 256, 65535), 256, 0, stream()>>>(
            gate.f(), up.f(), (size_t) rows * m.FF, m.bf16_linears ? 1 : 0);
        if (!linear_w(gate.f(), rows, m.FF, w.down, m.H, nullptr, down.f(), m.bf16_linears, err)) return false;
        k_add_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0, stream()>>>(
            cur.f(), down.f(), (size_t) rows * m.H);
        if (m.hidden_bf16)
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0,
                                       stream()>>>(cur.f(), (size_t) rows * m.H);
    }
    k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), m.final_norm, out, rows, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, rows));
    return true;
}

bool Runtime::Impl::qwen3_prefill_cached(const QwenModelW& m, const float* input, int rows, float* kc, float* vc,
                                         int max_seq, float* out, std::string& err) {
    const int qdim = m.NH * m.HD, kvdim = m.NKV * m.HD;
    Buf cur, norm, q, k, v, attn, gate, up, down;
    if (!cur.ensure((size_t) rows * m.H * 4, err) || !norm.ensure((size_t) rows * m.H * 4, err) ||
        !q.ensure((size_t) rows * qdim * 4, err) || !k.ensure((size_t) rows * kvdim * 4, err) ||
        !v.ensure((size_t) rows * kvdim * 4, err) || !attn.ensure((size_t) rows * qdim * 4, err) ||
        !gate.ensure((size_t) rows * m.FF * 4, err) || !up.ensure((size_t) rows * m.FF * 4, err) ||
        !down.ensure((size_t) rows * m.H * 4, err))
        return false;
    CK(cudaMemcpyAsync(cur.p, input, (size_t) rows * m.H * 4, cudaMemcpyDeviceToDevice, stream()));
    const size_t smem = (size_t) std::max(1, rows) * sizeof(float);
    for (int l = 0; l < m.n_layers; ++l) {
        const QwenLayerW& w = m.layers[(size_t) l];
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.attn_norm, norm.f(), rows, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, rows));
        if (!linear_w(norm.f(), rows, m.H, w.q, qdim, nullptr, q.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), rows, m.H, w.k, kvdim, nullptr, k.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), rows, m.H, w.v, kvdim, nullptr, v.f(), m.bf16_linears, err)) return false;
        k_qk_norm_rope_f32<<<(unsigned) (rows * (m.NH + m.NKV)), 128, 0, stream()>>>(
            q.f(), k.f(), w.q_norm, w.k_norm, m.rope_inv, rows, m.NH, m.NKV, m.HD, rows, m.theta, m.eps,
            m.cos_bf16 ? 1 : 0, m.bf16_linears ? 1 : 0);
        float* kl = kc + (size_t) l * max_seq * kvdim;
        float* vl = vc + (size_t) l * max_seq * kvdim;
        dim3 sg((unsigned) std::max(1, (kvdim + 255) / 256), (unsigned) rows);
        k_store_kv_f32<<<sg, 256, 0, stream()>>>(k.f(), v.f(), kl, vl, rows, 0, kvdim);
        if (m.bf16_linears) {
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * qdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(q.f(), (size_t) rows * qdim);
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * kvdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(k.f(), (size_t) rows * kvdim);
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * kvdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(v.f(), (size_t) rows * kvdim);
        }
        if (m.bf16_linears) {
            if (!attention_math_dev(q.f(), k.f(), v.f(), attn.f(), 1, rows, m.NH, m.NKV, m.HD, qdim, kvdim,
                                    m.window, std::pow((double) m.HD, -0.5), err))
                return false;
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * qdim + 255) / 256, 65535), 256, 0,
                                       stream()>>>(attn.f(), (size_t) rows * qdim);
        } else {
            dim3 ag((unsigned) m.NH, (unsigned) rows);
            k_attn_seq_f32<<<ag, 128, smem, stream()>>>(q.f(), k.f(), v.f(), attn.f(), 1, rows, m.NH, m.NKV, m.HD,
                                                     1.0f / sqrtf((float) m.HD), m.window);
        }
        if (!linear_w(attn.f(), rows, qdim, w.o, m.H, nullptr, norm.f(), m.bf16_linears, err)) return false;
        k_add_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0, stream()>>>(
            cur.f(), norm.f(), (size_t) rows * m.H);
        if (m.hidden_bf16)
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0,
                                       stream()>>>(cur.f(), (size_t) rows * m.H);
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.ffn_norm, norm.f(), rows, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, rows));
        if (!linear_w(norm.f(), rows, m.H, w.gate, m.FF, nullptr, gate.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), rows, m.H, w.up, m.FF, nullptr, up.f(), m.bf16_linears, err)) return false;
        k_swiglu_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.FF + 255) / 256, 65535), 256, 0, stream()>>>(
            gate.f(), up.f(), (size_t) rows * m.FF, m.bf16_linears ? 1 : 0);
        if (!linear_w(gate.f(), rows, m.FF, w.down, m.H, nullptr, down.f(), m.bf16_linears, err)) return false;
        k_add_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0, stream()>>>(
            cur.f(), down.f(), (size_t) rows * m.H);
        if (m.hidden_bf16)
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) rows * m.H + 255) / 256, 65535), 256, 0,
                                       stream()>>>(cur.f(), (size_t) rows * m.H);
    }
    k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), m.final_norm, out, rows, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, rows));
    return true;
}

bool Runtime::Impl::qwen3_step_cached(const QwenModelW& m, const float* input_row, int pos, float* kc, float* vc,
                                      int max_seq, float* out_row, std::string& err) {
    if (pos >= max_seq) { err = "fireredtts3: backbone cache overflow"; return false; }
    const int qdim = m.NH * m.HD, kvdim = m.NKV * m.HD;
    Buf cur, norm, q, k, v, attn, gate, up, down;
    if (!cur.ensure((size_t) m.H * 4, err) || !norm.ensure((size_t) m.H * 4, err) ||
        !q.ensure((size_t) qdim * 4, err) || !k.ensure((size_t) kvdim * 4, err) ||
        !v.ensure((size_t) kvdim * 4, err) || !attn.ensure((size_t) qdim * 4, err) ||
        !gate.ensure((size_t) m.FF * 4, err) || !up.ensure((size_t) m.FF * 4, err) ||
        !down.ensure((size_t) m.H * 4, err))
        return false;
    CK(cudaMemcpyAsync(cur.p, input_row, (size_t) m.H * 4, cudaMemcpyDeviceToDevice, stream()));
    if (!m.bf16_linears) { err = "fireredtts3: cached decode expects autocast BF16 attention"; return false; }
    for (int l = 0; l < m.n_layers; ++l) {
        const QwenLayerW& w = m.layers[(size_t) l];
        k_qwen_rmsnorm_rows_f32<<<1, 256, 0, stream()>>>(cur.f(), w.attn_norm, norm.f(), 1, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, 1));
        if (!linear_w(norm.f(), 1, m.H, w.q, qdim, nullptr, q.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), 1, m.H, w.k, kvdim, nullptr, k.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), 1, m.H, w.v, kvdim, nullptr, v.f(), m.bf16_linears, err)) return false;
        k_step_qk_norm_rope_f32<<<(unsigned) (m.NH + m.NKV), 128, 0, stream()>>>(
            q.f(), k.f(), w.q_norm, w.k_norm, m.rope_inv, pos, m.NH, m.NKV, m.HD, m.eps,
            m.cos_bf16 ? 1 : 0, m.bf16_linears ? 1 : 0);
        float* kl = kc + (size_t) l * max_seq * kvdim;
        float* vl = vc + (size_t) l * max_seq * kvdim;
        CK(cudaMemcpyAsync(kl + (size_t) pos * kvdim, k.f(), (size_t) kvdim * 4, cudaMemcpyDeviceToDevice, stream()));
        CK(cudaMemcpyAsync(vl + (size_t) pos * kvdim, v.f(), (size_t) kvdim * 4, cudaMemcpyDeviceToDevice, stream()));
        const int k0 = (m.window > 0 && pos + 1 > m.window) ? pos + 1 - m.window : 0;
        const int klen = pos - k0 + 1;
        if (!attention_math_decode_dev(q.f(), kl, vl, k0, klen, m.NH, m.NKV, m.HD, kvdim, attn.f(),
                                       std::pow((double) m.HD, -0.5), err))
            return false;
        k_bf16_round_inplace_f32<<<(unsigned) ((qdim + 255) / 256), 256, 0, stream()>>>(attn.f(), (size_t) qdim);
        if (!linear_w(attn.f(), 1, qdim, w.o, m.H, nullptr, norm.f(), m.bf16_linears, err)) return false;
        k_add_f32<<<1, 256, 0, stream()>>>(cur.f(), norm.f(), (size_t) m.H);
        if (m.hidden_bf16) k_bf16_round_inplace_f32<<<1, 256, 0, stream()>>>(cur.f(), (size_t) m.H);
        k_qwen_rmsnorm_rows_f32<<<1, 256, 0, stream()>>>(cur.f(), w.ffn_norm, norm.f(), 1, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, 1));
        if (!linear_w(norm.f(), 1, m.H, w.gate, m.FF, nullptr, gate.f(), m.bf16_linears, err)) return false;
        if (!linear_w(norm.f(), 1, m.H, w.up, m.FF, nullptr, up.f(), m.bf16_linears, err)) return false;
        k_swiglu_f32<<<(unsigned) ((m.FF + 255) / 256), 256, 0, stream()>>>(gate.f(), up.f(), (size_t) m.FF, m.bf16_linears ? 1 : 0);
        if (!linear_w(gate.f(), 1, m.FF, w.down, m.H, nullptr, down.f(), m.bf16_linears, err)) return false;
        k_add_f32<<<(unsigned) ((m.H + 255) / 256), 256, 0, stream()>>>(cur.f(), down.f(), (size_t) m.H);
        if (m.hidden_bf16)
            k_bf16_round_inplace_f32<<<(unsigned) ((m.H + 255) / 256), 256, 0, stream()>>>(cur.f(), (size_t) m.H);
    }
    k_qwen_rmsnorm_rows_f32<<<1, 256, 0, stream()>>>(cur.f(), m.final_norm, out_row, 1, m.H, m.eps, m.hidden_bf16 ? 1 : 0, qwen_rms_block_width(m.H, 1));
    return true;
}

bool Runtime::Impl::redae_encode_dev(const float* audio, int samples, float* latents, int& n_latents,
                                     std::string& err) {
    if (samples <= 0 || samples % 960 != 0) { err = "fireredtts3: RedAE input is not a multiple of 960 samples"; return false; }
    const int T50 = samples / 480;
    if (T50 % 2) { err = "fireredtts3: RedAE input is not a multiple of 960 samples"; return false; }
    Buf x, h, agg, dout, cls, xin, a;
    if (!x.ensure((size_t) T50 * 896 * 4, err) || !h.ensure((size_t) T50 * 896 * 4, err) ||
        !xin.ensure((size_t) samples * 4, err) || !a.ensure((size_t) T50 * 896 * 4, err))
        return false;
    const int N = T50 / 2;
    if (!agg.ensure((size_t) N * 3 * 896 * 4, err) || !dout.ensure((size_t) N * 3 * 896 * 4, err) ||
        !cls.ensure((size_t) N * 896 * 4, err))
        return false;
    CK(cudaMemcpyAsync(xin.p, audio, (size_t) samples * 4, cudaMemcpyDeviceToDevice, stream()));
    // audio rows are contiguous 480-sample patches
    if (!linear_bf16_f32(xin.f(), T50, 480, redae.enc_in0_w, 896, redae.enc_in0_b, a.f(), err)) return false;
    if (!linear_bf16_f32(a.f(), T50, 896, redae.enc_in1_w, 896, redae.enc_in1_b, x.f(), err)) return false;
    if (!qwen3_forward_seq(redae.enc, x.f(), 1, T50, h.f(), err)) return false;
    k_pack_downsample_f32<<<(unsigned) std::min<size_t>(((size_t) N * 3 * 896 + 255) / 256, 65535), 256, 0,
                            stream()>>>(h.f(), redae.down_cls, agg.f(), N, 896);
    if (!qwen3_forward_seq(redae.down, agg.f(), N, 3, dout.f(), err)) return false;
    k_extract_downsample_cls_f32<<<(unsigned) std::min<size_t>(((size_t) N * 896 + 255) / 256, 65535), 256, 0,
                                   stream()>>>(dout.f(), cls.f(), N, 896);
    if (!linear_bf16_f32(cls.f(), N, 896, redae.enc_out_w, 64, redae.enc_out_b, latents, err)) return false;
    n_latents = N;
    return true;
}

bool Runtime::Impl::redae_decode_dev(const float* latents, int T, std::vector<float>& pcm, std::string& err) {
    if (T <= 0) { pcm.clear(); return true; }
    const int S = 2 * T;
    Buf lin, h, spec;
    if (!lin.ensure((size_t) T * 1792 * 4, err) || !h.ensure((size_t) S * 896 * 4, err) ||
        !spec.ensure((size_t) S * 1922 * 4, err))
        return false;
    if (!linear_f32(latents, T, 64, redae.dec_in_w, 1792, redae.dec_in_b, lin.f(), err)) return false;
    // [T, 1792] memory equals [2T, 896]
    if (!qwen3_forward_seq(redae.dec, lin.f(), 1, S, h.f(), err)) return false;
    if (!linear_f32(h.f(), S, 896, redae.istft_w, 1922, redae.istft_b, spec.f(), err)) return false;
    std::vector<float> spec_host((size_t) S * 1922);
    CK(cudaMemcpyAsync(spec_host.data(), spec.f(), spec_host.size() * 4, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    const int n_fft = 1920, hop = 480, half = 961, pad = 720;
    const size_t out_size = (size_t) (S - 1) * hop + n_fft;
    std::vector<float> y(out_size, 0.f), env(out_size, 0.f), frame;
    std::vector<std::complex<float>> X((size_t) n_fft);
    const FftBluestein& fft = fft1920();
    const std::vector<float>& win = redae.window;
    for (int t = 0; t < S; ++t) {
        const float* frame_base = spec_host.data() + (size_t) t * 1922;
        for (int k = 0; k < half; ++k) {
            float mag = expf(frame_base[k]);
            if (mag > 1e2f) mag = 1e2f;
            const float ph = frame_base[half + k];
            X[(size_t) k] = std::complex<float>(mag * cosf(ph), mag * sinf(ph));
        }
        for (int k = 1; k < half - 1; ++k) X[(size_t) (n_fft - k)] = std::conj(X[(size_t) k]);
        fft.idft(X, frame);
        const size_t off = (size_t) t * hop;
        for (int i = 0; i < n_fft; ++i) {
            const float w = win[(size_t) i];
            y[off + (size_t) i] += frame[(size_t) i] * w;
            env[off + (size_t) i] += w * w;
        }
    }
    const int out_len = (int) out_size - 2 * pad;
    pcm.resize((size_t) out_len);
    for (int i = 0; i < out_len; ++i) {
        const float e = env[(size_t) pad + i];
        pcm[(size_t) i] = e > 1e-11f ? y[(size_t) pad + i] / e : 0.f;
    }
    return true;
}

bool Runtime::Impl::patch_encoder_apply(const float* latents, int n_latents, float* out, std::string& err) {
    if (n_latents <= 0 || n_latents % 4) { err = "fireredtts3: patch encoder needs a multiple of 4 latents"; return false; }
    const int N = n_latents / 4;
    const int rows = N * 5;
    Buf proj, x, norm, q, k, v, attn, ff, tmp, raw;
    if (!proj.ensure((size_t) n_latents * 1024 * 4, err) || !x.ensure((size_t) rows * 1024 * 4, err) ||
        !norm.ensure((size_t) rows * 1024 * 4, err) || !q.ensure((size_t) rows * 1024 * 4, err) ||
        !k.ensure((size_t) rows * 1024 * 4, err) || !v.ensure((size_t) rows * 1024 * 4, err) ||
        !attn.ensure((size_t) rows * 1024 * 4, err) || !ff.ensure((size_t) rows * 4096 * 4, err) ||
        !tmp.ensure((size_t) rows * 1024 * 4, err) || !raw.ensure((size_t) rows * 2048 * 4, err))
        return false;
    if (!linear_f32(latents, n_latents, 64, patch.in_w, 1024, patch.in_b, proj.f(), err)) return false;
    k_pack_patch_encoder_inputs<<<(unsigned) std::min<size_t>(((size_t) rows * 1024 + 255) / 256, 65535), 256, 0,
                                  stream()>>>(proj.f(), patch.cls_tok, x.f(), N, 1024);
    const size_t smem = 5 * sizeof(float);
    for (int l = 0; l < patch.depth; ++l) {
        const PatchBlockW& b = patch.blocks[(size_t) l];
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(x.f(), b.norm1, norm.f(), rows, 1024, 1e-6f, 0, qwen_rms_block_width(1024, rows));
        if (!linear_f32(norm.f(), rows, 1024, b.q_w, 1024, b.q_b, q.f(), err)) return false;
        if (!linear_f32(norm.f(), rows, 1024, b.k_w, 1024, b.k_b, k.f(), err)) return false;
        if (!linear_f32(norm.f(), rows, 1024, b.v_w, 1024, b.v_b, v.f(), err)) return false;
        k_rope_interleaved_f32<<<(unsigned) (rows * 16), 32, 0, stream()>>>(q.f(), rows, 16, 64, 5);
        k_rope_interleaved_f32<<<(unsigned) (rows * 16), 32, 0, stream()>>>(k.f(), rows, 16, 64, 5);
        dim3 ag((unsigned) (N * 16), 5);
        k_attn_full_f32<<<ag, 128, smem, stream()>>>(q.f(), k.f(), v.f(), attn.f(), N, 5, 16, 64);
        if (!linear_f32(attn.f(), rows, 1024, b.o_w, 1024, b.o_b, tmp.f(), err)) return false;
        k_add_f32<<<(unsigned) std::min<size_t>(((size_t) rows * 1024 + 255) / 256, 65535), 256, 0, stream()>>>(
            x.f(), tmp.f(), (size_t) rows * 1024);
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(x.f(), b.norm2, norm.f(), rows, 1024, 1e-6f, 0, qwen_rms_block_width(1024, rows));
        if (!linear_f32(norm.f(), rows, 1024, b.ff1_w, 4096, b.ff1_b, ff.f(), err)) return false;
        k_gelu_tanh_f32<<<(unsigned) std::min<size_t>(((size_t) rows * 4096 + 255) / 256, 65535), 256, 0, stream()>>>(
            ff.f(), (size_t) rows * 4096);
        if (!linear_f32(ff.f(), rows, 4096, b.ff2_w, 1024, b.ff2_b, tmp.f(), err)) return false;
        k_add_f32<<<(unsigned) std::min<size_t>(((size_t) rows * 1024 + 255) / 256, 65535), 256, 0, stream()>>>(
            x.f(), tmp.f(), (size_t) rows * 1024);
    }
    k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(x.f(), patch.out_norm, norm.f(), rows, 1024, 1e-6f, 0, qwen_rms_block_width(1024, rows));
    if (!linear_f32(norm.f(), rows, 1024, patch.out_w, 2048, patch.out_b, raw.f(), err)) return false;
    k_extract_cls_rows_f32<<<(unsigned) std::min<size_t>(((size_t) N * 2048 + 255) / 256, 65535), 256, 0, stream()>>>(
        raw.f(), out, N, 2048, 2048);
    return true;
}

bool Runtime::Impl::conv3_sc(const float* x, int B, int S, int C, const float* w, const float* bias, float* y,
                             std::string& err) {
    const int rows = B * S;
    Buf shifted;
    if (!shifted.ensure((size_t) rows * C * 4, err)) return false;
    for (int k = 0; k < 3; ++k) {
        k_conv_shift_sc_f32<<<(unsigned) std::min<size_t>(((size_t) rows * C + 255) / 256, 65535), 256, 0, stream()>>>(
            x, shifted.f(), B, S, C, k, 1);
        const float alpha = 1.f;
        const float beta = k == 0 ? 0.f : 1.f;
        const float* wk = w + (size_t) k * C * C;
        CB(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, C, rows, C, &alpha, wk, CUDA_R_32F, C, shifted.f(),
                        CUDA_R_32F, C, &beta, y, CUDA_R_32F, C, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
    }
    if (bias) {
        dim3 grid((unsigned) std::max(1, (C + 255) / 256), (unsigned) rows);
        k_add_bias_f32<<<grid, 256, 0, stream()>>>(y, bias, rows, C);
    }
    return true;
}

bool Runtime::Impl::dit_forward_dev(const float* x_in, int B, int S, const float* t_host, float* out,
                                    std::string& err) {
    const int rows = B * S, H = 1024;
    std::vector<float> sin_emb((size_t) B * 256);
    const double log_base = std::log(10000.0) / 127.0;
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < 128; ++j) {
            const double e = 1000.0 * (double) t_host[b] * std::exp(-(double) j * log_base);
            sin_emb[(size_t) b * 256 + j] = (float) std::sin(e);
            sin_emb[(size_t) b * 256 + 128 + j] = (float) std::cos(e);
        }
    }
    Buf sin_d, temp, t_emb, gates, split, cur, norm, mod, q, k, v, attn, tmp, ff, down, conv_tmp, fin;
    if (!sin_d.ensure(sin_emb.size() * 4, err) || !temp.ensure((size_t) B * H * 4, err) ||
        !t_emb.ensure((size_t) B * H * 4, err) || !gates.ensure((size_t) B * 9216 * 4, err) ||
        !split.ensure((size_t) 9 * B * H * 4, err) || !cur.ensure((size_t) rows * H * 4, err) ||
        !norm.ensure((size_t) rows * H * 4, err) || !mod.ensure((size_t) rows * H * 4, err) ||
        !q.ensure((size_t) rows * H * 4, err) || !k.ensure((size_t) rows * H * 4, err) ||
        !v.ensure((size_t) rows * H * 4, err) || !attn.ensure((size_t) rows * H * 4, err) ||
        !tmp.ensure((size_t) rows * H * 4, err) || !ff.ensure((size_t) rows * 3072 * 4, err) ||
        !down.ensure((size_t) rows * H * 4, err) || !conv_tmp.ensure((size_t) rows * H * 4, err) ||
        !fin.ensure((size_t) rows * H * 4, err))
        return false;
    CK(cudaMemcpyAsync(sin_d.p, sin_emb.data(), sin_emb.size() * 4, cudaMemcpyHostToDevice, stream()));
    if (!linear_f32(sin_d.f(), B, 256, dit.t0_w, H, dit.t0_b, temp.f(), err)) return false;
    k_silu_f32<<<(unsigned) ((B * H + 255) / 256), 256, 0, stream()>>>(temp.f(), (size_t) B * H);
    if (!linear_f32(temp.f(), B, H, dit.t2_w, H, dit.t2_b, t_emb.f(), err)) return false;
    if (!linear_f32(x_in, rows, dit.in_ch, dit.in_w, H, dit.in_b, cur.f(), err)) return false;
    const size_t smem = (size_t) S * sizeof(float);
    auto extract = [&](const Buf& src, int offset, float* dst) {
        dim3 g((unsigned) ((H + 255) / 256), (unsigned) B);
        k_split_chunk_f32<<<g, 256, 0, stream()>>>(src.f(), dst, B, 9216, offset, H);
    };
    auto pointer = [&](int part) -> float* { return split.f() + (size_t) part * B * H; };
    for (int l = 0; l < dit.depth; ++l) {
        const DitBlockW& w = dit.blocks[(size_t) l];
        CK(cudaMemcpyAsync(temp.p, t_emb.p, (size_t) B * H * 4, cudaMemcpyDeviceToDevice, stream()));
        k_silu_f32<<<(unsigned) ((B * H + 255) / 256), 256, 0, stream()>>>(temp.f(), (size_t) B * H);
        if (!linear_f32(temp.f(), B, H, w.adaln_w, 9216, w.adaln_b, gates.f(), err)) return false;
        for (int p = 0; p < 9; ++p) extract(gates, p * H, pointer(p));
        // attn block
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.norm1, norm.f(), rows, H, 1e-6f, 0, qwen_rms_block_width(H, rows));
        dim3 mg((unsigned) ((H + 255) / 256), (unsigned) rows);
        k_modulate_f32<<<mg, 256, 0, stream()>>>(norm.f(), pointer(0), pointer(1), mod.f(), rows, H, S);
        if (!linear_f32(mod.f(), rows, H, w.q_w, H, w.q_b, q.f(), err)) return false;
        if (!linear_f32(mod.f(), rows, H, w.k_w, H, w.k_b, k.f(), err)) return false;
        if (!linear_f32(mod.f(), rows, H, w.v_w, H, w.v_b, v.f(), err)) return false;
        k_rope_interleaved_f32<<<(unsigned) (rows * dit.NH), 32, 0, stream()>>>(q.f(), rows, dit.NH, 64, S);
        k_rope_interleaved_f32<<<(unsigned) (rows * dit.NH), 32, 0, stream()>>>(k.f(), rows, dit.NH, 64, S);
        dim3 ag((unsigned) (B * dit.NH), (unsigned) S);
        k_attn_full_f32<<<ag, 128, smem, stream()>>>(q.f(), k.f(), v.f(), attn.f(), B, S, dit.NH, 64);
        if (!linear_f32(attn.f(), rows, H, w.o_w, H, w.o_b, tmp.f(), err)) return false;
        k_gated_add_f32<<<mg, 256, 0, stream()>>>(cur.f(), tmp.f(), pointer(2), rows, H, S);
        // conv block
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.norm2, norm.f(), rows, H, 1e-6f, 0, qwen_rms_block_width(H, rows));
        k_modulate_f32<<<mg, 256, 0, stream()>>>(norm.f(), pointer(6), pointer(7), mod.f(), rows, H, S);
        if (!conv3_sc(mod.f(), B, S, H, w.conv1_w, w.conv1_b, conv_tmp.f(), err)) return false;
        k_mish_f32<<<(unsigned) std::min<size_t>(((size_t) rows * H + 255) / 256, 65535), 256, 0, stream()>>>(
            conv_tmp.f(), (size_t) rows * H);
        if (!conv3_sc(conv_tmp.f(), B, S, H, w.conv2_w, w.conv2_b, tmp.f(), err)) return false;
        k_gated_add_f32<<<mg, 256, 0, stream()>>>(cur.f(), tmp.f(), pointer(8), rows, H, S);
        // mlp block
        k_qwen_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), w.norm3, norm.f(), rows, H, 1e-6f, 0, qwen_rms_block_width(H, rows));
        k_modulate_f32<<<mg, 256, 0, stream()>>>(norm.f(), pointer(3), pointer(4), mod.f(), rows, H, S);
        if (!linear_f32(mod.f(), rows, H, w.ff1_w, 3072, w.ff1_b, ff.f(), err)) return false;
        k_gelu_tanh_f32<<<(unsigned) std::min<size_t>(((size_t) rows * 3072 + 255) / 256, 65535), 256, 0, stream()>>>(
            ff.f(), (size_t) rows * 3072);
        if (!linear_f32(ff.f(), rows, 3072, w.ff2_w, H, w.ff2_b, tmp.f(), err)) return false;
        k_gated_add_f32<<<mg, 256, 0, stream()>>>(cur.f(), tmp.f(), pointer(5), rows, H, S);
    }
    // FinalLayer: AdaLN SiLU+Linear(2H), LayerNorm (no affine), modulate, Linear -> 64.
    CK(cudaMemcpyAsync(temp.p, t_emb.p, (size_t) B * H * 4, cudaMemcpyDeviceToDevice, stream()));
    k_silu_f32<<<(unsigned) ((B * H + 255) / 256), 256, 0, stream()>>>(temp.f(), (size_t) B * H);
    if (!linear_f32(temp.f(), B, H, dit.final_adaln_w, 2048, dit.final_adaln_b, gates.f(), err)) return false;
    if (!split.ensure((size_t) 2 * B * H * 4, err)) return false;
    dim3 fg((unsigned) ((H + 255) / 256), (unsigned) B);
    k_split_chunk_f32<<<fg, 256, 0, stream()>>>(gates.f(), split.f(), B, 2048, 0, H);
    k_split_chunk_f32<<<fg, 256, 0, stream()>>>(gates.f(), split.f() + (size_t) B * H, B, 2048, H, H);
    k_layernorm_noaffine_f32<<<(unsigned) rows, 256, 0, stream()>>>(cur.f(), norm.f(), rows, H, 1e-6f);
    dim3 mg((unsigned) ((H + 255) / 256), (unsigned) rows);
    k_modulate_f32<<<mg, 256, 0, stream()>>>(norm.f(), split.f(), split.f() + (size_t) B * H, fin.f(), rows, H, S);
    if (!linear_f32(fin.f(), rows, H, dit.final_w, 64, dit.final_b, out, err)) return false;
    return true;
}

bool Runtime::Impl::speaker_embed_dev(const float* pcm, int samples, int rate, std::vector<float>& out,
                                      std::string& err) {
    if (!pack.has_campplus) { err = "fireredtts3: pack has no CAM++ speaker encoder"; return false; }
    std::vector<float> mono16;
    if (rate == 16000) mono16.assign(pcm, pcm + samples);
    else mono16 = resample_tf32(pcm, samples, rate, 16000);
    if (mono16.empty()) { err = "fireredtts3: empty speaker input"; return false; }
    std::vector<float> feat;
    int T = 0;
    kaldi_fbank(mono16, feat, T);
    if (T <= 0) { err = "fireredtts3: empty speaker features"; return false; }
    const int T1 = (T + 1) / 2;
    const int Nseg = (T1 + 99) / 100;
    std::vector<float> in_host((size_t) 80 * T);
    for (int c = 0; c < 80; ++c)
        for (int t = 0; t < T; ++t) in_host[(size_t) c * T + t] = feat[(size_t) t * 80 + c];
    auto need = [&](const char* n) -> const float* { return cp_raw(n, err); };
    auto bn2 = [&](const std::string& prefix, const Buf& x, int C, int HW, Buf& y, int relu) -> bool {
        const float* w = need((prefix + ".weight").c_str());
        const float* b = need((prefix + ".bias").c_str());
        const float* m = need((prefix + ".running_mean").c_str());
        const float* v = need((prefix + ".running_var").c_str());
        if (!w || !b || !m || !v) return false;
        const size_t n = (size_t) C * HW;
        k_bn2d_relu_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream()>>>(
            x.f(), w, b, m, v, y.f(), C, HW, 1e-5f, relu);
        return true;
    };
    auto conv2 = [&](const char* wname, const Buf& x, int cin, int hin, int win, Buf& y, int cout, int hout,
                     int wout, int kh, int kw, int sh, int sw, int ph, int pw) -> bool {
        const float* w = need(wname);
        if (!w) return false;
        const size_t total = (size_t) cout * hout * wout;
        k_conv2d_f32<<<(unsigned) std::min<size_t>((total + 255) / 256, 65535), 256, 0, stream()>>>(
            x.f(), cin, hin, win, w, nullptr, y.f(), cout, hout, wout, kh, kw, sh, sw, ph, pw);
        return true;
    };
    Buf xin, h1, a40, b40, c40, a20, b20, c20, h10;
    if (!xin.ensure((size_t) 80 * T * 4, err) || !h1.ensure((size_t) 32 * 80 * T * 4, err) ||
        !a40.ensure((size_t) 32 * 40 * T * 4, err) || !b40.ensure((size_t) 32 * 40 * T * 4, err) ||
        !c40.ensure((size_t) 32 * 40 * T * 4, err) || !a20.ensure((size_t) 32 * 20 * T * 4, err) ||
        !b20.ensure((size_t) 32 * 20 * T * 4, err) || !c20.ensure((size_t) 32 * 20 * T * 4, err) ||
        !h10.ensure((size_t) 32 * 10 * T * 4, err))
        return false;
    CK(cudaMemcpyAsync(xin.p, in_host.data(), in_host.size() * 4, cudaMemcpyHostToDevice, stream()));
    // FCM head
    if (!conv2("head.conv1.weight", xin, 1, 80, T, h1, 32, 80, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.bn1", h1, 32, 80 * T, h1, 1)) return false;
    // layer1.0 stride 2
    if (!conv2("head.layer1.0.conv1.weight", h1, 32, 80, T, a40, 32, 40, T, 3, 3, 2, 1, 1, 1)) return false;
    if (!bn2("head.layer1.0.bn1", a40, 32, 40 * T, a40, 1)) return false;
    if (!conv2("head.layer1.0.conv2.weight", a40, 32, 40, T, b40, 32, 40, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.layer1.0.bn2", b40, 32, 40 * T, b40, 0)) return false;
    if (!conv2("head.layer1.0.shortcut.0.weight", h1, 32, 80, T, c40, 32, 40, T, 1, 1, 2, 1, 0, 0)) return false;
    if (!bn2("head.layer1.0.shortcut.1", c40, 32, 40 * T, c40, 0)) return false;
    k_add_f32<<<(unsigned) (((size_t) 32 * 40 * T + 255) / 256), 256, 0, stream()>>>(b40.f(), c40.f(), (size_t) 32 * 40 * T);
    k_relu_inplace_f32<<<(unsigned) (((size_t) 32 * 40 * T + 255) / 256), 256, 0, stream()>>>(b40.f(), (size_t) 32 * 40 * T);
    // layer1.1 stride 1
    if (!conv2("head.layer1.1.conv1.weight", b40, 32, 40, T, a40, 32, 40, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.layer1.1.bn1", a40, 32, 40 * T, a40, 1)) return false;
    if (!conv2("head.layer1.1.conv2.weight", a40, 32, 40, T, c40, 32, 40, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.layer1.1.bn2", c40, 32, 40 * T, c40, 0)) return false;
    k_add_f32<<<(unsigned) (((size_t) 32 * 40 * T + 255) / 256), 256, 0, stream()>>>(c40.f(), b40.f(), (size_t) 32 * 40 * T);
    k_relu_inplace_f32<<<(unsigned) (((size_t) 32 * 40 * T + 255) / 256), 256, 0, stream()>>>(c40.f(), (size_t) 32 * 40 * T);
    // layer2.0 stride 2
    if (!conv2("head.layer2.0.conv1.weight", c40, 32, 40, T, a20, 32, 20, T, 3, 3, 2, 1, 1, 1)) return false;
    if (!bn2("head.layer2.0.bn1", a20, 32, 20 * T, a20, 1)) return false;
    if (!conv2("head.layer2.0.conv2.weight", a20, 32, 20, T, b20, 32, 20, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.layer2.0.bn2", b20, 32, 20 * T, b20, 0)) return false;
    if (!conv2("head.layer2.0.shortcut.0.weight", c40, 32, 40, T, c20, 32, 20, T, 1, 1, 2, 1, 0, 0)) return false;
    if (!bn2("head.layer2.0.shortcut.1", c20, 32, 20 * T, c20, 0)) return false;
    k_add_f32<<<(unsigned) (((size_t) 32 * 20 * T + 255) / 256), 256, 0, stream()>>>(b20.f(), c20.f(), (size_t) 32 * 20 * T);
    k_relu_inplace_f32<<<(unsigned) (((size_t) 32 * 20 * T + 255) / 256), 256, 0, stream()>>>(b20.f(), (size_t) 32 * 20 * T);
    // layer2.1 stride 1
    if (!conv2("head.layer2.1.conv1.weight", b20, 32, 20, T, a20, 32, 20, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.layer2.1.bn1", a20, 32, 20 * T, a20, 1)) return false;
    if (!conv2("head.layer2.1.conv2.weight", a20, 32, 20, T, c20, 32, 20, T, 3, 3, 1, 1, 1, 1)) return false;
    if (!bn2("head.layer2.1.bn2", c20, 32, 20 * T, c20, 0)) return false;
    k_add_f32<<<(unsigned) (((size_t) 32 * 20 * T + 255) / 256), 256, 0, stream()>>>(c20.f(), b20.f(), (size_t) 32 * 20 * T);
    k_relu_inplace_f32<<<(unsigned) (((size_t) 32 * 20 * T + 255) / 256), 256, 0, stream()>>>(c20.f(), (size_t) 32 * 20 * T);
    // head.conv2
    if (!conv2("head.conv2.weight", c20, 32, 20, T, h10, 32, 10, T, 3, 3, 2, 1, 1, 1)) return false;
    if (!bn2("head.bn2", h10, 32, 10 * T, h10, 1)) return false;
    // h10 is [32,10,T] contiguous == [320,T]
    const int C0 = 320;
    Buf cur, nxt, bn, tmp128, local32, gate64, gate32, cam32, mean, seg, ctx, outb, stats, emb;
    if (!cur.ensure((size_t) 1024 * T1 * 4, err) || !nxt.ensure((size_t) 1024 * T1 * 4, err) ||
        !bn.ensure((size_t) 1024 * T1 * 4, err) || !tmp128.ensure((size_t) 128 * T1 * 4, err) ||
        !local32.ensure((size_t) 32 * T1 * 4, err) || !gate64.ensure((size_t) 64 * Nseg * 4, err) ||
        !gate32.ensure((size_t) 32 * Nseg * 4, err) || !cam32.ensure((size_t) 32 * T1 * 4, err) ||
        !mean.ensure(128 * 4, err) || !seg.ensure((size_t) 128 * Nseg * 4, err) ||
        !ctx.ensure((size_t) 128 * Nseg * 4, err) || !outb.ensure((size_t) 512 * T1 * 4, err) ||
        !stats.ensure(1024 * 4, err) || !emb.ensure(512 * 4, err))
        return false;
    // tdnn conv5 stride 2
    {
        const float* w = need("xvector.tdnn.linear.weight");
        if (!w) return false;
        if (!conv1d_ct(h10.f(), C0, T, w, nullptr, 128, 5, 2, 2, 1, cur.f(), err)) return false;
        const float* bnw = need("xvector.tdnn.nonlinear.batchnorm.weight");
        const float* bnb = need("xvector.tdnn.nonlinear.batchnorm.bias");
        const float* bnm = need("xvector.tdnn.nonlinear.batchnorm.running_mean");
        const float* bnv = need("xvector.tdnn.nonlinear.batchnorm.running_var");
        if (!bnw || !bnb || !bnm || !bnv) return false;
        k_bn_ct_f32<<<(unsigned) std::min<size_t>(((size_t) 128 * T1 + 255) / 256, 65535), 256, 0, stream()>>>(
            cur.f(), bnw, bnb, bnm, bnv, cur.f(), 128, T1, 1e-5f, 1);
    }
    int cin = 128;
    Buf* pcur = &cur;
    Buf* pnxt = &nxt;
    auto run_block = [&](int layers, int dilation) -> bool {
        for (int i = 1; i <= layers; ++i) {
            const std::string g = "xvector.block" + std::to_string(dilation == 1 ? 1 : (layers == 24 ? 2 : 3)) +
                                  ".tdnnd" + std::to_string(i) + ".";
            const float* n1w = need((g + "nonlinear1.batchnorm.weight").c_str());
            const float* n1b = need((g + "nonlinear1.batchnorm.bias").c_str());
            const float* n1m = need((g + "nonlinear1.batchnorm.running_mean").c_str());
            const float* n1v = need((g + "nonlinear1.batchnorm.running_var").c_str());
            const float* l1w = need((g + "linear1.weight").c_str());
            const float* n2w = need((g + "nonlinear2.batchnorm.weight").c_str());
            const float* n2b = need((g + "nonlinear2.batchnorm.bias").c_str());
            const float* n2m = need((g + "nonlinear2.batchnorm.running_mean").c_str());
            const float* n2v = need((g + "nonlinear2.batchnorm.running_var").c_str());
            const float* locw = need((g + "cam_layer.linear_local.weight").c_str());
            const float* c1w = need((g + "cam_layer.linear1.weight").c_str());
            const float* c1b = need((g + "cam_layer.linear1.bias").c_str());
            const float* c2w = need((g + "cam_layer.linear2.weight").c_str());
            const float* c2b = need((g + "cam_layer.linear2.bias").c_str());
            if (!n1w || !n1b || !n1m || !n1v || !l1w || !n2w || !n2b || !n2m || !n2v || !locw || !c1w || !c1b ||
                !c2w || !c2b)
                return false;
            const size_t nin = (size_t) cin * T1;
            k_bn_ct_f32<<<(unsigned) std::min<size_t>((nin + 255) / 256, 65535), 256, 0, stream()>>>(
                pcur->f(), n1w, n1b, n1m, n1v, bn.f(), cin, T1, 1e-5f, 1);
            if (!conv1x1_ct(bn.f(), cin, T1, l1w, nullptr, 128, tmp128.f(), err)) return false;
            k_bn_ct_f32<<<(unsigned) std::min<size_t>(((size_t) 128 * T1 + 255) / 256, 65535), 256, 0, stream()>>>(
                tmp128.f(), n2w, n2b, n2m, n2v, bn.f(), 128, T1, 1e-5f, 1);
            if (!conv1d_ct(bn.f(), 128, T1, locw, nullptr, 32, 3, dilation, 1, dilation, local32.f(), err)) return false;
            k_row_mean_full_f32<<<128, 256, 0, stream()>>>(bn.f(), mean.f(), 128, T1);
            k_seg_means_f32<<<dim3(128, (unsigned) Nseg), 128, 0, stream()>>>(bn.f(), seg.f(), 128, T1, Nseg);
            k_cam_ctx_f32<<<(unsigned) std::min<size_t>(((size_t) 128 * Nseg + 255) / 256, 65535), 256, 0, stream()>>>(
                mean.f(), seg.f(), ctx.f(), 128, Nseg);
            if (!conv1x1_ct(ctx.f(), 128, Nseg, c1w, c1b, 64, gate64.f(), err)) return false;
            k_relu_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) 64 * Nseg + 255) / 256, 65535), 256, 0, stream()>>>(
                gate64.f(), (size_t) 64 * Nseg);
            if (!conv1x1_ct(gate64.f(), 64, Nseg, c2w, c2b, 32, gate32.f(), err)) return false;
            k_sigmoid_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) 32 * Nseg + 255) / 256, 65535), 256, 0, stream()>>>(
                gate32.f(), (size_t) 32 * Nseg);
            k_cam_mul_f32<<<(unsigned) std::min<size_t>(((size_t) 32 * T1 + 255) / 256, 65535), 256, 0, stream()>>>(
                local32.f(), gate32.f(), cam32.f(), T1, Nseg);
            k_concat_channels_f32<<<(unsigned) std::min<size_t>(((size_t) (cin + 32) * T1 + 255) / 256, 65535), 256, 0,
                                    stream()>>>(pcur->f(), cin, cam32.f(), 32, pnxt->f(), T1);
            std::swap(pcur, pnxt);
            cin += 32;
        }
        return true;
    };
    auto transit = [&](int blk, int out_ch) -> bool {
        const std::string p = "xvector.transit" + std::to_string(blk) + ".";
        const float* bw = need((p + "nonlinear.batchnorm.weight").c_str());
        const float* bias_b = need((p + "nonlinear.batchnorm.bias").c_str());
        const float* bm = need((p + "nonlinear.batchnorm.running_mean").c_str());
        const float* bv = need((p + "nonlinear.batchnorm.running_var").c_str());
        const float* lw = need((p + "linear.weight").c_str());
        if (!bw || !bias_b || !bm || !bv || !lw) return false;
        k_bn_ct_f32<<<(unsigned) std::min<size_t>(((size_t) cin * T1 + 255) / 256, 65535), 256, 0, stream()>>>(
            pcur->f(), bw, bias_b, bm, bv, bn.f(), cin, T1, 1e-5f, 1);
        if (!conv1x1_ct(bn.f(), cin, T1, lw, nullptr, out_ch, pnxt->f(), err)) return false;
        std::swap(pcur, pnxt);
        cin = out_ch;
        return true;
    };
    if (!run_block(12, 1)) return false;
    if (!transit(1, 256)) return false;
    if (!run_block(24, 2)) return false;
    if (!transit(2, 512)) return false;
    if (!run_block(16, 2)) return false;
    if (!transit(3, 512)) return false;
    // out_nonlinear bn+relu
    {
        const float* bw = need("xvector.out_nonlinear.batchnorm.weight");
        const float* bias_b = need("xvector.out_nonlinear.batchnorm.bias");
        const float* bm = need("xvector.out_nonlinear.batchnorm.running_mean");
        const float* bv = need("xvector.out_nonlinear.batchnorm.running_var");
        if (!bw || !bias_b || !bm || !bv) return false;
        k_bn_ct_f32<<<(unsigned) std::min<size_t>(((size_t) 512 * T1 + 255) / 256, 65535), 256, 0, stream()>>>(
            pcur->f(), bw, bias_b, bm, bv, bn.f(), 512, T1, 1e-5f, 1);
    }
    k_row_mean_std_f32<<<512, 256, 0, stream()>>>(bn.f(), stats.f(), 512, T1);
    {
        const float* dw = need("xvector.dense.linear.weight");
        const float* dm = need("xvector.dense.nonlinear.batchnorm.running_mean");
        const float* dv = need("xvector.dense.nonlinear.batchnorm.running_var");
        if (!dw || !dm || !dv) return false;
        if (!conv1x1_ct(stats.f(), 1024, 1, dw, nullptr, 512, emb.f(), err)) return false;
        k_bn_ct_f32<<<1, 256, 0, stream()>>>(emb.f(), nullptr, nullptr, dm, dv, emb.f(), 512, 1, 1e-5f, 0);
    }
    out.resize(512);
    CK(cudaMemcpyAsync(out.data(), emb.p, 512 * 4, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    return true;
}
