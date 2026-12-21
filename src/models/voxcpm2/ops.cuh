// src/models/voxcpm2/ops.cuh - forward operations: MiniCPM4 stacks, FSQ, LocEnc, the LocDiT estimator,
// the CFM euler solver, the stop head and the AudioVAE encode/decode.
// All LM/encoder/estimator activation buffers are F32 holding BF16-rounded values (torch bf16-op semantics);
// the AudioVAE runs in plain F32 like the reference.

static inline unsigned vox_grid1d(size_t n) {
    return (unsigned) std::min<size_t>((n + 255) / 256, 65535);
}

// One full MiniCPM4 sequence pass (prefill or small non-causal batched sequences). x is (B*S, H).
// When kc/vc are given (B==1, LM prefill) the post-RoPE K/V rows are stored into the layer arenas
// (arena + layer * kv_layer_stride; the caller passes vc = kc + n_layers * kv_layer_stride). The
// reference's StaticKVCache zeroes the whole buffer first; the port skips that because attention
// never reads rows past what was written (prefill rows 0..S-1, decode steps read klen = position_id + 1).
bool Runtime::Impl::mcpm_seq(const McpmW& m, const float* x, int B, int S, int causal, float* out, float* kc,
                             float* vc, std::string& err) {
    const int M = B * S, H = m.H, FF = m.FF;
    const int bw = rms_block_width(H, M);
    const double scale = 1.0 / std::sqrt((double) m.HD);  // torch SDPA's default scale (head_dim**-0.5)
    Buf norm, q, k, v, attn, gate, up, cur;
    if (!norm.ensure((size_t) M * H * 4, err) || !q.ensure((size_t) M * m.qdim * 4, err) ||
        !k.ensure((size_t) M * m.kvdim * 4, err) || !v.ensure((size_t) M * m.kvdim * 4, err) ||
        !attn.ensure((size_t) M * m.qdim * 4, err) || !gate.ensure((size_t) M * FF * 4, err) ||
        !up.ensure((size_t) M * FF * 4, err) || !cur.ensure((size_t) M * H * 4, err))
        return false;
    CK(cudaMemcpyAsync(cur.f(), x, (size_t) M * H * 4, cudaMemcpyDeviceToDevice, stream()));
    for (int l = 0; l < m.n_layers; ++l) {
        const McpmLayerW& w = m.layers[(size_t) l];
        k_rmsnorm_rows_f32<<<(unsigned) M, 128, 0, stream()>>>(cur.f(), w.attn_norm, norm.f(), M, H, m.eps, 1, bw);
        if (!linear_bf16_f32(norm.f(), M, H, w.q, m.qdim, nullptr, q.f(), err)) return false;
        if (!linear_bf16_f32(norm.f(), M, H, w.k, m.kvdim, nullptr, k.f(), err)) return false;
        if (!linear_bf16_f32(norm.f(), M, H, w.v, m.kvdim, nullptr, v.f(), err)) return false;
        if (m.rope)
            k_rope_neox_f32<<<vox_grid1d((size_t) M * (m.NH + m.NKV)), 128, 0, stream()>>>(
                q.f(), k.f(), rope_cos, rope_sin, M, S, m.NH, m.NKV, m.HD, 0);
        if (kc) {
            const dim3 sg((unsigned) std::max(1, (m.kvdim + 127) / 128), (unsigned) S);
            k_store_kv_f32<<<sg, 128, 0, stream()>>>(k.f(), v.f(), kc + (size_t) l * kv_layer_stride,
                                                     vc + (size_t) l * kv_layer_stride, S, 0, m.kvdim);
        }
        if (!attention_math_dev(q.f(), k.f(), v.f(), attn.f(), B, S, m.NH, m.NKV, m.HD, m.qdim, m.kvdim, causal,
                                scale, err))
            return false;
        if (!linear_bf16_f32(attn.f(), M, m.qdim, w.o, H, nullptr, norm.f(), err)) return false;
        k_add_round_f32<<<vox_grid1d((size_t) M * H), 256, 0, stream()>>>(cur.f(), norm.f(), (size_t) M * H);
        k_rmsnorm_rows_f32<<<(unsigned) M, 128, 0, stream()>>>(cur.f(), w.ffn_norm, norm.f(), M, H, m.eps, 1, bw);
        if (!linear_bf16_f32(norm.f(), M, H, w.gate, FF, nullptr, gate.f(), err)) return false;
        if (!linear_bf16_f32(norm.f(), M, H, w.up, FF, nullptr, up.f(), err)) return false;
        k_swiglu_f32<<<vox_grid1d((size_t) M * FF), 256, 0, stream()>>>(gate.f(), up.f(), (size_t) M * FF, 1);
        if (!linear_bf16_f32(gate.f(), M, FF, w.down, H, nullptr, norm.f(), err)) return false;
        k_add_round_f32<<<vox_grid1d((size_t) M * H), 256, 0, stream()>>>(cur.f(), norm.f(), (size_t) M * H);
    }
    k_rmsnorm_rows_f32<<<(unsigned) M, 128, 0, stream()>>>(cur.f(), m.final_norm, out, M, H, m.eps, 1, bw);
    return true;
}

// One MiniCPM4 decode step on a single row: k/v are written at position_id first, then the query attends
// over cache rows [0, position_id] (the reference's full-cache mask, trimmed: masked rows contribute zero).
bool Runtime::Impl::mcpm_step(const McpmW& m, const float* x_row, int position_id, float* kc, float* vc,
                              float* out_row, std::string& err) {
    const int H = m.H, FF = m.FF, klen = position_id + 1;
    const int bw = rms_block_width(H, 1);
    const double scale = 1.0 / std::sqrt((double) m.HD);  // torch SDPA's default scale (head_dim**-0.5)
    Buf norm, q, k, v, attn, gate, up, cur;
    if (!norm.ensure((size_t) H * 4, err) || !q.ensure((size_t) m.qdim * 4, err) ||
        !k.ensure((size_t) m.kvdim * 4, err) || !v.ensure((size_t) m.kvdim * 4, err) ||
        !attn.ensure((size_t) m.qdim * 4, err) || !gate.ensure((size_t) FF * 4, err) ||
        !up.ensure((size_t) FF * 4, err) || !cur.ensure((size_t) H * 4, err))
        return false;
    CK(cudaMemcpyAsync(cur.f(), x_row, (size_t) H * 4, cudaMemcpyDeviceToDevice, stream()));
    for (int l = 0; l < m.n_layers; ++l) {
        const McpmLayerW& w = m.layers[(size_t) l];
        float* kl = kc + (size_t) l * kv_layer_stride;
        float* vl = vc + (size_t) l * kv_layer_stride;
        k_rmsnorm_rows_f32<<<1, 128, 0, stream()>>>(cur.f(), w.attn_norm, norm.f(), 1, H, m.eps, 1, bw);
        if (!linear_bf16_f32(norm.f(), 1, H, w.q, m.qdim, nullptr, q.f(), err)) return false;
        if (!linear_bf16_f32(norm.f(), 1, H, w.k, m.kvdim, nullptr, k.f(), err)) return false;
        if (!linear_bf16_f32(norm.f(), 1, H, w.v, m.kvdim, nullptr, v.f(), err)) return false;
        if (m.rope)
            k_rope_neox_f32<<<(unsigned) (m.NH + m.NKV), 64, 0, stream()>>>(q.f(), k.f(), rope_cos, rope_sin, 1, 0,
                                                                           m.NH, m.NKV, m.HD, position_id);
        k_store_kv_f32<<<dim3((unsigned) std::max(1, (m.kvdim + 127) / 128), 1), 128, 0, stream()>>>(
            k.f(), v.f(), kl, vl, 1, position_id, m.kvdim);
        if (!attention_math_decode_dev(q.f(), kl, vl, 0, klen, m.NH, m.NKV, m.HD, m.kvdim, kv_cache_len, attn.f(),
                                       scale, err))
            return false;
        if (!linear_bf16_f32(attn.f(), 1, m.qdim, w.o, H, nullptr, norm.f(), err)) return false;
        k_add_round_f32<<<vox_grid1d((size_t) H), 256, 0, stream()>>>(cur.f(), norm.f(), (size_t) H);
        k_rmsnorm_rows_f32<<<1, 128, 0, stream()>>>(cur.f(), w.ffn_norm, norm.f(), 1, H, m.eps, 1, bw);
        if (!linear_bf16_f32(norm.f(), 1, H, w.gate, FF, nullptr, gate.f(), err)) return false;
        if (!linear_bf16_f32(norm.f(), 1, H, w.up, FF, nullptr, up.f(), err)) return false;
        k_swiglu_f32<<<vox_grid1d((size_t) FF), 256, 0, stream()>>>(gate.f(), up.f(), (size_t) FF, 1);
        if (!linear_bf16_f32(gate.f(), 1, FF, w.down, H, nullptr, norm.f(), err)) return false;
        k_add_round_f32<<<vox_grid1d((size_t) H), 256, 0, stream()>>>(cur.f(), norm.f(), (size_t) H);
    }
    k_rmsnorm_rows_f32<<<1, 128, 0, stream()>>>(cur.f(), m.final_norm, out_row, 1, H, m.eps, 1, bw);
    return true;
}

// FSQ eval path over (rows, hidden): in_proj, tanh, round(x*9)/9 per-op BF16, out_proj.
bool Runtime::Impl::fsq_apply(const float* x, int rows, float* y, std::string& err) {
    const int HL = pack.fsq_latent;
    Buf lat;
    if (!lat.ensure((size_t) rows * HL * 4, err)) return false;
    if (!apply_lin(fsq_in, x, rows, lat.f(), err)) return false;
    k_fsq_quant_f32<<<vox_grid1d((size_t) rows * HL), 256, 0, stream()>>>(lat.f(), lat.f(), (size_t) rows * HL,
                                                                          (float) pack.fsq_scale);
    return apply_lin(fsq_out, lat.f(), rows, y, err);
}

// LocEnc over (rows, patch, 64) feature patches -> (rows, enc_hidden): in_proj, special token prepended,
// (patch+1)-token non-causal encoder, the leading output row.
bool Runtime::Impl::locenc_rows(const float* feats, int rows, float* out, std::string& err) {
    const int C = pack.enc_hidden, P = pack.patch_size, S = P + 1;
    Buf proj, seq, hid;
    const size_t nr = (size_t) rows * P;
    if (!proj.ensure(nr * C * 4, err) || !seq.ensure((size_t) rows * S * C * 4, err) ||
        !hid.ensure((size_t) rows * S * C * 4, err))
        return false;
    // in_proj sees 4D (b,t,p,d) in torch: matmul + separate bias add (two rounds), not the addmm epilogue.
    if (!apply_lin_3d(enc_in, feats, (int) nr, proj.f(), err)) return false;
    for (int r = 0; r < rows; ++r)
        k_fill_row_f32<<<vox_grid1d((size_t) C), 256, 0, stream()>>>(seq.f() + (size_t) r * S * C, special_token, C);
    // Rows [1..P] of each sequence take the contiguous P*C projected block of that patch.
    CK(cudaMemcpy2DAsync(seq.f() + C, (size_t) S * C * 4, proj.f(), (size_t) P * C * 4, (size_t) P * C * 4, rows,
                         cudaMemcpyDeviceToDevice, stream()));
    if (!mcpm_seq(enc_model, seq.f(), rows, S, 0, hid.f(), nullptr, nullptr, err)) return false;
    CK(cudaMemcpy2DAsync(out, (size_t) C * 4, hid.f(), (size_t) S * C * 4, (size_t) C * 4, rows,
                         cudaMemcpyDeviceToDevice, stream()));
    return true;
}

// The LocDiT estimator with the batch-2 CFG input: rows [cond; uncond]. xfeat/cond are one (64,4)
// row-major device patch each (replicated across both rows, like the reference's x_in/cond_in), mu is
// (2, 2048) with the uncond row zero, dphi is (2, 64, 4). Sequence per batch: mu(2) t(1) cond(4) x(4).
bool Runtime::Impl::estimator_step(const float* mu, const float* xfeat, const float* cond, float t, float dt,
                                   float* dphi, std::string& err) {
    const int C = pack.dit_hidden, P = pack.patch_size, D = pack.latent_dim, S = 2 * P + 3;
    const size_t nd = (size_t) D * P;  // 256 latent floats per batch row
    (void) dt;  // mean_mode is off, so the reference always passes dt_in = 0 here
    Buf xt, ct, x1k, c1k, temb, demb, ta, seq, hid, h7, o8, tv;
    if (!xt.ensure(2 * nd * 4, err) || !ct.ensure(2 * nd * 4, err) || !x1k.ensure((size_t) 2 * P * C * 4, err) ||
        !c1k.ensure((size_t) 2 * P * C * 4, err) || !temb.ensure((size_t) 2 * C * 4, err) ||
        !demb.ensure((size_t) 2 * C * 4, err) || !ta.ensure((size_t) 2 * C * 4, err) ||
        !seq.ensure((size_t) 2 * S * C * 4, err) || !hid.ensure((size_t) 2 * S * C * 4, err) ||
        !h7.ensure((size_t) 2 * P * C * 4, err) || !o8.ensure(2 * nd * 4, err) || !tv.ensure((size_t) 4 * 4, err))
        return false;
    const unsigned tg1 = vox_grid1d(nd);  // (64,4) -> (4,64), replicated to both CFG rows
    k_transpose_f32<<<dim3(tg1, 1), 256, 0, stream()>>>(xfeat, xt.f(), D, P);
    k_transpose_f32<<<dim3(tg1, 1), 256, 0, stream()>>>(xfeat, xt.f() + nd, D, P);
    k_transpose_f32<<<dim3(tg1, 1), 256, 0, stream()>>>(cond, ct.f(), D, P);
    k_transpose_f32<<<dim3(tg1, 1), 256, 0, stream()>>>(cond, ct.f() + nd, D, P);
    if (!apply_lin(dit_in, xt.f(), 2 * P, x1k.f(), err)) return false;
    if (!apply_lin(dit_cond, ct.f(), 2 * P, c1k.f(), err)) return false;
    // The t/dt tokens: SinusoidalPosEmb (dim C, scale 1000) then linear/SiLU/linear, summed per-op BF16.
    // dt_in is always the zero tensor (mean_mode off), so the delta embedding is sinpos(0).
    const float thost[2] = {t, t};
    CK(cudaMemcpyAsync(tv.f(), thost, 8, cudaMemcpyHostToDevice, stream()));
    const dim3 tg((unsigned) std::max(1, (C / 2 + 127) / 128), 2);
    k_sinpos_emb_f32<<<tg, 128, 0, stream()>>>(tv.f(), sinpos_k, temb.f(), C / 2);
    const float zhost[2] = {0.f, 0.f};
    CK(cudaMemcpyAsync(tv.f() + 2, zhost, 8, cudaMemcpyHostToDevice, stream()));
    k_sinpos_emb_f32<<<tg, 128, 0, stream()>>>(tv.f() + 2, sinpos_k, demb.f(), C / 2);
    if (!apply_lin(t_l1, temb.f(), 2, ta.f(), err)) return false;
    k_silu_f32<<<vox_grid1d((size_t) 2 * C), 256, 0, stream()>>>(ta.f(), (size_t) 2 * C, 1);
    if (!apply_lin(t_l2, ta.f(), 2, temb.f(), err)) return false;
    if (!apply_lin(dt_l1, demb.f(), 2, ta.f(), err)) return false;
    k_silu_f32<<<vox_grid1d((size_t) 2 * C), 256, 0, stream()>>>(ta.f(), (size_t) 2 * C, 1);
    if (!apply_lin(dt_l2, ta.f(), 2, demb.f(), err)) return false;
    k_add_round_f32<<<vox_grid1d((size_t) 2 * C), 256, 0, stream()>>>(temb.f(), demb.f(), (size_t) 2 * C);
    // seq[b][0:2]=mu rows, [2]=t token, [3:7]=cond, [7:11]=x.
    CK(cudaMemcpy2DAsync(seq.f(), (size_t) S * C * 4, mu, (size_t) 2 * C * 4, (size_t) 2 * C * 4, 2,
                         cudaMemcpyDeviceToDevice, stream()));
    CK(cudaMemcpy2DAsync(seq.f() + (size_t) 2 * C, (size_t) S * C * 4, temb.f(), (size_t) C * 4, (size_t) C * 4, 2,
                         cudaMemcpyDeviceToDevice, stream()));
    for (int b = 0; b < 2; ++b) {  // cond/x rows are consecutive sequence positions (stride C)
        CK(cudaMemcpyAsync(seq.f() + (size_t) (b * S + 3) * C, c1k.f() + (size_t) b * P * C, (size_t) P * C * 4,
                           cudaMemcpyDeviceToDevice, stream()));
        CK(cudaMemcpyAsync(seq.f() + (size_t) (b * S + 7) * C, x1k.f() + (size_t) b * P * C, (size_t) P * C * 4,
                           cudaMemcpyDeviceToDevice, stream()));
    }
    if (!mcpm_seq(dit_model, seq.f(), 2, S, 0, hid.f(), nullptr, nullptr, err)) return false;
    for (int b = 0; b < 2; ++b)
        CK(cudaMemcpyAsync(h7.f() + (size_t) b * P * C, hid.f() + (size_t) (b * S + 7) * C, (size_t) P * C * 4,
                           cudaMemcpyDeviceToDevice, stream()));
    // torch applies F.linear to the 3D slice as matmul (bf16 output) + a separate bias add, i.e. TWO
    // rounds, not the single-round Lt epilogue it uses for contiguous 2D addmm.
    for (int b = 0; b < 2; ++b)
        if (!linear_bf16_f32(h7.f() + (size_t) b * P * C, P, C, dit_out.w, D, nullptr,
                             o8.f() + (size_t) b * P * D, err))
            return false;
    k_add_bias_rounded_f32<<<dim3((unsigned) std::max(1, (D + 255) / 256), (unsigned) (2 * P)), 256, 0,
                             stream()>>>(o8.f(), dit_out.b, 2 * P, D);
    k_bf16_round_inplace_f32<<<(unsigned) (2 * P * D), 256, 0, stream()>>>(o8.f(), (size_t) 2 * P * D);
    // out_proj rows are (4,64); the solver carries patches as (64,4).
    k_transpose_f32<<<dim3(tg1, 2), 256, 0, stream()>>>(o8.f(), dphi, P, D);
    return true;
}

// UnifiedCFM.solve_euler with sway scheduling, cfg-zero-star and the step-1 zero-init, in the BF16 chain.
// z is one (64,4) Philox draw; cond is the previous patch's (64,4) latents. out = x after the final step.
bool Runtime::Impl::cfm_sample(const float* mu, const float* cond, uint64_t seed, uint64_t* philox_offset,
                               int n_timesteps, float cfg_value, float* out, std::string& err) {
    const int nt = n_timesteps + 1;
    std::vector<float> ts((size_t) nt);
    for (int i = 0; i < nt; ++i) {
        const float v = host_bf16_round((float) (1.0 - (double) i / (double) (nt - 1)));
        const float u = host_bf16_round((float) (kPi / 2.0) * v);
        const float c = host_bf16_round(cosf(u));
        // torch: t_span + 1.0*(cos(pi/2*t_span) - 1 + t_span), every bf16 op rounded separately.
        const float w = host_bf16_round(host_bf16_round(c - 1.0f) + v);
        ts[i] = host_bf16_round(v + host_bf16_round(1.0f * w));
    }
    const int n = pack.latent_dim * pack.patch_size;  // 256
    std::vector<float> z((size_t) n);
    fill_philox_randn(z.data(), (uint64_t) n, seed, *philox_offset, true);
    *philox_offset += offset_blocks_increment((uint64_t) n);
    Buf x, dphi, comb;
    if (!x.ensure((size_t) n * 4, err) || !dphi.ensure((size_t) 2 * n * 4, err) || !comb.ensure((size_t) n * 4, err))
        return false;
    CK(cudaMemcpyAsync(x.f(), z.data(), (size_t) n * 4, cudaMemcpyHostToDevice, stream()));
    float t = ts[0], dt = host_bf16_round(ts[0] - ts[1]);
    const int zero_init = std::max(1, (int) ((double) nt * 0.04));
    for (int step = 1; step < nt; ++step) {
        if (step > zero_init) {
            if (!estimator_step(mu, x.f(), cond, t, dt, dphi.f(), err)) return false;
            k_cfm_combine_f32<<<1, 256, 0, stream()>>>(dphi.f(), dphi.f() + n, comb.f(), n, cfg_value);
            k_euler_step_f32<<<1, 256, 0, stream()>>>(x.f(), comb.f(), dt, (size_t) n);
        }
        t = host_bf16_round(t - dt);
        if (step < nt - 1) dt = host_bf16_round(t - ts[step + 1]);
    }
    CK(cudaMemcpyAsync(out, x.f(), (size_t) n * 4, cudaMemcpyDeviceToDevice, stream()));
    return true;
}

// stop_head(SiLU(stop_proj(lm_hidden))).argmax: 1 means stop.
bool Runtime::Impl::stop_predict(const float* lm_hidden, int& flag, std::string& err) {
    const int H = pack.hidden;
    Buf a, h;
    if (!a.ensure((size_t) H * 4, err) || !h.ensure((size_t) 2 * 4, err)) return false;
    if (!apply_lin(stop_proj, lm_hidden, 1, a.f(), err)) return false;
    k_silu_f32<<<vox_grid1d((size_t) H), 256, 0, stream()>>>(a.f(), (size_t) H, 1);
    if (!apply_lin(stop_head, a.f(), 1, h.f(), err)) return false;
    float hv[2];
    CK(cudaMemcpyAsync(hv, h.f(), 8, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    flag = hv[1] > hv[0] ? 1 : 0;  // torch.argmax takes the first maximum
    return true;
}

// ---- AudioVAE (plain F32, channel-major [C, T] buffers) ----

bool Runtime::Impl::vae_encode_dev(const float* pcm, int samples, std::vector<float>& mu, std::string& err) {
    const int dil[3] = {1, 3, 9};
    const int maxel = 128 * samples;  // the widest channel*length product in the chain
    Buf A, B, S1, S2;
    if (!A.ensure((size_t) maxel * 4, err) || !B.ensure((size_t) maxel * 4, err) ||
        !S1.ensure((size_t) maxel * 4, err) || !S2.ensure((size_t) maxel * 4, err))
        return false;
    // encoder.block.0: 1 -> 128, k7, left pad 6.
    int cin = 1, cout = 128, T = samples;
    k_cconv_f32<<<vox_grid1d((size_t) cout * T), 256, 0, stream()>>>(pcm, vae_in.w, vae_in.b, A.f(), cin, cout, T,
                                                                    T, 7, 6, 1, 1, 1);
    cin = cout;  // encoder blocks see 128 channels after block.0
    Buf* cur = &A;
    Buf* nxt = &B;
    for (int i = 0; i < 4; ++i) {
        const VaeEncBlock& blk = vae_eblocks[(size_t) i];
        const int s = blk.stride, Tout = T / s;
        const dim3 cg((unsigned) std::max(1, (T + 511) / 512), (unsigned) cin);
        const size_t nch = (size_t) cin * T;
        for (int j = 0; j < 3; ++j) {  // each unit: y = conv1(conv0(snake(x))); out = x + y
            const VaeUnit& u = blk.u[j];
            k_snake_f32<<<cg, 512, 0, stream()>>>(cur->f(), u.a0, S1.f(), cin, T);
            k_cconv_f32<<<vox_grid1d(nch), 256, 0, stream()>>>(S1.f(), u.c1.w, u.c1.b, S2.f(), cin, cin, T, T, 7,
                                                               6 * dil[j], 1, dil[j], cin);
            k_snake_f32<<<cg, 512, 0, stream()>>>(S2.f(), u.a2, S1.f(), cin, T);
            k_cconv_f32<<<vox_grid1d(nch), 256, 0, stream()>>>(S1.f(), u.c3.w, u.c3.b, S2.f(), cin, cin, T, T, 1, 0,
                                                               1, 1, 1);
            k_add_tensors_f32<<<vox_grid1d(nch), 256, 0, stream()>>>(cur->f(), S2.f(), nxt->f(), nch);
            std::swap(cur, nxt);
        }
        k_snake_f32<<<cg, 512, 0, stream()>>>(cur->f(), blk.a3, S1.f(), cin, T);
        k_cconv_f32<<<vox_grid1d((size_t) blk.down.cout * Tout), 256, 0, stream()>>>(S1.f(), blk.down.w, blk.down.b,
                                                                                     S2.f(), cin, blk.down.cout, T,
                                                                                     Tout, 2 * s, s, s, 1, 1);
        CK(cudaMemcpyAsync(cur->f(), S2.f(), (size_t) blk.down.cout * Tout * 4, cudaMemcpyDeviceToDevice, stream()));
        cin = blk.down.cout;
        T = Tout;
    }
    // fc_mu: 2048 -> 64, k3, left pad 2, length-preserving.
    k_cconv_f32<<<vox_grid1d((size_t) 64 * T), 256, 0, stream()>>>(cur->f(), vae_fc_mu.w, vae_fc_mu.b, S1.f(), 2048,
                                                                   64, T, T, 3, 2, 1, 1, 1);
    mu.resize((size_t) 64 * T);
    CK(cudaMemcpyAsync(mu.data(), S1.f(), mu.size() * 4, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    return true;
}

bool Runtime::Impl::vae_decode_dev(const float* latents, int steps, std::vector<float>& pcm, std::string& err) {
    // latents: device (64, steps) channel-major. Output samples = steps * decode_hop (1920).
    const int dil[3] = {1, 3, 9};
    const int64_t total = (int64_t) steps * pack.decode_hop;
    const size_t maxel = (size_t) 128 * 1920 * steps;  // the widest block stage (cout=128 @ 1920x)
    Buf A, B, S1, S2;
    if (!A.ensure(maxel * 4, err) || !B.ensure(maxel * 4, err) || !S1.ensure(maxel * 4, err) ||
        !S2.ensure(maxel * 4, err))
        return false;
    // model.0 depthwise k7 (left 6), model.1 1x1: 64 -> 2048.
    k_cconv_f32<<<vox_grid1d((size_t) 64 * steps), 256, 0, stream()>>>(latents, vae_d0.w, vae_d0.b, A.f(), 64, 64,
                                                                       steps, steps, 7, 6, 1, 1, 64);
    k_cconv_f32<<<vox_grid1d((size_t) 2048 * steps), 256, 0, stream()>>>(A.f(), vae_d1.w, vae_d1.b, B.f(), 64, 2048,
                                                                         steps, steps, 1, 0, 1, 1, 1);
    int cin = 2048, T = steps;
    Buf* cur = &B;
    Buf* nxt = &A;
    for (int i = 0; i < 6; ++i) {
        const VaeDecBlock& blk = vae_dblocks[(size_t) i];
        const int s = blk.stride, cout = blk.up.cout, Tn = T * s;
        const dim3 cg((unsigned) std::max(1, (T + 511) / 512), (unsigned) cin);
        const size_t nnew = (size_t) cout * Tn;
        // block.0: sr_cond scale/bias, then Snake, then the convT upsample.
        k_sr_cond_f32<<<cg, 512, 0, stream()>>>(cur->f(), blk.scale, blk.bias, nxt->f(), cin, T);
        k_snake_f32<<<cg, 512, 0, stream()>>>(nxt->f(), blk.a0, cur->f(), cin, T);
        k_ctranspose_f32<<<vox_grid1d((size_t) cout * Tn), 256, 0, stream()>>>(cur->f(), blk.up.w, blk.up.b,
                                                                               nxt->f(), cin, cout, T, Tn, 2 * s,
                                                                               s, 1, s);
        for (int j = 0; j < 3; ++j) {
            const VaeUnit& u = blk.u[j];
            const dim3 cgu((unsigned) std::max(1, (Tn + 511) / 512), (unsigned) cout);
            k_snake_f32<<<cgu, 512, 0, stream()>>>(nxt->f(), u.a0, S1.f(), cout, Tn);
            k_cconv_f32<<<vox_grid1d(nnew), 256, 0, stream()>>>(S1.f(), u.c1.w, u.c1.b, S2.f(), cout, cout, Tn, Tn,
                                                                7, 6 * dil[j], 1, dil[j], cout);
            k_snake_f32<<<cgu, 512, 0, stream()>>>(S2.f(), u.a2, S1.f(), cout, Tn);
            k_cconv_f32<<<vox_grid1d(nnew), 256, 0, stream()>>>(S1.f(), u.c3.w, u.c3.b, S2.f(), cout, cout, Tn, Tn,
                                                                1, 0, 1, 1, 1);
            k_add_tensors_f32<<<vox_grid1d(nnew), 256, 0, stream()>>>(nxt->f(), S2.f(), cur->f(), nnew);
            std::swap(cur, nxt);  // nxt holds the running value
        }
        std::swap(cur, nxt);  // cur holds the block output (cout, Tn)
        cin = cout;
        T = Tn;
    }
    // model.8 Snake(32), model.9 conv 32->1 k7 left 6, model.10 Tanh.
    Buf outb;
    if (!outb.ensure((size_t) total * 4, err)) return false;
    const dim3 cfg((unsigned) std::max(1, ((int) total + 511) / 512), 32);
    k_snake_f32<<<cfg, 512, 0, stream()>>>(cur->f(), vae_a_final, S2.f(), 32, (int) total);
    k_cconv_f32<<<vox_grid1d((size_t) total), 256, 0, stream()>>>(S2.f(), vae_out.w, vae_out.b, outb.f(), 32, 1,
                                                                  (int) total, (int) total, 7, 6, 1, 1, 1);
    k_tanh_f32<<<vox_grid1d((size_t) total), 256, 0, stream()>>>(outb.f(), outb.f(), (size_t) total);
    pcm.resize((size_t) total);
    CK(cudaMemcpyAsync(pcm.data(), outb.f(), pcm.size() * 4, cudaMemcpyDeviceToHost, stream()));
    CK(cudaStreamSynchronize(stream()));
    return true;
}

// 16 kHz mono samples -> latent patch rows (steps, 4, 64 flattened as (steps, 64) with steps counting
// the 640-sample hops), BF16-rounded like the reference's .to(dtype). Left-pads to a multiple of
// patch*hop (2560) with zeros, matching _encode_wav(padding_mode="left").
bool Runtime::Impl::encode_waveform_padded(const float* pcm, int samples, std::vector<float>& latents, int& n_steps,
                                           std::string& err) {
    const int hop = pack.encode_hop, patch = pack.patch_size;
    const int unit = patch * hop;
    const int pad = (unit - samples % unit) % unit;
    const int total = samples + pad;
    std::vector<float> padded((size_t) total, 0.f);
    memcpy(padded.data() + pad, pcm, (size_t) samples * 4);
    Buf dev, enc;
    if (!dev.ensure(padded.size() * 4, err)) return false;
    CK(cudaMemcpyAsync(dev.f(), padded.data(), padded.size() * 4, cudaMemcpyHostToDevice, stream()));
    std::vector<float> mu;
    if (!vae_encode_dev(dev.f(), total, mu, err)) return false;
    const int steps = total / hop;
    n_steps = steps;
    latents.assign((size_t) steps * pack.latent_dim, 0.f);
    // mu is (64, steps); reference patches it as view(64, -1, 4).permute(1, 2, 0) -> [t/4][t%4][c].
    for (int c = 0; c < pack.latent_dim; ++c)
        for (int r = 0; r < steps; ++r)
            latents[(size_t) r * pack.latent_dim + c] = host_bf16_round(mu[(size_t) c * steps + r]);
    return true;
}
