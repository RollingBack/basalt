// src/models/ming/lingv3.cuh - LingV3-tts backbone (KDA/MLA/MoE) binding and forward.

bool Runtime::Impl::bind_lingv3(std::string& err) {
    LingModelW& m = ling;
    m.H = pack.hidden;
    m.layers_n = pack.n_layers;
    m.heads = pack.n_heads;
    m.head_dim = pack.head_dim;
    m.n_experts = pack.n_experts;
    m.top_k = pack.n_experts_per_tok;
    m.n_group = pack.n_group;
    m.topk_group = pack.topk_group;
    m.moe_inter = pack.moe_inter;
    m.shared_inter = pack.moe_shared_inter;
    m.first_dense = pack.first_k_dense_replace;
    m.layer_group = pack.layer_group_size;
    m.routed_scale = pack.routed_scale;
    m.lower_bound = pack.kda_lower_bound;
    m.eps = pack.eps;
    m.rope_theta = pack.rope_theta;
    if (pack.hidden != kLingH || pack.n_layers != kLingLayers || pack.n_heads != kLingHeads ||
        pack.head_dim != kLingHeadDim || pack.kv_lora_rank != kLingKvLora || pack.q_lora_rank != kLingQLora ||
        pack.qk_rope_head_dim != kLingQkRope || pack.qk_nope_head_dim != kLingQkNope ||
        pack.v_head_dim != kLingVHead || pack.n_experts != 128 || pack.n_experts_per_tok != 8 ||
        pack.moe_inter != 512 || pack.moe_shared_inter != 512 || pack.first_k_dense_replace != 1 ||
        pack.layer_group_size != 4 || pack.short_conv_kernel != 4) {
        err = "ming: pack geometry is not LingV3-tts tiny";
        return false;
    }
    const int H = m.H;
    m.embed = f32("model.model.word_embeddings.weight", {(int64_t) pack.vocab, H}, err);
    m.final_norm = f32("model.model.norm.weight", {H}, err);
    if (!err.empty()) return false;
    m.layers.assign((size_t) m.layers_n, LingLayerW{});
    for (int l = 0; l < m.layers_n; ++l) {
        LingLayerW& lw = m.layers[(size_t) l];
        const std::string p = "model.model.layers." + std::to_string(l) + ".";
        lw.in_norm = f32(p + "input_layernorm.weight", {H}, err);
        lw.post_norm = f32(p + "post_attention_layernorm.weight", {H}, err);
        lw.mla = ((l + 1) % m.layer_group == 0);
        if (lw.mla) {
            LingMlaW& w = lw.mla_w;
            w.q_a_w = f32(p + "attention.q_a_proj.weight", {kLingQLora, H}, err);
            w.q_a_norm = f32(p + "attention.q_a_layernorm.weight", {kLingQLora}, err);
            w.q_b_w = f32(p + "attention.q_b_proj.weight", {kLingHeads * (kLingQkNope + kLingQkRope), kLingQLora}, err);
            w.kv_a_w = f32(p + "attention.kv_a_proj_with_mqa.weight", {kLingKvLora + kLingQkRope, H}, err);
            w.kv_a_norm = f32(p + "attention.kv_a_layernorm.weight", {kLingKvLora}, err);
            w.kv_b_w = f32(p + "attention.kv_b_proj.weight",
                           {kLingHeads * (kLingQkNope + kLingVHead), kLingKvLora}, err);
            w.g_w = f32(p + "attention.g_proj.weight", {kLingHeads, H}, err);
            w.dense_w = f32(p + "attention.dense.weight", {H, kLingHeads * kLingVHead}, err);
        } else {
            LingKdaW& w = lw.kda;
            w.q_w = f32(p + "attention.q_proj.weight", {kLingProjection, H}, err);
            w.k_w = f32(p + "attention.k_proj.weight", {kLingProjection, H}, err);
            w.v_w = f32(p + "attention.v_proj.weight", {kLingProjection, H}, err);
            w.f_w = f32(p + "attention.f_proj.weight", {kLingProjection, H}, err);
            w.g_w = f32(p + "attention.g_proj.weight", {kLingProjection, H}, err);
            w.b_w = f32(p + "attention.b_proj.weight", {kLingHeads, H}, err);
            w.o_w = f32(p + "attention.o_proj.weight", {H, kLingProjection}, err);
            w.q_conv = f32(p + "attention.q_conv1d.weight", {kLingProjection, 1, 4}, err);
            w.k_conv = f32(p + "attention.k_conv1d.weight", {kLingProjection, 1, 4}, err);
            w.v_conv = f32(p + "attention.v_conv1d.weight", {kLingProjection, 1, 4}, err);
            w.o_norm = f32(p + "attention.o_norm.weight", {kLingHeadDim}, err);
            w.A_log = f32(p + "attention.A_log", {kLingHeads}, err);
            w.dt_bias = f32(p + "attention.dt_bias", {kLingProjection}, err);
            if (!err.empty()) return false;
            std::vector<float> kda_params((size_t) kLingHeads + kLingProjection);
            if (cudaMemcpy(kda_params.data(), w.A_log, kLingHeads * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(kda_params.data() + kLingHeads, w.dt_bias, kLingProjection * 4, cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                err = "ming: cannot copy KDA parameters";
                return false;
            }
            // Match the Python loader's stable_fp32 round-trip of these F32 state tensors.
            for (float& v : kda_params) v = host_bf16_round(v);
            if (cudaMemcpy(const_cast<float*>(w.A_log), kda_params.data(), kLingHeads * 4, cudaMemcpyHostToDevice) !=
                    cudaSuccess ||
                cudaMemcpy(const_cast<float*>(w.dt_bias), kda_params.data() + kLingHeads, kLingProjection * 4,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "ming: cannot update KDA parameters";
                return false;
            }
        }
        if (l < m.first_dense) {
            lw.dense_mlp = true;
            lw.mlp_gate = f32(p + "mlp.gate_proj.weight", {(int64_t) pack.ff, H}, err);
            lw.mlp_up = f32(p + "mlp.up_proj.weight", {(int64_t) pack.ff, H}, err);
            lw.mlp_down = f32(p + "mlp.down_proj.weight", {H, (int64_t) pack.ff}, err);
        } else {
            lw.moe_gate = f32(p + "mlp.gate.weight", {m.n_experts, H}, err);
            const float* bias = f32(p + "mlp.gate.expert_bias", {m.n_experts}, err);
            lw.shared_gate = f32(p + "mlp.shared_experts.gate_proj.weight", {m.shared_inter, H}, err);
            lw.shared_up = f32(p + "mlp.shared_experts.up_proj.weight", {m.shared_inter, H}, err);
            lw.shared_down = f32(p + "mlp.shared_experts.down_proj.weight", {H, m.shared_inter}, err);
            if (!err.empty()) return false;
            lw.moe_expert_bias.resize((size_t) m.n_experts);
            if (cudaMemcpy(lw.moe_expert_bias.data(), bias, (size_t) m.n_experts * 4, cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
                err = "ming: cannot copy expert bias";
                return false;
            }
            // The Python loader keeps A_log/dt_bias/expert_bias in float32 after a BF16 round-trip.
            for (float& eb : lw.moe_expert_bias) eb = host_bf16_round(eb);
            lw.experts.resize((size_t) m.n_experts);
            for (int e = 0; e < m.n_experts; ++e) {
                const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                lw.experts[(size_t) e].gate_w = f32(ep + "gate_proj.weight", {m.moe_inter, H}, err);
                lw.experts[(size_t) e].up_w = f32(ep + "up_proj.weight", {m.moe_inter, H}, err);
                lw.experts[(size_t) e].down_w = f32(ep + "down_proj.weight", {H, m.moe_inter}, err);
                if (!err.empty()) return false;
            }
        }
        if (!err.empty()) return false;
    }
    return true;
}

bool Runtime::Impl::lingv3_forward(const float* input, int T, int start_pos, LingState& st, float* out,
                                   std::string& err) {
    LingModelW& m = ling;
    const int H = m.H;
    Buf cur, norm, attn_out, mlp_out;
    Buf qbuf, kbuf, vbuf, fraw, gout, obuf, beta_logits;
    Buf q_a, kv_a, kv_pass, krot, q_states, kv_b, mla_gate, mla_attn;
    Buf big_gate, big_up, ex_in, ex_out, ex_gate, ex_up, ex_down, router_logits, meta_tok_d, meta_w_d;
    const size_t th = (size_t) T * H;
    const size_t tp = (size_t) T * kLingProjection;
    if (!cur.ensure(th * 4, err) || !norm.ensure(th * 4, err) || !attn_out.ensure(th * 4, err) ||
        !mlp_out.ensure(th * 4, err) || !qbuf.ensure(tp * 4, err) || !kbuf.ensure(tp * 4, err) ||
        !vbuf.ensure(tp * 4, err) || !fraw.ensure(tp * 4, err) || !gout.ensure(tp * 4, err) ||
        !obuf.ensure(tp * 4, err) || !beta_logits.ensure((size_t) T * 16 * 4, err) ||
        !big_gate.ensure((size_t) T * pack.ff * 4, err) || !big_up.ensure((size_t) T * pack.ff * 4, err) ||
        !ex_in.ensure(th * 4, err) || !ex_out.ensure(th * 4, err) ||
        !ex_gate.ensure((size_t) T * m.moe_inter * 4, err) || !ex_up.ensure((size_t) T * m.moe_inter * 4, err) ||
        !ex_down.ensure(th * 4, err)) return false;
    Buf* need_mla[] = {&q_a, &kv_a, &kv_pass, &krot, &q_states, &kv_b, &mla_gate, &mla_attn};
    const size_t mla_sizes[] = {(size_t) T * kLingQLora * 4, (size_t) T * (kLingKvLora + kLingQkRope) * 4,
                                (size_t) T * kLingKvLora * 4, (size_t) T * kLingQkRope * 4,
                                (size_t) T * kLingHeads * (kLingQkNope + kLingQkRope) * 4,
                                (size_t) T * kLingHeads * (kLingQkNope + kLingVHead) * 4,
                                (size_t) T * kLingHeads * 4, (size_t) T * kLingProjection * 4};
    for (int i = 0; i < 8; ++i)
        if (!need_mla[i]->ensure(mla_sizes[i], err)) return false;
    const int slots = T * m.top_k;
    if (!router_logits.ensure((size_t) T * m.n_experts * 4, err) ||
        !meta_tok_d.ensure((size_t) slots * 4, err) || !meta_w_d.ensure((size_t) slots * 4, err)) return false;

    Buf routed_out;
    if (!routed_out.ensure(th * 4, err)) return false;
    CK(cudaMemcpyAsync(cur.f(), input, th * 4, cudaMemcpyDeviceToDevice, stream));

    auto add_inplace = [&](float* dst, const float* src, size_t n) {
        k_add_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream>>>(dst, src, n);
    };
    auto bf16_round = [&](float* x, size_t n) {
        k_ling_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream>>>(
            x, n);
    };
    auto lin_bf16 = [&](const float* x, int M, int K, const float* w, int N, float* y) -> bool {
        return linear_bf16(x, M, K, w, N, y, err);
    };
    auto rmsnorm_bf16 = [&](const float* x, const float* w, float* y, int rows, int dim) {
        k_ling_rmsnorm_bf16_f32<<<(unsigned) rows, 256, 0, stream>>>(x, w, y, rows, dim, m.eps);
    };
    auto swiglu_bf16 = [&](float* g, const float* u, size_t n) {
        k_ling_swiglu_bf16_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream>>>(g, u, n);
    };
    const float mla_scale = 1.0f / sqrtf((float) (kLingQkNope + kLingQkRope));
    int kda_idx = 0, mla_idx = 0;
    for (int l = 0; l < m.layers_n; ++l) {
        LingLayerW& lw = m.layers[(size_t) l];
        rmsnorm_bf16(cur.f(), lw.in_norm, norm.f(), T, H);
        if (lw.mla) {
            LingMlaW& w = lw.mla_w;
            if (!lin_bf16(norm.f(), T, H, w.q_a_w, kLingQLora, q_a.f())) return false;
            rmsnorm_bf16(q_a.f(), w.q_a_norm, q_a.f(), T, kLingQLora);
            if (!lin_bf16(q_a.f(), T, kLingQLora, w.q_b_w, kLingHeads * (kLingQkNope + kLingQkRope),
                          q_states.f())) return false;
            if (!lin_bf16(norm.f(), T, H, w.kv_a_w, kLingKvLora + kLingQkRope, kv_a.f())) return false;
            const size_t kvn = (size_t) T * (kLingKvLora + kLingQkRope);
            k_ling_split_kv_a_f32<<<(unsigned) ((kvn + 255) / 256), 256, 0, stream>>>(kv_a.f(), kv_pass.f(),
                                                                                      krot.f(), T);
            rmsnorm_bf16(kv_pass.f(), w.kv_a_norm, kv_pass.f(), T, kLingKvLora);
            if (!lin_bf16(kv_pass.f(), T, kLingKvLora, w.kv_b_w, kLingHeads * (kLingQkNope + kLingVHead),
                          kv_b.f())) return false;
            k_ling_rope_rot_f32<<<T * kLingHeads, 32, 0, stream>>>(
                q_states.f(), T, kLingHeads, kLingHeads * (kLingQkNope + kLingQkRope),
                kLingQkNope + kLingQkRope, kLingQkNope, start_pos, m.rope_theta);
            k_ling_rope_rot_f32<<<T, 32, 0, stream>>>(krot.f(), T, 1, kLingQkRope, kLingQkRope, 0, start_pos,
                                                      m.rope_theta);
            float* kc = st.mla_k.f() + (size_t) mla_idx * st.max_seq * 16 * 192;
            float* vc = st.mla_v.f() + (size_t) mla_idx * st.max_seq * 16 * 128;
            k_ling_store_mla_kv_f32<<<(unsigned) std::min<size_t>(((size_t) T * 16 * 128 + 255) / 256, 65535), 256, 0,
                                      stream>>>(kv_b.f(), krot.f(), kc, vc, T, start_pos);
            const size_t smem = (size_t) (start_pos + T) * sizeof(float);
            dim3 grid(kLingHeads, (unsigned) T);
            k_ling_mla_attn_f32<<<grid, 128, smem, stream>>>(q_states.f(), kc, vc, mla_attn.f(), T, start_pos,
                                                             mla_scale);
            if (!lin_bf16(norm.f(), T, H, w.g_w, kLingHeads, mla_gate.f())) return false;
            const size_t an = (size_t) T * kLingProjection;
            k_ling_mla_head_gate_f32<<<(unsigned) std::min<size_t>((an + 255) / 256, 65535), 256, 0, stream>>>(
                mla_attn.f(), mla_gate.f(), T);
            if (!lin_bf16(mla_attn.f(), T, kLingProjection, w.dense_w, H, attn_out.f())) return false;
            ++mla_idx;
        } else {
            LingKdaW& w = lw.kda;
            if (!lin_bf16(norm.f(), T, H, w.q_w, kLingProjection, qbuf.f()) ||
                !lin_bf16(norm.f(), T, H, w.k_w, kLingProjection, kbuf.f()) ||
                !lin_bf16(norm.f(), T, H, w.v_w, kLingProjection, vbuf.f()) ||
                !lin_bf16(norm.f(), T, H, w.f_w, kLingProjection, fraw.f()) ||
                !lin_bf16(norm.f(), T, H, w.g_w, kLingProjection, gout.f()) ||
                !lin_bf16(norm.f(), T, H, w.b_w, kLingHeads, beta_logits.f())) return false;
            float* base = st.kda.f() + (size_t) kda_idx * kLingKdaStride;
            float* cq = base + kLingKdaState + 0 * kLingConvCache;
            float* ck = base + kLingKdaState + 1 * kLingConvCache;
            float* cv = base + kLingKdaState + 2 * kLingConvCache;
            const unsigned cgrid = (unsigned) ((kLingProjection + 127) / 128);
            k_ling_short_conv_f32<<<cgrid, 128, 0, stream>>>(qbuf.f(), w.q_conv, cq, qbuf.f(), T, kLingProjection);
            k_ling_short_conv_f32<<<cgrid, 128, 0, stream>>>(kbuf.f(), w.k_conv, ck, kbuf.f(), T, kLingProjection);
            k_ling_short_conv_f32<<<cgrid, 128, 0, stream>>>(vbuf.f(), w.v_conv, cv, vbuf.f(), T, kLingProjection);
            {
                Buf gcbuf, bcbuf, qnbuf, knbuf;
                if (!gcbuf.ensure(tp * 4, err) || !bcbuf.ensure((size_t) T * kLingHeads * 4, err) ||
                    !qnbuf.ensure(tp * 4, err) || !knbuf.ensure(tp * 4, err)) return false;
                k_ling_kda_gate_cumsum_f32<<<dim3(4, (unsigned) ((T + 63) / 64), kLingHeads), 128, 0, stream>>>(
                    fraw.f(), w.dt_bias, w.A_log, gcbuf.f(), T, m.lower_bound);
                const unsigned lgrid = (unsigned) std::min<size_t>(((size_t) T * kLingHeads + 127) / 128, 65535);
                k_ling_kda_l2norm_f32<<<lgrid, 128, 0, stream>>>(qbuf.f(), kbuf.f(), qnbuf.f(), knbuf.f(),
                                                                  T * kLingHeads);
                const unsigned bgrid = (unsigned) std::min<size_t>(((size_t) T * kLingHeads + 255) / 256, 65535);
                k_ling_kda_beta_sigmoid_f32<<<bgrid, 256, 0, stream>>>(beta_logits.f(), bcbuf.f(), T * kLingHeads);
                size_t telems = 0;
                for (int cc = 0; cc < (T + 63) / 64; ++cc)
                    telems += (size_t) kLingHeads * 20 * std::min(64, T - cc * 64) * kLingHeadDim;
                const bool use_etab = telems <= 16000000ull;  // shortcut: long prompts fall back to host exp2
                if (use_etab) {
                    if (!kda_etab_dev.ensure(telems * 4, err)) return false;
                    if (kda_etab_host.size() < telems) kda_etab_host.resize(telems);
                    const unsigned tgrid = (unsigned) std::min<size_t>((telems + 255) / 256, 65535);
                    k_ling_kda_exp2_table_f32<<<tgrid, 256, 0, stream>>>(gcbuf.f(), kda_etab_dev.f(), T, telems);
                }
                std::vector<float> hq(tp), hk(tp), hv(tp), hg(tp), hb((size_t) T * kLingHeads), ho(tp);
                CK(cudaMemcpyAsync(hq.data(), qnbuf.f(), tp * 4, cudaMemcpyDeviceToHost, stream));
                CK(cudaMemcpyAsync(hk.data(), knbuf.f(), tp * 4, cudaMemcpyDeviceToHost, stream));
                CK(cudaMemcpyAsync(hv.data(), vbuf.f(), tp * 4, cudaMemcpyDeviceToHost, stream));
                CK(cudaMemcpyAsync(hg.data(), gcbuf.f(), tp * 4, cudaMemcpyDeviceToHost, stream));
                CK(cudaMemcpyAsync(hb.data(), bcbuf.f(), (size_t) T * kLingHeads * 4, cudaMemcpyDeviceToHost, stream));
                if (use_etab)
                    CK(cudaMemcpyAsync(kda_etab_host.data(), kda_etab_dev.f(), telems * 4, cudaMemcpyDeviceToHost,
                                       stream));
                CK(cudaStreamSynchronize(stream));
                lingv3_kda_chunk_cpu(T, hq.data(), hk.data(), hv.data(), hg.data(), hb.data(),
                                     use_etab ? kda_etab_host.data() : nullptr,
                                     st.kda_host.data() + (size_t) kda_idx * kLingKdaState, ho.data());
                CK(cudaMemcpyAsync(obuf.f(), ho.data(), tp * 4, cudaMemcpyHostToDevice, stream));
            }
            k_ling_o_norm_gate_f32<<<(unsigned) (T * kLingHeads), 128, 0, stream>>>(
                obuf.f(), gout.f(), w.o_norm, obuf.f(), T * kLingHeads);
            if (!lin_bf16(obuf.f(), T, kLingProjection, w.o_w, H, attn_out.f())) return false;
            ++kda_idx;
        }
        add_inplace(cur.f(), attn_out.f(), th);
        bf16_round(cur.f(), th);
        rmsnorm_bf16(cur.f(), lw.post_norm, norm.f(), T, H);
        if (lw.dense_mlp) {
            if (!lin_bf16(norm.f(), T, H, lw.mlp_gate, pack.ff, big_gate.f()) ||
                !lin_bf16(norm.f(), T, H, lw.mlp_up, pack.ff, big_up.f())) return false;
            swiglu_bf16(big_gate.f(), big_up.f(), (size_t) T * pack.ff);
            if (!lin_bf16(big_gate.f(), T, pack.ff, lw.mlp_down, H, mlp_out.f())) return false;
        } else {
            // Shared expert MLP on the normalized hidden.
            if (!lin_bf16(norm.f(), T, H, lw.shared_gate, m.shared_inter, ex_gate.f()) ||
                !lin_bf16(norm.f(), T, H, lw.shared_up, m.shared_inter, ex_up.f())) return false;
            swiglu_bf16(ex_gate.f(), ex_up.f(), (size_t) T * m.shared_inter);
            if (!lin_bf16(ex_gate.f(), T, m.shared_inter, lw.shared_down, H, mlp_out.f())) return false;
            k_set_zero_f32<<<(unsigned) std::min<size_t>((th + 255) / 256, 65535), 256, 0, stream>>>(
                routed_out.f(), th);
            // Router: FP32 logits -> sigmoid, group-limited top-k with expert bias.
            if (!linear_f32(norm.f(), T, H, lw.moe_gate, m.n_experts, nullptr, router_logits.f(), err))
                return false;
            std::vector<float> logits((size_t) T * m.n_experts);
            CK(cudaMemcpyAsync(logits.data(), router_logits.f(), logits.size() * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            std::vector<int32_t> tok_list((size_t) slots);
            std::vector<float> w_list((size_t) slots);
            std::vector<int> counts((size_t) m.n_experts, 0);
            std::vector<int> sel_e((size_t) T * m.top_k);
            std::vector<float> sel_w((size_t) T * m.top_k);
            const int gsize = m.n_experts / m.n_group;
            for (int t = 0; t < T; ++t) {
                float sc[128], sr[128];
                for (int e = 0; e < m.n_experts; ++e) {
                    const float v = logits[(size_t) t * m.n_experts + e];
                    sc[e] = 1.f / (1.f + expf(-v));
                    sr[e] = sc[e] + lw.moe_expert_bias[(size_t) e];
                }
                float gs[8];
                for (int g = 0; g < m.n_group; ++g) {
                    float a = -INFINITY, b = -INFINITY;
                    for (int x = 0; x < gsize; ++x) {
                        const float v = sr[(size_t) g * gsize + x];
                        if (v > a) { b = a; a = v; } else if (v > b) b = v;
                    }
                    gs[g] = a + b;
                }
                bool gpick[8] = {};
                for (int g = 0; g < m.topk_group; ++g) {
                    int best = -1;
                    float bv = -INFINITY;
                    for (int k = 0; k < m.n_group; ++k) {
                        if (!gpick[k] && (gs[k] > bv || (gs[k] == bv && (best < 0 || k < best)))) {
                            bv = gs[k]; best = k;
                        }
                    }
                    gpick[best] = true;
                }
                int idx[8];
                for (int j = 0; j < m.top_k; ++j) {
                    int best = -1;
                    float bv = -INFINITY;
                    for (int e = 0; e < m.n_experts; ++e) {
                        if (!gpick[e / gsize]) continue;
                        bool used = false;
                        for (int jj = 0; jj < j; ++jj) if (idx[jj] == e) { used = true; break; }
                        if (used) continue;
                        if (sr[e] > bv || (sr[e] == bv && (best < 0 || e < best))) { bv = sr[e]; best = e; }
                    }
                    idx[j] = best;
                }
                float sum = 1e-20f;
                for (int j = 0; j < m.top_k; ++j) sum += sc[idx[j]];
                for (int j = 0; j < m.top_k; ++j) {
                    const int e = idx[j];
                    sel_e[(size_t) t * m.top_k + j] = e;
                    sel_w[(size_t) t * m.top_k + j] = sc[e] / sum * m.routed_scale;
                    ++counts[(size_t) e];
                }
            }
            std::vector<int> off((size_t) m.n_experts + 1, 0);
            for (int e = 0; e < m.n_experts; ++e) off[(size_t) e + 1] = off[(size_t) e] + counts[(size_t) e];
            std::vector<int> cursor(off.begin(), off.end() - 1);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < m.top_k; ++j) {
                    const int e = sel_e[(size_t) t * m.top_k + j];
                    const int at = cursor[(size_t) e]++;
                    tok_list[(size_t) at] = t;
                    w_list[(size_t) at] = sel_w[(size_t) t * m.top_k + j];
                }
            }
            CK(cudaMemcpyAsync(meta_tok_d.f(), tok_list.data(), (size_t) slots * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(meta_w_d.f(), w_list.data(), (size_t) slots * 4, cudaMemcpyHostToDevice, stream));
            for (int e = 0; e < m.n_experts; ++e) {
                const int n = counts[(size_t) e];
                if (!n) continue;
                const int32_t* tok = reinterpret_cast<const int32_t*>(meta_tok_d.f()) + off[(size_t) e];
                const float* wt = meta_w_d.f() + off[(size_t) e];
                const dim3 grid((unsigned) ((H + 255) / 256), (unsigned) n);
                k_ling_gather_rows_f32<<<grid, 256, 0, stream>>>(norm.f(), tok, ex_in.f(), n, H);
                LingExpertW& ew = lw.experts[(size_t) e];
                if (!lin_bf16(ex_in.f(), n, H, ew.gate_w, m.moe_inter, ex_gate.f()) ||
                    !lin_bf16(ex_in.f(), n, H, ew.up_w, m.moe_inter, ex_up.f())) return false;
                swiglu_bf16(ex_gate.f(), ex_up.f(), (size_t) n * m.moe_inter);
                if (!lin_bf16(ex_gate.f(), n, m.moe_inter, ew.down_w, H, ex_out.f())) return false;
                k_ling_scatter_add_rows_f32<<<grid, 256, 0, stream>>>(routed_out.f(), ex_out.f(), tok, wt, n, H);
            }
            bf16_round(routed_out.f(), th);
            add_inplace(mlp_out.f(), routed_out.f(), th);
            bf16_round(mlp_out.f(), th);
        }
        add_inplace(cur.f(), mlp_out.f(), th);
        bf16_round(cur.f(), th);
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            err = std::string("lingv3 kernel: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    rmsnorm_bf16(cur.f(), m.final_norm, out, T, H);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("lingv3 forward: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}
