// src/models/voxcpm2/impl.cuh - Runtime::Impl state, pack loading, weight binding and geometry checks.
// All MiniCPM4 activations live in F32 buffers holding BF16-rounded values (torch's bf16 op semantics), exactly
// like the FireRedTTS3 runtime; the AudioVAE is plain F32.

struct McpmLayerW {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;  // BF16 values converted to F32 at load
    const void *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;  // BF16 [qdim,H] [kvdim,H] [kvdim,H] [H,qdim]
    const void *gate = nullptr, *up = nullptr, *down = nullptr;         // BF16 [FF,H] [FF,H] [H,FF]
};

struct McpmW {
    int n_layers = 0, H = 0, FF = 0, NH = 0, NKV = 0, HD = 0, qdim = 0, kvdim = 0;
    float eps = 1e-5f;
    bool rope = true;  // the residual LM runs with residual_lm_no_rope
    std::vector<McpmLayerW> layers;
    const float* final_norm = nullptr;
};

struct LinW {
    const void* w = nullptr;  // BF16 [out, in]
    const float* b = nullptr;  // BF16 values as F32, null when the layer has no bias
    int in = 0, out = 0;
};

// AudioVAE conv descriptors: the folded weight is torch layout ([cout, cin/groups, k] for Conv1d,
// [cin, cout/groups, k] for ConvTranspose1d), the bias is F32 as released.
struct VaeConv {
    const float *w = nullptr, *b = nullptr;
    int cin = 0, cout = 0, k = 0, groups = 1;
};

// CausalResidualUnit: snake, depthwise k7 at dilation d (left pad 6d), snake, 1x1, plus the residual.
struct VaeUnit {
    const float *a0 = nullptr, *a2 = nullptr;
    VaeConv c1, c3;
};

struct VaeEncBlock {
    VaeUnit u[3];
    const float* a3 = nullptr;
    VaeConv down;  // CausalConv1d cin->cout, k=2s, left pad s
    int stride = 1;
};

struct VaeDecBlock {
    const float *scale = nullptr, *bias = nullptr;  // sr-condition row for the output sample rate
    const float* a0 = nullptr;
    VaeConv up;  // CausalTransposeConv1d cin->cout, k=2s, trimmed by s
    VaeUnit u[3];
    int stride = 1;
};

struct Runtime::Impl {
    std::string err_probe;
    bool loaded = false;
    Pack pack;
    std::vector<float> dbg;  ///< SynthParams::debug_capture staging: [lm | residual | dit]
    cudaStream_t load_stream = nullptr;  // pack loading and weight conversion only (single-threaded)
    cublasHandle_t load_blas = nullptr;
    uint8_t* base = nullptr;
    size_t base_bytes = 0;

    struct TensorF {
        const void* p = nullptr;
        bool bf16 = false;
        std::vector<int64_t> shape;
    };
    std::unordered_map<std::string, TensorF> ts;
    std::vector<void*> owned;

    // torch runs a biased bf16 nn.Linear through cublasLtMatmul with a BIAS epilogue (bf16 D, f32
    // accumulate, first heuristic algo).  Legacy GemmEx with a separate bias add picks a different
    // kernel and lands 1-2 BF16 ulp off, which the chaotic VoxCPM2 decode loop cannot absorb.
    struct LtPlan {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };

    // Per-thread inference context: concurrent synthesize() calls get distinct
    // streams, cuBLAS handles and BF16 scratch, so the adapter can run slots
    // in parallel without a global lock.
    struct WorkCtx {
        cudaStream_t stream = nullptr;
        cublasHandle_t blas = nullptr;
        cublasLtHandle_t lt = nullptr;
        Buf bf_x, bf_y, bf_b, lt_ws;
        std::unordered_map<uint64_t, LtPlan> lt_plans;
        ~WorkCtx() {
            // Drain before destroying: cudaStreamDestroy does not wait for pending
            // kernels (CUDA >= 10), and the bf_x/bf_y Buf destructors that follow
            // would release blocks into DevicePool unsynced on an error-path exit.
            if (stream) cudaStreamSynchronize(stream);
            tls_stream_slot() = nullptr;  // Buf members release after this; skip their sync
            for (auto& [k, p] : lt_plans) {
                if (p.op) cublasLtMatmulDescDestroy(p.op);
                if (p.a) cublasLtMatrixLayoutDestroy(p.a);
                if (p.b) cublasLtMatrixLayoutDestroy(p.b);
                if (p.c) cublasLtMatrixLayoutDestroy(p.c);
            }
            if (lt) cublasLtDestroy(lt);
            if (blas) cublasDestroy(blas);
            if (stream) cudaStreamDestroy(stream);
        }
    };
    static WorkCtx& work_ctx() {
        thread_local WorkCtx ctx;
        if (!ctx.stream) {
            cudaStream_t s = nullptr;
            // On create failure stay on the legacy default stream: it is serialized
            // with every blocking stream, so pool recycling stays sync-safe.
            if (cudaStreamCreate(&s) == cudaSuccess) ctx.stream = s;
        }
        if (!ctx.blas) {
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
                cublasSetStream(h, ctx.stream);
                ctx.blas = h;
            }
        }
        if (!ctx.lt) {
            cublasLtHandle_t h = nullptr;
            ctx.lt = cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS ? h : nullptr;
        }
        return ctx;
    }
    cudaStream_t stream() const {
        const cudaStream_t s = work_ctx().stream;
        tls_stream_slot() = s;
        return s;
    }
    cublasHandle_t blas() const { return work_ctx().blas; }

    // ---- weights
    McpmW base_lm, residual_lm, enc_model, dit_model;
    const uint16_t* embed = nullptr;       // base_lm.embed_tokens.weight BF16
    const float* special_token = nullptr;  // feat_encoder.special_token as F32 [1024]
    LinW enc_in, enc_to_lm, lm_to_dit, res_to_dit, fusion, fsq_in, fsq_out, stop_proj, stop_head;
    LinW dit_in, dit_cond, dit_out, t_l1, t_l2, dt_l1, dt_l2;

    // ---- tables (F32, device)
    const float *rope_cos = nullptr, *rope_sin = nullptr;  // [max_length, HD]
    const float* sinpos_k = nullptr;                       // [DH/2] BF16-rounded exp values

    // ---- KV arenas: per layer [max_length rows][kvdim] F32 (BF16 values); base and residual counters are host-side
    float *base_kv = nullptr, *res_kv = nullptr;
    size_t kv_layer_stride = 0;  // floats per (layer, K-or-V): max_length * kvdim
    int kv_cache_len = 0;        // StaticKVCache.max_length (the reference attends/GEMMs over this width)

    VaeConv vae_in, vae_fc_mu, vae_d0, vae_d1, vae_out;
    std::vector<VaeEncBlock> vae_eblocks;
    std::vector<VaeDecBlock> vae_dblocks;
    const float* vae_a_final = nullptr;
    int vae_sr_bucket = 3;

    ~Impl() {
        for (void* p : owned) cudaFree(p);
        if (base_kv) cudaFree(base_kv);
        if (res_kv) cudaFree(res_kv);
        if (load_blas) cublasDestroy(load_blas);
        if (load_stream) cudaStreamDestroy(load_stream);
        if (base) cudaFree(base);
    }

    bool init(std::string& err) {
        if (cublasCreate(&load_blas) != CUBLAS_STATUS_SUCCESS) {
            err = "voxcpm2: cannot create cuBLAS handle";
            return false;
        }
        if (cudaStreamCreate(&load_stream) != cudaSuccess) {
            err = "voxcpm2: cannot create CUDA stream";
            return false;
        }
        cublasSetStream(load_blas, load_stream);
        return true;
    }

    bool load_pack(const std::string& path, std::string& err) {
        if (!pack.open(path, err)) return false;
        const uint64_t host_bytes = pack.gguf.bytes;
        if (host_bytes == 0) { err = "voxcpm2: empty gguf section"; return false; }
        base_bytes = host_bytes;
        CK(cudaMalloc((void**) &base, (size_t) host_bytes));
        constexpr uint64_t kChunk = 64ull << 20;
        const size_t stage_bytes = (size_t) std::min<uint64_t>(kChunk, host_bytes) + 4096;
        uint8_t* raw[2] = {nullptr, nullptr};
        uint8_t* stage[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            if (cudaHostAlloc((void**) &raw[i], stage_bytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "voxcpm2: cannot allocate load staging";
                ok = false;
                break;
            }
            stage[i] = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw[i]) + 4095) & ~(uintptr_t) 4095);
        }
        uint64_t done = 0;
        for (int idx = 0; ok && done < host_bytes; ++idx) {
            const int slot = idx & 1;
            const uint64_t len = std::min<uint64_t>(kChunk, host_bytes - done);
            if (idx >= 2) {
                const cudaError_t e = cudaEventSynchronize(ev[slot]);
                if (e != cudaSuccess) { err = std::string("voxcpm2: staging sync: ") + cudaGetErrorString(e); ok = false; break; }
            }
            if (!core::read_range_at(pack.gguf, done, stage[slot], len, err)) { ok = false; break; }
            const cudaError_t ce = cudaMemcpyAsync(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice, load_stream);
            if (ce != cudaSuccess) { err = std::string("voxcpm2: load copy: ") + cudaGetErrorString(ce); ok = false; break; }
            const cudaError_t re = cudaEventRecord(ev[slot], load_stream);
            if (re != cudaSuccess) { err = std::string("voxcpm2: staging event: ") + cudaGetErrorString(re); ok = false; break; }
            done += len;
        }
        if (ok) {
            const cudaError_t se = cudaStreamSynchronize(load_stream);
            if (se != cudaSuccess) { err = std::string("voxcpm2: load sync: ") + cudaGetErrorString(se); ok = false; }
        }
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            if (raw[i]) cudaFreeHost(raw[i]);
        }
        if (!ok) return false;
        for (const auto& t : pack.tensors) {
            TensorF tf;
            tf.p = base + t.offset;
            tf.bf16 = t.type == "BF16";
            tf.shape = t.shape;
            ts.emplace(t.name, std::move(tf));
        }
        return bind_weights(err);
    }

    const TensorF* get_any(const std::string& name) const {
        const auto it = ts.find(name);
        return it == ts.end() ? nullptr : &it->second;
    }

    bool check_shape(const std::string& name, const TensorF& t, std::initializer_list<int64_t> shape,
                     std::string& err) const {
        if (t.shape.size() != shape.size()) {
            err = "voxcpm2: " + name + " rank mismatch";
            return false;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t.shape[(size_t) i++] != d) {
                err = "voxcpm2: " + name + " shape mismatch";
                return false;
            }
        }
        return true;
    }

    const float* f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const auto it = ts.find(name);
        if (it == ts.end()) { err = "voxcpm2: missing tensor " + name; return nullptr; }
        if (it->second.bf16) { err = "voxcpm2: " + name + " is BF16, expected F32"; return nullptr; }
        if (!check_shape(name, it->second, shape, err)) return nullptr;
        return reinterpret_cast<const float*>(it->second.p);
    }

    const uint16_t* bf16p(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const auto it = ts.find(name);
        if (it == ts.end()) { err = "voxcpm2: missing tensor " + name; return nullptr; }
        if (!it->second.bf16) { err = "voxcpm2: " + name + " is F32, expected BF16"; return nullptr; }
        if (!check_shape(name, it->second, shape, err)) return nullptr;
        return reinterpret_cast<const uint16_t*>(it->second.p);
    }

    // A BF16 tensor converted to F32 (holding the same BF16-rounded values), for norms, biases and small vectors
    // that feed the F32 activation buffers.
    const float* to_f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) {
        const TensorF* t = get_any(name);
        if (!t) { err = "voxcpm2: missing tensor " + name; return nullptr; }
        if (!check_shape(name, *t, shape, err)) return nullptr;
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t) d;
        float* dst = nullptr;
        if (cudaMalloc((void**) &dst, n * 4) != cudaSuccess) { err = "voxcpm2: out of memory for " + name; return nullptr; }
        owned.push_back(dst);
        if (t->bf16) {
            k_bf16_to_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, load_stream>>>(
                reinterpret_cast<const uint16_t*>(t->p), dst, n);
        } else if (cudaMemcpyAsync(dst, t->p, n * 4, cudaMemcpyDeviceToDevice, load_stream) != cudaSuccess) {
            err = "voxcpm2: memcpy " + name;
            return nullptr;
        }
        return dst;
    }

    bool bind_mcpm(McpmW& m, const std::string& prefix, int n_layers, int H, int FF, int NH, int NKV, int HD,
                   float eps, bool rope, std::string& err) {
        m.n_layers = n_layers; m.H = H; m.FF = FF; m.NH = NH; m.NKV = NKV; m.HD = HD;
        m.qdim = NH * HD; m.kvdim = NKV * HD;
        m.eps = eps; m.rope = rope;
        m.final_norm = to_f32(prefix + ".norm.weight", {H}, err);
        if (!err.empty()) return false;
        m.layers.clear();
        m.layers.reserve((size_t) n_layers);
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = prefix + ".layers." + std::to_string(l) + ".";
            McpmLayerW w;
            w.attn_norm = to_f32(p + "input_layernorm.weight", {H}, err);
            w.ffn_norm = to_f32(p + "post_attention_layernorm.weight", {H}, err);
            w.q = bf16p(p + "self_attn.q_proj.weight", {(int64_t) m.qdim, H}, err);
            w.k = bf16p(p + "self_attn.k_proj.weight", {(int64_t) m.kvdim, H}, err);
            w.v = bf16p(p + "self_attn.v_proj.weight", {(int64_t) m.kvdim, H}, err);
            w.o = bf16p(p + "self_attn.o_proj.weight", {H, (int64_t) m.qdim}, err);
            w.gate = bf16p(p + "mlp.gate_proj.weight", {FF, H}, err);
            w.up = bf16p(p + "mlp.up_proj.weight", {FF, H}, err);
            w.down = bf16p(p + "mlp.down_proj.weight", {H, FF}, err);
            if (!err.empty()) return false;
            m.layers.push_back(w);
        }
        return true;
    }

    bool bind_lin(LinW& l, const std::string& name, int out, int in, bool bias, std::string& err) {
        l.w = bf16p(name + ".weight", {out, in}, err);
        if (!err.empty()) return false;
        l.in = in; l.out = out;
        if (bias) {
            l.b = to_f32(name + ".bias", {out}, err);
            if (!err.empty()) return false;
        }
        return true;
    }

    const float* vae_f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) {
        return f32("audiovae." + name, shape, err);
    }

    bool bind_vae_conv(VaeConv& c, const std::string& name, int cout, int cin, int k, int groups,
                       bool bias, std::string& err, bool transpose = false) {
        // Conv1d weight [cout, cin/groups, k]; ConvTranspose1d weight [cin, cout/groups, k].
        c.w = transpose ? vae_f32(name + ".weight", {cin, cout / groups, k}, err)
                        : vae_f32(name + ".weight", {cout, cin / groups, k}, err);
        if (!err.empty()) return false;
        if (bias) {
            c.b = vae_f32(name + ".bias", {cout}, err);
            if (!err.empty()) return false;
        }
        c.cin = cin; c.cout = cout; c.k = k; c.groups = groups;
        return true;
    }

    bool bind_vae_unit(VaeUnit& u, const std::string& prefix, int dim, int dilation, std::string& err) {
        u.a0 = vae_f32(prefix + ".block.0.alpha", {1, dim, 1}, err);
        if (!err.empty()) return false;
        if (!bind_vae_conv(u.c1, prefix + ".block.1", dim, dim, 7, dim, true, err)) return false;
        u.a2 = vae_f32(prefix + ".block.2.alpha", {1, dim, 1}, err);
        if (!err.empty()) return false;
        if (!bind_vae_conv(u.c3, prefix + ".block.3", dim, dim, 1, 1, true, err)) return false;
        u.c1.k = 7;
        u.c1.groups = dim;
        (void) dilation;  // dilation 1/3/9 -> left pad 6*d, chosen at call time
        return true;
    }

    bool bind_vae(std::string& err) {
        // The converter asserts the released codec variant: encoder_dim 128 doubling through [2,5,8,8],
        // decoder_dim 2048 halving through [8,6,5,2,2,2], depthwise residual units, sr bucket row 3.
        const int enc_rates[4] = {2, 5, 8, 8};
        const int dec_rates[6] = {8, 6, 5, 2, 2, 2};
        const int dil[3] = {1, 3, 9};
        int d = 128;  // encoder_dim, fixed by the pack contract
        if (const core::Json* avc = pack.config.get("audio_vae_config");
            avc && avc->get("encoder_dim") && avc->get("encoder_dim")->is_number())
            d = (int) avc->get("encoder_dim")->num();
        if (d != 128) { err = "voxcpm2: audio_vae encoder_dim other than 128"; return false; }
        if (!bind_vae_conv(vae_in, "encoder.block.0", d, 1, 7, 1, true, err)) return false;
        vae_eblocks.assign(4, VaeEncBlock{});
        for (int i = 0; i < 4; ++i) {
            VaeEncBlock& b = vae_eblocks[(size_t) i];
            const int cin = d * (1 << i), cout = d * (1 << (i + 1));
            const std::string base = "encoder.block." + std::to_string(i + 1) + ".block";
            for (int j = 0; j < 3; ++j)
                if (!bind_vae_unit(b.u[j], base + "." + std::to_string(j), cin, dil[j], err)) return false;
            b.a3 = vae_f32(base + ".3.alpha", {1, cin, 1}, err);
            if (!err.empty()) return false;
            b.stride = enc_rates[i];
            if (!bind_vae_conv(b.down, base + ".4", cout, cin, 2 * b.stride, 1, true, err)) return false;
        }
        const int dec = 2048, lat = 64;
        if (!bind_vae_conv(vae_fc_mu, "encoder.fc_mu", lat, dec, 3, 1, true, err)) return false;
        if (!bind_vae_conv(vae_d0, "decoder.model.0", lat, lat, 7, lat, true, err)) return false;
        if (!bind_vae_conv(vae_d1, "decoder.model.1", dec, lat, 1, 1, true, err)) return false;
        vae_dblocks.assign(6, VaeDecBlock{});
        for (int i = 0; i < 6; ++i) {
            VaeDecBlock& b = vae_dblocks[(size_t) i];
            const int cin = dec >> i, cout = dec >> (i + 1);
            const std::string base = "decoder.model." + std::to_string(2 + i) + ".block";
            const std::string cond = "decoder.sr_cond_model." + std::to_string(2 + i);
            const float* sc = vae_f32(cond + ".scale_embed.weight", {4, cin}, err);
            if (!err.empty()) return false;
            const float* bi = vae_f32(cond + ".bias_embed.weight", {4, cin}, err);
            if (!err.empty()) return false;
            b.scale = sc + (size_t) vae_sr_bucket * cin;
            b.bias = bi + (size_t) vae_sr_bucket * cin;
            b.a0 = vae_f32(base + ".0.alpha", {1, cin, 1}, err);
            if (!err.empty()) return false;
            b.stride = dec_rates[i];
            if (!bind_vae_conv(b.up, base + ".1", cout, cin, 2 * b.stride, 1, true, err, /*transpose=*/true))
                return false;
            for (int j = 0; j < 3; ++j)
                if (!bind_vae_unit(b.u[j], base + "." + std::to_string(2 + j), cout, dil[j], err)) return false;
        }
        vae_a_final = vae_f32("decoder.model.8.alpha", {1, 32, 1}, err);
        if (!err.empty()) return false;
        if (!bind_vae_conv(vae_out, "decoder.model.9", 1, 32, 7, 1, true, err)) return false;
        return true;
    }

    bool bind_weights(std::string& err) {
        const Pack& g = pack;
        embed = bf16p("base_lm.embed_tokens.weight", {g.vocab, g.hidden}, err);
        if (!err.empty()) return false;
        if (!bind_mcpm(base_lm, "base_lm", g.n_layers, g.hidden, g.ff, g.n_heads, g.n_kv, g.head_dim, g.eps, true, err))
            return false;
        if (!bind_mcpm(residual_lm, "residual_lm", g.residual_layers, g.hidden, g.ff, g.n_heads, g.n_kv, g.head_dim,
                       g.eps, !g.residual_no_rope, err))
            return false;
        if (!bind_mcpm(enc_model, "feat_encoder.encoder", g.enc_layers, g.enc_hidden, g.enc_ff, g.enc_heads, g.n_kv,
                       g.head_dim, g.eps, true, err))
            return false;
        if (!bind_mcpm(dit_model, "feat_decoder.estimator.decoder", g.dit_layers, g.dit_hidden, g.dit_ff,
                       g.dit_heads, g.n_kv, g.head_dim, g.eps, true, err))
            return false;
        special_token = to_f32("feat_encoder.special_token", {1, 1, 1, g.enc_hidden}, err);
        if (!err.empty()) return false;
        if (!bind_lin(enc_in, "feat_encoder.in_proj", g.enc_hidden, g.latent_dim, true, err)) return false;
        if (!bind_lin(enc_to_lm, "enc_to_lm_proj", g.hidden, g.enc_hidden, true, err)) return false;
        if (!bind_lin(lm_to_dit, "lm_to_dit_proj", g.dit_hidden, g.hidden, true, err)) return false;
        if (!bind_lin(res_to_dit, "res_to_dit_proj", g.dit_hidden, g.hidden, true, err)) return false;
        if (!bind_lin(fusion, "fusion_concat_proj", g.hidden, 2 * g.hidden, true, err)) return false;
        if (!bind_lin(fsq_in, "fsq_layer.in_proj", g.fsq_latent, g.hidden, true, err)) return false;
        if (!bind_lin(fsq_out, "fsq_layer.out_proj", g.hidden, g.fsq_latent, true, err)) return false;
        if (!bind_lin(stop_proj, "stop_proj", g.hidden, g.hidden, true, err)) return false;
        if (!bind_lin(stop_head, "stop_head", 2, g.hidden, false, err)) return false;
        if (!bind_lin(dit_in, "feat_decoder.estimator.in_proj", g.dit_hidden, g.latent_dim, true, err)) return false;
        if (!bind_lin(dit_cond, "feat_decoder.estimator.cond_proj", g.dit_hidden, g.latent_dim, true, err)) return false;
        if (!bind_lin(dit_out, "feat_decoder.estimator.out_proj", g.latent_dim, g.dit_hidden, true, err)) return false;
        const std::string tm = "feat_decoder.estimator.time_mlp", dm = "feat_decoder.estimator.delta_time_mlp";
        if (!bind_lin(t_l1, tm + ".linear_1", g.dit_hidden, g.dit_hidden, true, err)) return false;
        if (!bind_lin(t_l2, tm + ".linear_2", g.dit_hidden, g.dit_hidden, true, err)) return false;
        if (!bind_lin(dt_l1, dm + ".linear_1", g.dit_hidden, g.dit_hidden, true, err)) return false;
        if (!bind_lin(dt_l2, dm + ".linear_2", g.dit_hidden, g.dit_hidden, true, err)) return false;
        if (!bind_vae(err)) return false;
        return build_tables(err);
    }

    // RoPE cos/sin and the SinusoidalPosEmb kernel row, computed on device with the reference's F32 op order.
    bool build_tables(std::string& err) {
        const core::Json* lm = pack.config.get("lm_config");
        const core::Json* rs = lm ? lm->get("rope_scaling") : nullptr;
        const core::Json* sf = rs ? rs->get("short_factor") : nullptr;
        if (!sf || !sf->is_array()) { err = "voxcpm2: config has no short_factor"; return false; }
        const int half = base_lm.HD / 2;
        std::vector<float> shortf((size_t) half);
        for (int j = 0; j < half; ++j) shortf[(size_t) j] = (float) sf->items[(size_t) j].num();
        float* sf_dev = nullptr;
        CK(cudaMalloc((void**) &sf_dev, (size_t) half * 4));
        owned.push_back(sf_dev);
        CK(cudaMemcpy(sf_dev, shortf.data(), (size_t) half * 4, cudaMemcpyHostToDevice));
        const int rows = pack.max_length;
        CK(cudaMalloc((void**) (void*) &rope_cos, (size_t) rows * base_lm.HD * 4));
        owned.push_back((void*) rope_cos);
        CK(cudaMalloc((void**) (void*) &rope_sin, (size_t) rows * base_lm.HD * 4));
        owned.push_back((void*) rope_sin);
        dim3 grid((unsigned) std::max(1, (half + 127) / 128), (unsigned) rows);
        k_rope_table<<<grid, 128, 0, load_stream>>>(sf_dev, (float*) rope_cos, (float*) rope_sin, rows, half,
                                                    pack.rope_theta);
        CK(cudaMalloc((void**) (void*) &sinpos_k, (size_t) dit_model.H / 2 * 4));
        owned.push_back((void*) sinpos_k);
        const float neg_emb = (float) (-std::log(10000.0) / (dit_model.H / 2 - 1));
        k_sinposemb_table<<<(unsigned) (dit_model.H / 2 + 255) / 256, 256, 0, load_stream>>>(
            (float*) sinpos_k, dit_model.H / 2, neg_emb);
        CK(cudaStreamSynchronize(load_stream));
        // KV arenas: 2 tensors x n_layers x max_length x kvdim F32 per stack.
        kv_layer_stride = (size_t) rows * base_lm.kvdim;
        kv_cache_len = rows;
        CK(cudaMalloc((void**) &base_kv, kv_layer_stride * 2 * (size_t) base_lm.n_layers * 4));
        CK(cudaMalloc((void**) &res_kv, kv_layer_stride * 2 * (size_t) residual_lm.n_layers * 4));
        return true;
    }

    // ---- tensor access used by ops
    const float* cp_raw(const std::string&, std::string& err) const {
        err = "voxcpm2: unused";
        return nullptr;
    }

    // PyTorch SDPA math backend over F32 buffers holding BF16 values: scale split across q and k^T, cuBLAS
    // batched GEMMs, optional causal mask, PyTorch's warp-softmax reduction order.
    bool attention_math_dev(const float* q, const float* k, const float* v, float* out, int B, int S, int NH,
                            int NKV, int HD, int qdim, int kvdim, int causal, double scale, std::string& err) {
        const int BNH = B * NH;
        const size_t qn = (size_t) B * NH * S * HD;
        const size_t sn = (size_t) BNH * S * S;
        Buf qp, kp, vp, sc, pr, op;
        if (!qp.ensure(qn * 4, err) || !kp.ensure(qn * 4, err) || !vp.ensure(qn * 4, err) ||
            !sc.ensure(sn * 4, err) || !pr.ensure(sn * 4, err) || !op.ensure(qn * 4, err))
            return false;
        const float split = (float) std::sqrt(scale);
        const unsigned pgrid = (unsigned) std::min<size_t>((qn + 255) / 256, 65535);
        k_attn_pack_q_f32<<<pgrid, 256, 0, stream()>>>(q, qp.f(), B, S, NH, HD, qdim, split);
        k_attn_pack_kt_f32<<<pgrid, 256, 0, stream()>>>(k, kp.f(), B, S, NH, NKV, HD, kvdim, split);
        k_attn_pack_v_f32<<<pgrid, 256, 0, stream()>>>(v, vp.f(), B, S, NH, NKV, HD, kvdim);
        const float alpha = 1.f, beta = 0.f;
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, S, S, HD, &alpha, kp.f(), S,
                                     (long long) HD * S, qp.f(), HD, (long long) S * HD, &beta, sc.f(), S,
                                     (long long) S * S, BNH));
        if (causal) {
            const unsigned sgrid = (unsigned) std::min<size_t>((sn + 255) / 256, 65535);
            k_attn_causal_mask_f32<<<sgrid, 256, 0, stream()>>>(sc.f(), BNH, S);
        }
        const long rows = (long) BNH * S;
        k_attn_softmax_rows_f32<<<(unsigned) ((rows + 127) / 128), 128, 0, stream()>>>(sc.f(), pr.f(), rows, S);
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, HD, S, S, &alpha, vp.f(), HD,
                                     (long long) S * HD, pr.f(), S, (long long) S * S, &beta, op.f(), HD,
                                     (long long) S * HD, BNH));
        k_attn_scatter_out_f32<<<pgrid, 256, 0, stream()>>>(op.f(), out, B, S, NH, HD, qdim);
        return true;
    }

    // Exact PyTorch BF16 SDPA math backend for a single decode query row over KV-cache rows [k0, k0+klen).
    bool attention_math_decode_dev(const float* q_post, const float* kc_layer, const float* vc_layer, int k0,
                                   int klen, int nh, int nkv, int hd, int kvdim, int cache_len, float* out,
                                   double scale, std::string& err) {
        // torch's SDPA math backend (in-process proven): qs = q_f32 * ss and kT_scaled = kT * ss with
        // ss = sqrt(1/sqrt(hd)) applied to BOTH operands before the f32 matmul (the aT variant with q
        // unscaled / k full-scale is OFF by 1 knife-edge bf16 element at L7). Score GEMM runs compact-klen
        // (bit-identical: zero-padded rows contribute exact +0 to every partial); softmax and PV run over
        // the FULL cache length so the reduction tree groups match torch's (compact PV flips L7 (4,122)).
        const float ss = (float) std::sqrt((double) scale);
        const size_t qn = (size_t) nh * hd, kn = (size_t) nh * hd * klen, vn = (size_t) nh * hd * cache_len;
        Buf qp, kp, vp, sc, pr, op;
        if (!qp.ensure(qn * 4, err) || !kp.ensure(kn * 4, err) || !vp.ensure(vn * 4, err) ||
            !sc.ensure((size_t) nh * klen * 4, err) || !pr.ensure((size_t) nh * cache_len * 4, err) ||
            !op.ensure(qn * 4, err))
            return false;
        const unsigned qgrid = (unsigned) std::min<size_t>((qn + 255) / 256, 65535);
        const unsigned kgrid = (unsigned) std::min<size_t>((kn + 255) / 256, 65535);
        const unsigned vgrid = (unsigned) std::min<size_t>((vn + 255) / 256, 65535);
        k_attn_pack_q_bf16_f32<<<qgrid, 256, 0, stream()>>>(q_post, qp.f(), nh, hd, ss);
        k_attn_pack_k_cache_bf16_f32<<<kgrid, 256, 0, stream()>>>(kc_layer, kp.f(), nh, nkv, klen, k0, hd, kvdim,
                                                                  ss);
        k_attn_pack_v_cache_full_bf16_f32<<<vgrid, 256, 0, stream()>>>(vc_layer, vp.f(), nh, nkv, klen, k0, hd,
                                                                       kvdim, cache_len);
        const float alpha = 1.f, beta = 0.f;
        const long long kstride = (long long) hd * klen;
        // torch's bmm maps the transposed-key operand to gemm(OP_T, OP_N, m=klen, n=1, k=hd) — the same
        // math we did with (OP_N, OP_N, m=1) but a different cuBLAS kernel, which flips knife-edge sums.
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_T, CUBLAS_OP_N, klen, 1, hd, &alpha, kp.f(), hd, kstride,
                                     qp.f(), hd, (long long) hd, &beta, sc.f(), klen, (long long) klen, nh));
        const long rows = (long) nh;
        k_attn_softmax_decode_rows_f32<<<(unsigned) rows, 1, 0, stream()>>>(sc.f(), pr.f(), rows, klen, cache_len);
        const long long vstride = (long long) hd * cache_len;
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, hd, 1, cache_len, &alpha, vp.f(), hd,
                                     vstride, pr.f(), cache_len, (long long) cache_len, &beta, op.f(), hd,
                                     (long long) hd, nh));
        CK(cudaMemcpyAsync(out, op.f(), qn * 4, cudaMemcpyDeviceToDevice, stream()));
        return true;
    }

    // Y[M,N] = X[M,K] * W[N,K]^T (+ bias), F32 GEMM: the VAE and any F32-domain linear.
    bool linear_f32(const float* x, int M, int K, const float* w, int N, const float* bias, float* y,
                    std::string& err) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_32F, K, x, CUDA_R_32F, K,
                        &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (bias) {
            dim3 grid((unsigned) std::max(1, (N + 255) / 256), (unsigned) M);
            k_add_bias_f32<<<grid, 256, 0, stream()>>>(y, bias, M, N);
        }
        return true;
    }

    // Autocast BF16 linear: x cast to BF16, BF16 weight (and BF16-rounded bias). Bias-free projections use the
    // BF16-output GEMM cuBLAS path PyTorch picks for matmul (includes its reduced-precision reduction);
    // biased ones accumulate F32, add the bias and round once to BF16.
    bool linear_bf16_f32(const float* x, int M, int K, const void* w, int N, const float* bias, float* y,
                         std::string& err) {
        const size_t xn = (size_t) M * K, yn = (size_t) M * N;
        if (!work_ctx().bf_x.ensure(xn * 2, err)) return false;
        k_f32_to_bf16<<<(unsigned) std::min<size_t>((xn + 255) / 256, 65535), 256, 0, stream()>>>(
            x, work_ctx().bf_x.u16(), xn);
        const float alpha = 1.f, beta = 0.f;
        if (!bias) {
            if (!work_ctx().bf_y.ensure(yn * 2, err)) return false;
            CB(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K, work_ctx().bf_x.u16(),
                            CUDA_R_16BF, K, &beta, work_ctx().bf_y.u16(), CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
            k_bf16_to_f32<<<(unsigned) std::min<size_t>((yn + 255) / 256, 65535), 256, 0, stream()>>>(
                work_ctx().bf_y.u16(), y, yn);
            return true;
        }
        // torch's gemm_and_bias: cublasLtMatmul, BF16 D, BIAS epilogue, 32 MiB workspace (torch 2.12 default),
        // first heuristic algo.
        const size_t wsz = 33554432;
        WorkCtx& wc = work_ctx();
        const uint64_t key = ((uint64_t) (unsigned) M << 42) | ((uint64_t) (unsigned) K << 21) | (uint64_t) (unsigned) N;
        auto it = wc.lt_plans.find(key);
        if (it == wc.lt_plans.end()) {
            LtPlan p;
            cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
            cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
            cudaDataType_t bt = CUDA_R_16BF;
            if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
                cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
                cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep);
                cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt);
            }
            if (p.op && cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz,
                                                         sizeof wsz);
                    cublasLtMatmulHeuristicResult_t res{};
                    int nres = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(wc.lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &res, &nres) ==
                            CUBLAS_STATUS_SUCCESS && nres > 0 && res.state == CUBLAS_STATUS_SUCCESS) {
                        p.algo = res.algo;
                        p.ok = true;
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }
            it = wc.lt_plans.emplace(key, p).first;
        }
        LtPlan& pl = it->second;
        if (!wc.lt || !pl.ok) {  // fallback: F32-out GemmEx, bias add and a single BF16 round
            CB(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K, work_ctx().bf_x.u16(),
                            CUDA_R_16BF, K, &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            dim3 grid((unsigned) std::max(1, (N + 255) / 256), (unsigned) M);
            k_add_bias_rounded_f32<<<grid, 256, 0, stream()>>>(y, bias, M, N);
            k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>((yn + 255) / 256, 65535), 256, 0, stream()>>>(
                y, yn);
            return true;
        }
        if (!wc.bf_b.ensure((size_t) N * 2, err) || !wc.bf_y.ensure(yn * 2, err) || !wc.lt_ws.ensure(wsz, err))
            return false;
        k_f32_to_bf16<<<1, 256, 0, stream()>>>(bias, wc.bf_b.u16(), (size_t) N);  // torch bias is BF16
        const void* bp = wc.bf_b.u16();
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof bp);
        CB(cublasLtMatmul(wc.lt, pl.op, &alpha, w, pl.a, work_ctx().bf_x.u16(), pl.b, &beta, work_ctx().bf_y.u16(),
                         pl.c, work_ctx().bf_y.u16(), pl.c, &pl.algo, (void*) wc.lt_ws.f(), wsz, stream()));
        k_bf16_to_f32<<<(unsigned) std::min<size_t>((yn + 255) / 256, 65535), 256, 0, stream()>>>(
            work_ctx().bf_y.u16(), y, yn);
        return true;
    }

    bool linear_w(const float* x, int M, int K, const void* w, int N, const float* bias, float* y, bool bf16,
                  std::string& err) {
        if (bf16) return linear_bf16_f32(x, M, K, w, N, bias, y, err);
        return linear_f32(x, M, K, reinterpret_cast<const float*>(w), N, bias, y, err);
    }

    // A bound BF16 nn.Linear over an F32 row buffer.
    bool apply_lin(const LinW& l, const float* x, int M, float* y, std::string& err) {
        return linear_bf16_f32(x, M, l.in, l.w, l.out, l.b, y, err);
    }

    // nn.Linear on a 3D (batch,seq,feat) tensor goes through at::matmul + a separate bias add in torch,
    // i.e. the GEMM result is BF16-rounded BEFORE the bias is added (two rounds).  Use for those layers;
    // contiguous 2D addmm uses the single-round Lt epilogue in linear_bf16_f32.
    bool apply_lin_3d(const LinW& l, const float* x, int M, float* y, std::string& err) {
        if (!linear_bf16_f32(x, M, l.in, l.w, l.out, nullptr, y, err)) return false;
        k_add_bias_rounded_f32<<<dim3((unsigned) std::max(1, (l.out + 255) / 256), (unsigned) M), 256, 0,
                                 stream()>>>(y, l.b, M, l.out);
        k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) M * l.out + 255) / 256, 65535), 256, 0,
                                   stream()>>>(y, (size_t) M * l.out);
        return true;
    }

    // ---- forward operations (ops.cuh)
    bool mcpm_seq(const McpmW& m, const float* x, int B, int S, int causal, float* out, float* kc, float* vc,
                  std::string& err);
    bool mcpm_step(const McpmW& m, const float* x_row, int position_id, float* kc, float* vc, float* out_row,
                   std::string& err);
    bool fsq_apply(const float* x, int rows, float* y, std::string& err);
    bool locenc_rows(const float* feats, int rows, float* out, std::string& err);  // (rows,4,64) -> (rows,1024)
    bool estimator_step(const float* mu, const float* xfeat, const float* cond, float t, float dt, float* dphi,
                        std::string& err);  // xfeat/cond (64,4); dphi (2,64,4)
    bool cfm_sample(const float* mu, const float* cond, uint64_t seed, uint64_t* philox_offset, int n_timesteps,
                    float cfg_value, float* out /*(64,4)*/, std::string& err);
    bool stop_predict(const float* lm_hidden, int& flag, std::string& err);
    bool vae_encode_dev(const float* pcm, int samples, std::vector<float>& mu, std::string& err);  // (64,steps)
    bool vae_decode_dev(const float* latents, int steps, std::vector<float>& pcm, std::string& err);
    bool encode_waveform_padded(const float* pcm, int samples, std::vector<float>& latents, int& n_steps,
                                std::string& err);  // (steps,4,64) rows
    bool synth_impl(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
};
