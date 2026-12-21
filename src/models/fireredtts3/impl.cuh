// src/models/fireredtts3/impl.cuh - Runtime::Impl state, pack loading, weight binding and geometry checks.
struct QwenLayerW {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    const void *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
    const float *q_norm = nullptr, *k_norm = nullptr;
    const void *gate = nullptr, *up = nullptr, *down = nullptr;
};

struct QwenModelW {
    int n_layers = 0, H = 0, FF = 0, NH = 0, NKV = 0, HD = 0;
    float eps = 1e-6f, theta = 1000000.0f;
    int window = 0;
    bool bf16_linears = false;   ///< autocast BF16 linear weights and SDPA
    bool hidden_bf16 = false;    ///< residual stream is BF16 between sublayers
    bool cos_bf16 = false;       ///< rotary cos/sin are cast to BF16
    const float* rope_inv = nullptr;  ///< device inv_freq[0..HD/2-1], computed like torch CPU pow
    std::vector<QwenLayerW> layers;
    const float* final_norm = nullptr;
};

struct DitBlockW {
    const float *norm1 = nullptr, *norm2 = nullptr, *norm3 = nullptr;
    const float *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *k_b = nullptr;
    const float *v_w = nullptr, *v_b = nullptr, *o_w = nullptr, *o_b = nullptr;
    const float *conv1_w = nullptr, *conv1_b = nullptr, *conv2_w = nullptr, *conv2_b = nullptr;
    const float *ff1_w = nullptr, *ff1_b = nullptr, *ff2_w = nullptr, *ff2_b = nullptr;
    const float *adaln_w = nullptr, *adaln_b = nullptr;
};

struct DitW {
    int depth = 0, H = 0, FF = 0, NH = 0, in_ch = 0;
    const float *in_w = nullptr, *in_b = nullptr;
    const float *t0_w = nullptr, *t0_b = nullptr, *t2_w = nullptr, *t2_b = nullptr;
    const float *final_adaln_w = nullptr, *final_adaln_b = nullptr;
    const float *final_w = nullptr, *final_b = nullptr;
    std::vector<DitBlockW> blocks;
};

struct PatchBlockW {
    const float *norm1 = nullptr, *norm2 = nullptr;
    const float *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *k_b = nullptr;
    const float *v_w = nullptr, *v_b = nullptr, *o_w = nullptr, *o_b = nullptr;
    const float *ff1_w = nullptr, *ff1_b = nullptr, *ff2_w = nullptr, *ff2_b = nullptr;
};

struct PatchW {
    int depth = 0, H = 0, FF = 0, NH = 0, in_dim = 0, out_dim = 0;
    const float *in_w = nullptr, *in_b = nullptr, *cls_tok = nullptr;
    const float *out_norm = nullptr, *out_w = nullptr, *out_b = nullptr;
    std::vector<PatchBlockW> blocks;
};

struct RedAEW {
    QwenModelW enc, down, dec;
    const void *enc_in0_w = nullptr, *enc_in1_w = nullptr, *enc_out_w = nullptr;
    const float *enc_in0_b = nullptr, *enc_in1_b = nullptr, *enc_out_b = nullptr;
    const float *down_cls = nullptr;
    const float *dec_in_w = nullptr, *dec_in_b = nullptr;
    const float *istft_w = nullptr, *istft_b = nullptr;
    std::vector<float> window;
};

struct Runtime::Impl {
    std::string err_probe;
    bool loaded = false;
    Pack pack;
    cudaStream_t load_stream = nullptr;   ///< pack loading only (single-threaded)
    cublasHandle_t load_blas = nullptr;   ///< pack loading only (single-threaded)
    uint8_t* base = nullptr;
    size_t base_bytes = 0;
    struct TensorF {
        const void* p = nullptr;
        bool bf16 = false;
        std::vector<int64_t> shape;
    };
    std::unordered_map<std::string, TensorF> ts;
    std::vector<void*> owned;

    // Per-thread inference context: concurrent synthesize() calls get distinct
    // streams, cuBLAS handles and BF16 scratch, so the adapter can run slots
    // in parallel without a global lock.
    struct WorkCtx {
        cudaStream_t stream = nullptr;
        cublasHandle_t blas = nullptr;
        Buf bf_x, bf_y;
        ~WorkCtx() {
            // Drain before destroying: cudaStreamDestroy does not wait for pending
            // kernels (CUDA >= 10), and the bf_x/bf_y Buf destructors that follow
            // would release blocks into DevicePool unsynced on an error-path exit.
            if (stream) cudaStreamSynchronize(stream);
            tls_stream_slot() = nullptr;  // Buf members release after this; skip their sync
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
        return ctx;
    }
    cudaStream_t stream() const {
        const cudaStream_t s = work_ctx().stream;
        tls_stream_slot() = s;
        return s;
    }
    cublasHandle_t blas() const { return work_ctx().blas; }

    QwenModelW bb;
    const float *embed_table = nullptr;
    const float *spk_llm_w = nullptr, *spk_llm_b = nullptr;
    const float *spk_dit_w = nullptr, *spk_dit_b = nullptr;
    const float *dit_head_w = nullptr, *dit_head_b = nullptr;
    const float *stop_w = nullptr, *stop_b = nullptr;
    RedAEW redae;
    DitW dit;
    PatchW patch;

    ~Impl() {
        for (void* p : owned) cudaFree(p);
        if (load_blas) cublasDestroy(load_blas);
        if (load_stream) cudaStreamDestroy(load_stream);
        if (base) cudaFree(base);
    }

    bool init(std::string& err) {
        if (cublasCreate(&load_blas) != CUBLAS_STATUS_SUCCESS) {
            err = "fireredtts3: cannot create cuBLAS handle";
            return false;
        }
        if (cudaStreamCreate(&load_stream) != cudaSuccess) {
            err = "fireredtts3: cannot create CUDA stream";
            return false;
        }
        cublasSetStream(load_blas, load_stream);
        return true;
    }

    bool load_pack(const std::string& path, std::string& err) {
        if (!pack.open(path, err)) return false;
        const uint64_t host_bytes = pack.gguf.size();
        if (host_bytes == 0) { err = "fireredtts3: empty gguf section"; return false; }
        base_bytes = host_bytes;
        CK(cudaMalloc((void**) &base, (size_t) base_bytes));
        constexpr uint64_t kChunk = 64ull << 20;
        const size_t stage_bytes = (size_t) std::min<uint64_t>(kChunk, host_bytes) + 4096;
        uint8_t* raw[2] = {nullptr, nullptr};
        uint8_t* stage[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            if (cudaHostAlloc((void**) &raw[i], stage_bytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "fireredtts3: cannot allocate load staging";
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
                if (e != cudaSuccess) { err = std::string("fireredtts3: staging sync: ") + cudaGetErrorString(e); ok = false; break; }
            }
            if (!core::read_range_at(pack.gguf, done, stage[slot], len, err)) { ok = false; break; }
            const cudaError_t ce = cudaMemcpyAsync(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice, load_stream);
            if (ce != cudaSuccess) { err = std::string("fireredtts3: load copy: ") + cudaGetErrorString(ce); ok = false; break; }
            const cudaError_t re = cudaEventRecord(ev[slot], load_stream);
            if (re != cudaSuccess) { err = std::string("fireredtts3: staging event: ") + cudaGetErrorString(re); ok = false; break; }
            done += len;
        }
        if (ok) {
            const cudaError_t se = cudaStreamSynchronize(load_stream);
            if (se != cudaSuccess) { err = std::string("fireredtts3: load sync: ") + cudaGetErrorString(se); ok = false; }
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
            err = "fireredtts3: " + name + " rank mismatch";
            return false;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t.shape[(size_t) i++] != d) {
                err = "fireredtts3: " + name + " shape mismatch";
                return false;
            }
        }
        return true;
    }

    const float* f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const auto it = ts.find(name);
        if (it == ts.end()) { err = "fireredtts3: missing tensor " + name; return nullptr; }
        if (it->second.bf16) { err = "fireredtts3: " + name + " is BF16, expected F32"; return nullptr; }
        if (!check_shape(name, it->second, shape, err)) return nullptr;
        return reinterpret_cast<const float*>(it->second.p);
    }

    const uint16_t* bf16p(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const auto it = ts.find(name);
        if (it == ts.end()) { err = "fireredtts3: missing tensor " + name; return nullptr; }
        if (!it->second.bf16) { err = "fireredtts3: " + name + " is F32, expected BF16"; return nullptr; }
        if (!check_shape(name, it->second, shape, err)) return nullptr;
        return reinterpret_cast<const uint16_t*>(it->second.p);
    }

    const void* weight(const std::string& name, std::initializer_list<int64_t> shape, bool bf16, std::string& err) const {
        if (bf16) return bf16p(name, shape, err);
        return f32(name, shape, err);
    }

    const float* cp_raw(const std::string& n, std::string& err) const {
        const auto it = ts.find("campplus." + n);
        if (it == ts.end()) { err = "fireredtts3: missing campplus." + n; return nullptr; }
        return reinterpret_cast<const float*>(it->second.p);
    }

    bool bind_qwen(QwenModelW& m, const std::string& prefix, int n_layers, int H, int FF, int NH, int NKV, int HD,
                   float eps, float theta, int window, bool bf16_linears, bool hidden_bf16, std::string& err) {
        m.n_layers = n_layers; m.H = H; m.FF = FF; m.NH = NH; m.NKV = NKV; m.HD = HD;
        m.eps = eps; m.theta = theta; m.window = window;
        m.bf16_linears = bf16_linears;
        m.hidden_bf16 = hidden_bf16;
        m.cos_bf16 = hidden_bf16;
        {
            std::vector<float> inv((size_t) (HD / 2));
            for (int j = 0; j < HD / 2; ++j) {
                const float e = (float) (2 * j) / (float) HD;
                inv[(size_t) j] = 1.0f / std::pow(theta, e);
            }
            float* dev = nullptr;
            if (cudaMalloc((void**) &dev, inv.size() * 4) != cudaSuccess) {
                err = "bind_qwen: cudaMalloc rope_inv failed";
                return false;
            }
            if (cudaMemcpy(dev, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(dev);
                err = "bind_qwen: cudaMemcpy rope_inv failed";
                return false;
            }
            owned.push_back(dev);
            m.rope_inv = dev;
        }
        m.layers.clear();
        m.layers.reserve((size_t) n_layers);
        m.final_norm = f32(prefix + ".norm.weight", {H}, err);
        if (!err.empty()) return false;
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = prefix + ".layers." + std::to_string(l) + ".";
            QwenLayerW w;
            w.attn_norm = f32(p + "input_layernorm.weight", {H}, err);
            w.ffn_norm = f32(p + "post_attention_layernorm.weight", {H}, err);
            w.q = weight(p + "self_attn.q_proj.weight", {(int64_t) NH * HD, H}, bf16_linears, err);
            w.k = weight(p + "self_attn.k_proj.weight", {(int64_t) NKV * HD, H}, bf16_linears, err);
            w.v = weight(p + "self_attn.v_proj.weight", {(int64_t) NKV * HD, H}, bf16_linears, err);
            w.o = weight(p + "self_attn.o_proj.weight", {H, (int64_t) NH * HD}, bf16_linears, err);
            w.q_norm = f32(p + "self_attn.q_norm.weight", {HD}, err);
            w.k_norm = f32(p + "self_attn.k_norm.weight", {HD}, err);
            w.gate = weight(p + "mlp.gate_proj.weight", {FF, H}, bf16_linears, err);
            w.up = weight(p + "mlp.up_proj.weight", {FF, H}, bf16_linears, err);
            w.down = weight(p + "mlp.down_proj.weight", {H, FF}, bf16_linears, err);
            if (!err.empty()) return false;
            m.layers.push_back(w);
        }
        return true;
    }

    const float* repack_conv3(const std::string& name, int cout, int cin, std::string& err) {
        const float* src = f32(name, {cout, cin, 3}, err);
        if (!err.empty()) return nullptr;
        float* dst = nullptr;
        const size_t n = (size_t) 3 * cout * cin;
        if (cudaMalloc((void**) &dst, n * 4) != cudaSuccess) { err = "fireredtts3: out of memory for " + name; return nullptr; }
        owned.push_back(dst);
        k_conv_repack_f32<<<(unsigned) ((n + 255) / 256), 256, 0, load_stream>>>(src, dst, cin, cout, 3, n);
        return dst;
    }

    bool bind_dit(const std::string& prefix, int in_ch, std::string& err) {
        dit.in_ch = in_ch;
        dit.in_w = f32(prefix + "in_proj.weight", {1024, in_ch}, err);
        dit.in_b = f32(prefix + "in_proj.bias", {1024}, err);
        dit.t0_w = f32(prefix + "t_embedder.time_mlp.0.weight", {1024, 256}, err);
        dit.t0_b = f32(prefix + "t_embedder.time_mlp.0.bias", {1024}, err);
        dit.t2_w = f32(prefix + "t_embedder.time_mlp.2.weight", {1024, 1024}, err);
        dit.t2_b = f32(prefix + "t_embedder.time_mlp.2.bias", {1024}, err);
        dit.final_adaln_w = f32(prefix + "final_layer.adaLN_modulation.1.weight", {2048, 1024}, err);
        dit.final_adaln_b = f32(prefix + "final_layer.adaLN_modulation.1.bias", {2048}, err);
        dit.final_w = f32(prefix + "final_layer.linear.weight", {64, 1024}, err);
        dit.final_b = f32(prefix + "final_layer.linear.bias", {64}, err);
        if (!err.empty()) return false;
        dit.depth = 11; dit.H = 1024; dit.FF = 3072; dit.NH = 16;
        dit.blocks.assign(11, DitBlockW{});
        for (int i = 0; i < 11; ++i) {
            const std::string p = prefix + "blocks." + std::to_string(i) + ".";
            DitBlockW& b = dit.blocks[(size_t) i];
            b.norm1 = f32(p + "norm1.weight", {1024}, err);
            b.norm2 = f32(p + "norm2.weight", {1024}, err);
            b.norm3 = f32(p + "norm3.weight", {1024}, err);
            b.q_w = f32(p + "attn.to_q.weight", {1024, 1024}, err);
            b.q_b = f32(p + "attn.to_q.bias", {1024}, err);
            b.k_w = f32(p + "attn.to_k.weight", {1024, 1024}, err);
            b.k_b = f32(p + "attn.to_k.bias", {1024}, err);
            b.v_w = f32(p + "attn.to_v.weight", {1024, 1024}, err);
            b.v_b = f32(p + "attn.to_v.bias", {1024}, err);
            b.o_w = f32(p + "attn.to_out.0.weight", {1024, 1024}, err);
            b.o_b = f32(p + "attn.to_out.0.bias", {1024}, err);
            b.ff1_w = f32(p + "mlp.ff.0.0.weight", {3072, 1024}, err);
            b.ff1_b = f32(p + "mlp.ff.0.0.bias", {3072}, err);
            b.ff2_w = f32(p + "mlp.ff.2.weight", {1024, 3072}, err);
            b.ff2_b = f32(p + "mlp.ff.2.bias", {1024}, err);
            b.adaln_w = f32(p + "adaLN_modulation.1.weight", {9216, 1024}, err);
            b.adaln_b = f32(p + "adaLN_modulation.1.bias", {9216}, err);
            if (!err.empty()) return false;
            b.conv1_w = repack_conv3(p + "conv.block.0.weight", 1024, 1024, err);
            b.conv1_b = f32(p + "conv.block.0.bias", {1024}, err);
            b.conv2_w = repack_conv3(p + "conv.block.2.weight", 1024, 1024, err);
            b.conv2_b = f32(p + "conv.block.2.bias", {1024}, err);
            if (!err.empty()) return false;
        }
        return true;
    }

    bool bind_patch(const std::string& prefix, std::string& err) {
        patch.in_dim = 64; patch.out_dim = 2048; patch.H = 1024; patch.FF = 4096; patch.NH = 16; patch.depth = 8;
        patch.in_w = f32(prefix + "in_proj.weight", {1024, 64}, err);
        patch.in_b = f32(prefix + "in_proj.bias", {1024}, err);
        patch.cls_tok = f32(prefix + "cls_tok", {1, 1, 1024}, err);
        patch.out_norm = f32(prefix + "out_proj.norm_final.weight", {1024}, err);
        patch.out_w = f32(prefix + "out_proj.linear.weight", {2048, 1024}, err);
        patch.out_b = f32(prefix + "out_proj.linear.bias", {2048}, err);
        if (!err.empty()) return false;
        patch.blocks.assign(8, PatchBlockW{});
        for (int i = 0; i < 8; ++i) {
            const std::string p = prefix + "blocks." + std::to_string(i) + ".";
            PatchBlockW& b = patch.blocks[(size_t) i];
            b.norm1 = f32(p + "norm1.weight", {1024}, err);
            b.norm2 = f32(p + "norm2.weight", {1024}, err);
            b.q_w = f32(p + "attn.to_q.weight", {1024, 1024}, err);
            b.q_b = f32(p + "attn.to_q.bias", {1024}, err);
            b.k_w = f32(p + "attn.to_k.weight", {1024, 1024}, err);
            b.k_b = f32(p + "attn.to_k.bias", {1024}, err);
            b.v_w = f32(p + "attn.to_v.weight", {1024, 1024}, err);
            b.v_b = f32(p + "attn.to_v.bias", {1024}, err);
            b.o_w = f32(p + "attn.to_out.0.weight", {1024, 1024}, err);
            b.o_b = f32(p + "attn.to_out.0.bias", {1024}, err);
            b.ff1_w = f32(p + "mlp.ff.0.0.weight", {4096, 1024}, err);
            b.ff1_b = f32(p + "mlp.ff.0.0.bias", {4096}, err);
            b.ff2_w = f32(p + "mlp.ff.2.weight", {1024, 4096}, err);
            b.ff2_b = f32(p + "mlp.ff.2.bias", {1024}, err);
            if (!err.empty()) return false;
        }
        return true;
    }

    bool bind_weights(std::string& err) {
        const auto& g = pack;
        embed_table = f32("backbone_llm.model.embed_tokens.weight", {g.vocab, g.hidden}, err);
        if (!err.empty()) return false;
        if (!bind_qwen(bb, "backbone_llm.model", g.n_layers, g.hidden, g.ff, g.n_heads, g.n_kv, g.head_dim, g.eps,
                       g.rope_theta, 0, true, false, err))
            return false;
        dit_head_w = f32("dit_head.weight", {1024, g.hidden}, err);
        dit_head_b = f32("dit_head.bias", {1024}, err);
        stop_w = f32("stop_head.weight", {1, g.hidden}, err);
        stop_b = f32("stop_head.bias", {1}, err);
        if (!err.empty()) return false;
        if (g.base()) {
            spk_llm_w = f32("spk_proj_llm.weight", {g.hidden, 512}, err);
            spk_llm_b = f32("spk_proj_llm.bias", {g.hidden}, err);
            spk_dit_w = f32("spk_proj_dit.weight", {512, 512}, err);
            spk_dit_b = f32("spk_proj_dit.bias", {512}, err);
            if (!err.empty()) return false;
        }
        if (!bind_dit("dit.", g.base() ? 1600 : 1088, err)) return false;
        if (!bind_patch("patch_encoder.", err)) return false;

        if (!bind_qwen(redae.enc, "encoder.qwen3", 18, 896, 3584, 14, 2, 128, 1e-6f, 10000.0f, 64, true, true, err))
            return false;
        if (!bind_qwen(redae.down, "encoder.downsample.qwen3", 4, 896, 3584, 14, 2, 128, 1e-6f, 10000.0f, 0, true,
                       false, err))
            return false;
        if (!bind_qwen(redae.dec, "decoder.qwen3", 18, 896, 3584, 14, 2, 128, 1e-6f, 10000.0f, 64, false, false, err))
            return false;
        redae.enc_in0_w = bf16p("encoder.in_proj.0.weight", {896, 480}, err);
        redae.enc_in0_b = f32("encoder.in_proj.0.bias", {896}, err);
        redae.enc_in1_w = bf16p("encoder.in_proj.1.weight", {896, 896}, err);
        redae.enc_in1_b = f32("encoder.in_proj.1.bias", {896}, err);
        redae.enc_out_w = bf16p("encoder.out_proj.weight", {64, 896}, err);
        redae.enc_out_b = f32("encoder.out_proj.bias", {64}, err);
        redae.down_cls = f32("encoder.downsample.cls_tok", {1, 1, 896}, err);
        redae.dec_in_w = f32("decoder.in_proj.weight", {1792, 64}, err);
        redae.dec_in_b = f32("decoder.in_proj.bias", {1792}, err);
        redae.istft_w = f32("decoder.istft_head.out.weight", {1922, 896}, err);
        redae.istft_b = f32("decoder.istft_head.out.bias", {1922}, err);
        const float* win = f32("decoder.istft_head.istft.window", {1920}, err);
        if (!err.empty()) return false;
        redae.window.resize(1920);
        CK(cudaMemcpyAsync(redae.window.data(), win, 1920 * 4, cudaMemcpyDeviceToHost, load_stream));
        CK(cudaStreamSynchronize(load_stream));
        return true;
    }

    // PyTorch SDPA math backend (F32 upcast of BF16-rounded q/k/v, or plain F32): scale split across
    // q and k^T, cuBLAS batched GEMMs, and PyTorch's warp-softmax reduction order.
    bool attention_math_dev(const float* q, const float* k, const float* v, float* out, int B, int S, int NH,
                            int NKV, int HD, int qdim, int kvdim, int window, double scale, std::string& err) {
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
        const unsigned sgrid = (unsigned) std::min<size_t>((sn + 255) / 256, 65535);
        k_attn_causal_mask_f32<<<sgrid, 256, 0, stream()>>>(sc.f(), BNH, S, window);
        const long rows = (long) BNH * S;
        k_attn_softmax_rows_f32<<<(unsigned) ((rows + 127) / 128), 128, 0, stream()>>>(sc.f(), pr.f(), rows, S);
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, HD, S, S, &alpha, vp.f(), HD,
                                     (long long) S * HD, pr.f(), S, (long long) S * S, &beta, op.f(), HD,
                                     (long long) S * HD, BNH));
        k_attn_scatter_out_f32<<<pgrid, 256, 0, stream()>>>(op.f(), out, B, S, NH, HD, qdim);
        return true;
    }

    // Exact PyTorch BF16 SDPA math backend for a single decode query row over a KV cache slice.
    bool attention_math_decode_dev(const float* q_post, const float* kc_layer, const float* vc_layer, int k0,
                                   int klen, int nh, int nkv, int hd, int kvdim, float* out, double scale,
                                   std::string& err) {
        const size_t qn = (size_t) nh * hd, kn = (size_t) nh * hd * klen;
        Buf qp, kp, vp, sc, pr, op;
        if (!qp.ensure(qn * 4, err) || !kp.ensure(kn * 4, err) || !vp.ensure(kn * 4, err) ||
            !sc.ensure((size_t) nh * klen * 4, err) || !pr.ensure((size_t) nh * klen * 4, err) ||
            !op.ensure(qn * 4, err))
            return false;
        const float split = (float) std::sqrt(scale);
        const unsigned qgrid = (unsigned) std::min<size_t>((qn + 255) / 256, 65535);
        const unsigned kgrid = (unsigned) std::min<size_t>((kn + 255) / 256, 65535);
        k_attn_pack_q_bf16_f32<<<qgrid, 256, 0, stream()>>>(q_post, qp.f(), nh, hd, split);
        k_attn_pack_k_cache_bf16_f32<<<kgrid, 256, 0, stream()>>>(kc_layer, kp.f(), nh, nkv, klen, k0, hd, kvdim,
                                                                split);
        k_attn_pack_v_cache_bf16_f32<<<kgrid, 256, 0, stream()>>>(vc_layer, vp.f(), nh, nkv, klen, k0, hd, kvdim);
        const float alpha = 1.f, beta = 0.f;
        const long long kstride = (long long) hd * klen;
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, 1, klen, hd, &alpha, qp.f(), 1,
                                     (long long) hd, kp.f(), hd, kstride, &beta, sc.f(), 1, (long long) klen,
                                     nh));
        const long rows = (long) nh;
        k_attn_softmax_rows_f32<<<(unsigned) ((rows + 127) / 128), 128, 0, stream()>>>(sc.f(), pr.f(), rows, klen);
        CB(cublasSgemmStridedBatched(blas(), CUBLAS_OP_N, CUBLAS_OP_N, hd, 1, klen, &alpha, vp.f(), hd, kstride,
                                     pr.f(), klen, (long long) klen, &beta, op.f(), hd, (long long) hd, nh));
        CK(cudaMemcpyAsync(out, op.f(), qn * 4, cudaMemcpyDeviceToDevice, stream()));
        return true;
    }

    // Y[M,N] = X[M,K] * W[N,K]^T (+ bias).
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

    // Autocast BF16 linear: x cast to BF16, BF16 weight (and BF16 bias). Bias-free projections use the
    // BF16-output GEMM cuBLAS path PyTorch picks for matmul (includes its reduced-precision reduction);
    // biased ones accumulate F32, add BF16-rounded bias and round once to BF16.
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
        CB(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K, work_ctx().bf_x.u16(),
                        CUDA_R_16BF, K, &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        dim3 grid((unsigned) std::max(1, (N + 255) / 256), (unsigned) M);
        k_add_bias_rounded_f32<<<grid, 256, 0, stream()>>>(y, bias, M, N);
        k_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>((yn + 255) / 256, 65535), 256, 0, stream()>>>(
            y, yn);
        return true;
    }

    bool linear_w(const float* x, int M, int K, const void* w, int N, const float* bias, float* y, bool bf16,
                  std::string& err) {
        if (bf16) return linear_bf16_f32(x, M, K, w, N, bias, y, err);
        return linear_f32(x, M, K, reinterpret_cast<const float*>(w), N, bias, y, err);
    }

    // Channel-first 1x1 conv: x [Cin,T] -> y [Cout,T].
    bool conv1x1_ct(const float* x, int Cin, int T, const float* w, const float* b, int Cout, float* y,
                    std::string& err) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas(), CUBLAS_OP_N, CUBLAS_OP_N, T, Cout, Cin, &alpha, x, CUDA_R_32F, T, w, CUDA_R_32F, Cin,
                        &beta, y, CUDA_R_32F, T, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (b) {
            dim3 grid((unsigned) std::max(1, (T + 255) / 256), (unsigned) Cout);
            k_bias_ct_f32<<<grid, 256, 0, stream()>>>(y, b, Cout, T);
        }
        return true;
    }

    bool conv1d_ct(const float* x, int Cin, int T, const float* w, const float* b, int Cout, int K, int pad,
                   int stride, int dilation, float* y, std::string& err) {
        const int Tout = (T + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
        if (Tout <= 0) { err = "fireredtts3: empty conv1d output"; return false; }
        const size_t total = (size_t) Cout * Tout;
        k_conv1d_ct_f32<<<(unsigned) std::min<size_t>((total + 255) / 256, 65535), 256, 0, stream()>>>(
            x, Cin, T, w, b, y, Cout, K, pad, stride, dilation);
        return true;
    }

    // ---- forward operations (ops.cuh)
    bool conv3_sc(const float* x, int B, int S, int C, const float* w, const float* bias, float* y, std::string& err);
    bool qwen3_forward_seq(const QwenModelW& m, const float* input, int B, int S, float* out, std::string& err);
    bool qwen3_prefill_cached(const QwenModelW& m, const float* input, int rows, float* kc, float* vc, int max_seq,
                              float* out, std::string& err);
    bool qwen3_step_cached(const QwenModelW& m, const float* input_row, int pos, float* kc, float* vc,
                           int max_seq, float* out_row, std::string& err);
    bool redae_encode_dev(const float* audio, int samples, float* latents, int& n_latents, std::string& err);
    bool redae_decode_dev(const float* latents, int T, std::vector<float>& pcm, std::string& err);
    bool patch_encoder_apply(const float* latents, int n_latents, float* out, std::string& err);
    bool dit_forward_dev(const float* x, int B, int S, const float* t_host, float* out, std::string& err);
    bool speaker_embed_dev(const float* pcm, int samples, int rate, std::vector<float>& out, std::string& err);
    bool encode_waveform_padded(const float* pcm, int samples, std::vector<float>& latents, int& n_latents,
                                std::string& err);
    bool synth_base(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    bool synth_instruct(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                        std::string& err);
};
