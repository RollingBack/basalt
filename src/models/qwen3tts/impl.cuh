struct Runtime::Impl {
    Pack pack;
    uint8_t* base = nullptr;
    uint64_t base_bytes = 0;
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;
    Buf scratch;

    struct T {
        uint8_t* p = nullptr;
        uint64_t bytes = 0;
        bool bf16 = false;
        int ndim = 0;
        int64_t dim[3] = {0, 0, 0};
    };
    std::unordered_map<std::string, T> ts;

    struct LayerW {
        const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *q, *k, *v, *o, *gate, *up, *down;
        const uint16_t *bq, *bk, *bv, *bo, *bgate, *bup, *bdown;
    };
    std::vector<LayerW> talker_layers, cp_layers;
    const float *talker_final_norm = nullptr;
    const uint16_t *text_embedding = nullptr;
    const uint16_t *codec_embedding = nullptr;
    const float *text_fc1_w = nullptr, *text_fc1_b = nullptr;
    const float *text_fc2_w = nullptr, *text_fc2_b = nullptr;
    const float *codec_head = nullptr;
    const uint16_t *codec_head_bf = nullptr;
    std::vector<const uint16_t*> cp_codec_embedding;
    std::vector<const float*> cp_lm_head;
    std::vector<const uint16_t*> cp_lm_head_bf;
    const float *cp_final_norm = nullptr;
    const float *cp_proj_w = nullptr, *cp_proj_b = nullptr;
    const uint16_t *cp_proj_bf = nullptr;
    std::unordered_map<std::string, Buf*> f32_weights;
    // Last Base reference audio's speaker embedding and tokenizer codes (voice clone reuses a reference).
    std::vector<float> cache_ref_pcm;
    std::vector<float> cache_spk;
    bool has_cache_spk = false;
    std::vector<int32_t> cache_ref_codes;
    int cache_ref_frames = 0;
    bool has_cache_codes = false;
    std::vector<uint16_t> h_codec_emb;
    std::vector<std::vector<uint16_t>> h_cp_emb;

    struct ConvW {
        float* w = nullptr;   // [K][Cout][Cin]
        int cin = 0, cout = 0, k = 0;
    };
    std::unordered_map<std::string, ConvW> convs;
    std::vector<void*> owned;
    std::vector<Buf*> bufs;

    ~Impl() {
        if (stream) (void) cudaStreamSynchronize(stream);   // pending kernels must not outlive the buffers
        for (auto& kv : f32_weights) delete kv.second;
        for (void* p : owned) cudaFree(p);
        for (Buf* b : bufs) delete b;
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (base) cudaFree(base);
    }

    bool init(std::string& err) {
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
            err = "qwen3tts: cannot create cuBLAS handle";
            return false;
        }
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            err = "qwen3tts: cannot create CUDA stream";
            return false;
        }
        cublasSetStream(blas, stream);
        return true;
    }

    bool load_pack(const std::string& path, std::string& err) {
        if (!pack.open(path, err)) return false;
        const uint64_t host_bytes = pack.gguf.size();
        if (host_bytes == 0) { err = "qwen3tts: empty gguf section"; return false; }
        base_bytes = host_bytes;
        CK(cudaMalloc((void**) &base, (size_t) base_bytes));
        // Stream the gguf section through two pinned staging chunks: reads overlap the H2D copies.
        constexpr uint64_t kChunk = 64ull << 20;
        const size_t stage_bytes = (size_t) std::min<uint64_t>(kChunk, host_bytes) + 4096;
        uint8_t* raw[2] = {nullptr, nullptr};
        uint8_t* stage[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool pinned[2] = {false, false};
        auto release_staging = [&]() {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) cudaEventDestroy(ev[i]);
                if (raw[i]) {
                    if (pinned[i]) cudaFreeHost(raw[i]);
                    else basalt::platform::free_aligned(raw[i]);
                }
                raw[i] = nullptr;
                stage[i] = nullptr;
                ev[i] = nullptr;
                pinned[i] = false;
            }
        };
        bool use_pinned = true;
        for (int i = 0; i < 2 && use_pinned; ++i) {
            if (cudaHostAlloc((void**) &raw[i], stage_bytes, cudaHostAllocPortable) != cudaSuccess) {
                use_pinned = false;
                break;
            }
            pinned[i] = true;
            stage[i] = reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(raw[i]) + 4095) & ~(uintptr_t) 4095);
            if (cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) use_pinned = false;
        }
        if (!use_pinned) {
            release_staging();
            for (int i = 0; i < 2; ++i) {
                raw[i] = static_cast<uint8_t*>(basalt::platform::alloc_aligned(stage_bytes, 4096));
                if (!raw[i]) {
                    release_staging();
                    (void) cudaGetLastError();
                    err = "qwen3tts: cannot allocate load staging";
                    return false;
                }
                stage[i] = raw[i];
            }
            (void) cudaGetLastError();
        }
        // cuBLAS initializes its kernels on the first GEMM; run a tiny one on a side stream while the pack streams in.
        int cur_dev = 0;
        (void) cudaGetDevice(&cur_dev);
        std::thread blas_warm([cur_dev] {
            if (cudaSetDevice(cur_dev) != cudaSuccess) return;
            cudaStream_t ws = nullptr;
            if (cudaStreamCreateWithFlags(&ws, cudaStreamNonBlocking) != cudaSuccess) return;
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
                cublasSetStream(h, ws);
                float *a = nullptr, *b = nullptr, *c = nullptr;
                if (cudaMalloc((void**) &a, 16 * 16 * 4) == cudaSuccess &&
                    cudaMalloc((void**) &b, 16 * 16 * 4) == cudaSuccess &&
                    cudaMalloc((void**) &c, 16 * 16 * 4) == cudaSuccess) {
                    const float alpha = 1.f, beta = 0.f;
                    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, a, CUDA_R_32F, 16, b,
                                        CUDA_R_32F, 16, &beta, c, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT);
                    (void) cudaStreamSynchronize(ws);
                }
                if (a) cudaFree(a);
                if (b) cudaFree(b);
                if (c) cudaFree(c);
                cublasDestroy(h);
            }
            cudaStreamDestroy(ws);
        });
        bool ok = true;
        uint64_t done = 0;
        for (int idx = 0; ok && done < host_bytes; ++idx) {
            const int slot = idx & 1;
            const uint64_t len = std::min<uint64_t>(kChunk, host_bytes - done);
            if (use_pinned && idx >= 2) {
                const cudaError_t e = cudaEventSynchronize(ev[slot]);
                if (e != cudaSuccess) {
                    err = std::string("qwen3tts: staging sync failed: ") + cudaGetErrorString(e);
                    ok = false;
                    break;
                }
            }
            if (!core::read_range_at(pack.gguf, done, stage[slot], len, err)) { ok = false; break; }
            const cudaError_t ce =
                use_pinned ? cudaMemcpyAsync(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice, stream)
                           : cudaMemcpy(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                err = std::string("qwen3tts: load copy failed: ") + cudaGetErrorString(ce);
                ok = false;
                break;
            }
            if (use_pinned) {
                const cudaError_t re = cudaEventRecord(ev[slot], stream);
                if (re != cudaSuccess) {
                    err = std::string("qwen3tts: staging event failed: ") + cudaGetErrorString(re);
                    ok = false;
                    break;
                }
            }
            done += len;
        }
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (ok && se != cudaSuccess) {
            err = std::string("qwen3tts: load sync failed: ") + cudaGetErrorString(se);
            ok = false;
        }
        release_staging();
        blas_warm.join();
        if (!ok) return false;
        for (const auto& ti : pack.tensors) {
            T t;
            t.p = base + ti.offset;
            t.bytes = ti.bytes;
            t.bf16 = ti.type == "BF16";
            if (ti.type != "BF16" && ti.type != "F32") {
                err = "qwen3tts: tensor " + ti.name + " has type " + ti.type;
                return false;
            }
            t.ndim = (int) std::min<size_t>(ti.shape.size(), 3);
            for (int i = 0; i < t.ndim; ++i) t.dim[i] = ti.shape[(size_t) i];
            ts.emplace(ti.name, t);
        }
        for (const auto& ti : pack.tensors) {
            if (ti.type != "BF16" ||
                (ti.name.rfind("talker.", 0) != 0 && ti.name.rfind("speaker_encoder.", 0) != 0))
                continue;
            size_t numel = 1;
            for (int64_t d : ti.shape) numel *= (size_t) d;
            Buf* fb = new Buf;
            if (!fb->ensure(numel * 4, err)) { delete fb; return false; }
            k_bf16_to_f32<<<(unsigned) ((numel + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(base + ti.offset), fb->f(), numel);
            f32_weights.emplace(ti.name, fb);
        }
        if (!bind_weights(err)) return false;
        CK(cudaStreamSynchronize(stream));
        return true;
    }

    const T* get(const std::string& name) const {
        const auto it = ts.find(name);
        return it == ts.end() ? nullptr : &it->second;
    }
    const uint16_t* bf16(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const T* t = get(name);
        if (!t || !t->bf16) {
            err = "qwen3tts: missing BF16 tensor " + name;
            return nullptr;
        }
        if ((int) shape.size() != t->ndim) {
            err = "qwen3tts: " + name + " rank mismatch";
            return nullptr;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t->dim[i++] != d) {
                err = "qwen3tts: " + name + " shape mismatch";
                return nullptr;
            }
        }
        return reinterpret_cast<const uint16_t*>(t->p);
    }
    const float* f32w(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const T* t = get(name);
        const auto it = f32_weights.find(name);
        if (!t || it == f32_weights.end()) {
            err = "qwen3tts: missing F32 tensor " + name;
            return nullptr;
        }
        if ((int) shape.size() != t->ndim) {
            err = "qwen3tts: " + name + " rank mismatch";
            return nullptr;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t->dim[i++] != d) {
                err = "qwen3tts: " + name + " shape mismatch";
                return nullptr;
            }
        }
        return it->second->f();
    }
    const float* f32_any(const std::string& name, std::string& err) const {
        const auto it = f32_weights.find(name);
        if (it != f32_weights.end()) return it->second->f();
        const T* t = get(name);
        if (t && !t->bf16) return reinterpret_cast<const float*>(t->p);
        err = "qwen3tts: missing F32 tensor " + name;
        return nullptr;
    }

    const T* f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const T* t = get(name);
        if (!t || t->bf16) {
            err = "qwen3tts: missing F32 tensor " + name;
            return nullptr;
        }
        if ((int) shape.size() != t->ndim) {
            err = "qwen3tts: " + name + " rank mismatch";
            return nullptr;
        }
        int i = 0;
        for (int64_t d : shape) {
            if (t->dim[i++] != d) {
                err = "qwen3tts: " + name + " shape mismatch";
                return nullptr;
            }
        }
        return t;
    }

    bool bind_layers(const std::string& prefix, int n, int H, int FF, int NH, int NKV, int HD,
                     std::vector<LayerW>& out, std::string& err) {
        out.clear();
        out.reserve((size_t) n);
        for (int l = 0; l < n; ++l) {
            const std::string p = prefix + std::to_string(l) + ".";
            LayerW w{};
            w.attn_norm = f32w(p + "input_layernorm.weight", {H}, err);
            w.ffn_norm = f32w(p + "post_attention_layernorm.weight", {H}, err);
            w.q = f32w(p + "self_attn.q_proj.weight", {(int64_t) NH * HD, H}, err);
            w.k = f32w(p + "self_attn.k_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.v = f32w(p + "self_attn.v_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.o = f32w(p + "self_attn.o_proj.weight", {H, (int64_t) NH * HD}, err);
            w.q_norm = f32w(p + "self_attn.q_norm.weight", {HD}, err);
            w.k_norm = f32w(p + "self_attn.k_norm.weight", {HD}, err);
            w.gate = f32w(p + "mlp.gate_proj.weight", {FF, H}, err);
            w.up = f32w(p + "mlp.up_proj.weight", {FF, H}, err);
            w.down = f32w(p + "mlp.down_proj.weight", {H, FF}, err);
            w.bq = bf16(p + "self_attn.q_proj.weight", {(int64_t) NH * HD, H}, err);
            w.bk = bf16(p + "self_attn.k_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.bv = bf16(p + "self_attn.v_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.bo = bf16(p + "self_attn.o_proj.weight", {H, (int64_t) NH * HD}, err);
            w.bgate = bf16(p + "mlp.gate_proj.weight", {FF, H}, err);
            w.bup = bf16(p + "mlp.up_proj.weight", {FF, H}, err);
            w.bdown = bf16(p + "mlp.down_proj.weight", {H, FF}, err);
            if (!err.empty()) return false;
            out.push_back(w);
        }
        return true;
    }

    bool bind_weights(std::string& err) {
        const auto& g = pack;
        text_embedding = bf16("talker.model.text_embedding.weight", {g.text_vocab, g.text_hidden}, err);
        codec_embedding = bf16("talker.model.codec_embedding.weight", {g.codec_vocab, g.hidden}, err);
        text_fc1_w = f32w("talker.text_projection.linear_fc1.weight", {g.text_hidden, g.text_hidden}, err);
        text_fc1_b = f32w("talker.text_projection.linear_fc1.bias", {g.text_hidden}, err);
        text_fc2_w = f32w("talker.text_projection.linear_fc2.weight", {g.hidden, g.text_hidden}, err);
        text_fc2_b = f32w("talker.text_projection.linear_fc2.bias", {g.hidden}, err);
        codec_head = f32w("talker.codec_head.weight", {g.codec_vocab, g.hidden}, err);
        codec_head_bf = bf16("talker.codec_head.weight", {g.codec_vocab, g.hidden}, err);
        talker_final_norm = f32w("talker.model.norm.weight", {g.hidden}, err);
        if (!err.empty()) return false;
        if (!bind_layers("talker.model.layers.", g.n_layers, g.hidden, g.ff, g.n_heads, g.n_kv, g.head_dim,
                         talker_layers, err)) return false;
        cp_final_norm = f32w("talker.code_predictor.model.norm.weight", {g.cp_hidden}, err);
        if (!err.empty()) return false;
        if (!bind_layers("talker.code_predictor.model.layers.", g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads,
                         g.cp_kv, g.cp_head_dim, cp_layers, err)) return false;
        cp_codec_embedding.clear();
        cp_lm_head.clear();
        cp_lm_head_bf.clear();
        for (int i = 0; i < g.num_groups - 1; ++i) {
            cp_codec_embedding.push_back(bf16("talker.code_predictor.model.codec_embedding." + std::to_string(i) +
                                                  ".weight", {g.cp_vocab, g.hidden}, err));
            cp_lm_head.push_back(f32w("talker.code_predictor.lm_head." + std::to_string(i) + ".weight",
                                      {g.cp_vocab, g.cp_hidden}, err));
            cp_lm_head_bf.push_back(bf16("talker.code_predictor.lm_head." + std::to_string(i) + ".weight",
                                         {g.cp_vocab, g.cp_hidden}, err));
            if (!err.empty()) return false;
        }
        if (g.hidden != g.cp_hidden) {
            cp_proj_w = f32w("talker.code_predictor.small_to_mtp_projection.weight", {g.cp_hidden, g.hidden}, err);
            cp_proj_b = f32w("talker.code_predictor.small_to_mtp_projection.bias", {g.cp_hidden}, err);
            cp_proj_bf = bf16("talker.code_predictor.small_to_mtp_projection.weight", {g.cp_hidden, g.hidden}, err);
            if (!err.empty()) return false;
        }
        if (g.model_type != "base") return true;
        auto host_copy = [&](const uint16_t* src, size_t n, std::vector<uint16_t>& dst) -> bool {
            dst.resize(n);
            if (cudaMemcpy(dst.data(), src, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "qwen3tts: cannot copy embedding table to host";
                return false;
            }
            return true;
        };
        if (!host_copy(codec_embedding, (size_t) g.codec_vocab * g.hidden, h_codec_emb)) return false;
        h_cp_emb.resize((size_t) g.num_groups - 1);
        for (int i = 0; i < g.num_groups - 1; ++i)
            if (!host_copy(cp_codec_embedding[(size_t) i], (size_t) g.cp_vocab * g.hidden, h_cp_emb[(size_t) i]))
                return false;
        return true;
    }

    bool gemv_bf16_f32(const float* x, int K, const uint16_t* w0, int n0, const uint16_t* w1, int n1,
                       const uint16_t* w2, int n2, const float* bias, float* y, std::string& err,
                       const float* x_partner = nullptr, const float* norm_w = nullptr, float norm_eps = 0.f,
                       int accumulate = 0) {
        const int N = n0 + n1 + n2;
        if (N <= 0) return true;
        if (K & 3) {
            err = "qwen3tts: gemv input length must be a multiple of 4";
            return false;
        }
        const size_t smem = (size_t) K * 4;
        if (smem + 2048 > 48 * 1024) {
            err = "qwen3tts: gemv input is too wide for shared memory";
            return false;
        }
        k_gemv_bf16_f32<<<(unsigned) ((N + 7) / 8), 256, smem, stream>>>(x, x_partner, norm_w, norm_eps, w0, n0, w1, n1,
                                                                 w2, n2, bias, y, K, accumulate);
        return true;
    }

    bool linear_f32(const float* x, int M, int K, const float* w, int N, const float* bias, float* y,
                    std::string& err) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_32F, K, x, CUDA_R_32F, K,
                        &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (bias) {
            dim3 grid((unsigned) std::max(1, (N + 255) / 256), (unsigned) M);
            k_bias_f32<<<grid, 256, 0, stream>>>(y, bias, M, N);
        }
        return true;
    }

    // Y[M,N] = A[M,K] * B[K,N], row-major A/B/Y.
    bool gemm_nn_f32(const float* A, const float* B, float* Y, int M, int N, int K, float beta, std::string& err) {
        const float alpha = 1.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K,
                        &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    struct LayerScratch {
        int cap_rows = 0, H = 0, FF = 0, qdim = 0, kv_dim = 0;
        Buf cur, norm, q, k, v, attn, gate, up, act, down, qkv, gu;
        bool ensure(int rows, int h, int ff, int nh, int nkv, int hd, std::string& err) {
            const int qd = nh * hd, kvd = nkv * hd;
            if (cap_rows >= rows && H == h && FF == ff && qdim == qd && kv_dim == kvd) return true;
            cap_rows = rows; H = h; FF = ff; qdim = qd; kv_dim = kvd;
            return cur.ensure((size_t) rows * h * 4, err) && norm.ensure((size_t) rows * h * 4, err) &&
                   q.ensure((size_t) rows * qd * 4, err) && k.ensure((size_t) rows * kvd * 4, err) &&
                   v.ensure((size_t) rows * kvd * 4, err) && attn.ensure((size_t) rows * qd * 4, err) &&
                   gate.ensure((size_t) rows * ff * 4, err) && up.ensure((size_t) rows * ff * 4, err) &&
                   act.ensure((size_t) rows * ff * 4, err) && down.ensure((size_t) rows * h * 4, err);
        }
    };

    bool forward_layers(const std::vector<LayerW>& layers, int n_layers, int H, int FF, int NH, int NKV, int HD,
                        float eps, float theta, float* kc, float* vc, int max_seq, int start_pos, const float* input,
                        int rows, const float* final_norm, float* out_last, LayerScratch& sc, const int* pos_dev,
                        int attn_max_pos, std::string& err) {
        if (!sc.ensure(rows, H, FF, NH, NKV, HD, err)) return false;
        const int qdim = NH * HD, kv_dim = NKV * HD;
        const size_t n_h = (size_t) rows * H;
        k_copy_f32<<<(unsigned) ((n_h + 255) / 256), 256, 0, stream>>>(input, sc.cur.f(), n_h);
        const unsigned rb = (unsigned) rows;
        for (int l = 0; l < n_layers; ++l) {
            const LayerW& w = layers[(size_t) l];
            const bool single = rows == 1;
            float *qptr = sc.q.f(), *kptr = sc.k.f(), *vptr = sc.v.f();
            if (single) {
                if (!sc.qkv.ensure((size_t) (qdim + 2 * kv_dim) * 4, err)) return false;
                if (!gemv_bf16_f32(sc.cur.f(), H, w.bq, qdim, w.bk, kv_dim, w.bv, kv_dim, nullptr,
                                   sc.qkv.f(), err, nullptr, w.attn_norm, eps))
                    return false;
                qptr = sc.qkv.f();
                kptr = qptr + qdim;
                vptr = kptr + kv_dim;
            } else {
                k_rmsnorm_rows_f32<<<rb, 256, 0, stream>>>(sc.cur.f(), w.attn_norm, sc.norm.f(), rows, H, eps);
                if (!linear_f32(sc.norm.f(), rows, H, w.q, qdim, nullptr, sc.q.f(), err)) return false;
                if (!linear_f32(sc.norm.f(), rows, H, w.k, kv_dim, nullptr, sc.k.f(), err)) return false;
                if (!linear_f32(sc.norm.f(), rows, H, w.v, kv_dim, nullptr, sc.v.f(), err)) return false;
            }
            float* kl = kc + (size_t) l * max_seq * kv_dim;
            float* vl = vc + (size_t) l * max_seq * kv_dim;
            if (single) {
                const size_t smem = (size_t) (2 * HD + (pos_dev ? attn_max_pos : start_pos) + 1) * sizeof(float);
                k_attn_decode_norm_rope_f32<<<(unsigned) NH, (unsigned) HD, smem, stream>>>(
                    qptr, kptr, vptr, w.q_norm, w.k_norm, kl, vl, sc.attn.f(), pos_dev, NH, NKV, HD,
                    1.0f / sqrtf((float) HD), theta, eps);
            } else {
                k_qk_norm_rope_f32<<<(unsigned) (rows * (NH + NKV)), 128, 0, stream>>>(qptr, kptr, w.q_norm, w.k_norm, rows,
                                                                            NH, NKV, HD, start_pos, theta, eps);
                dim3 sg((unsigned) std::max(1, (kv_dim + 255) / 256), (unsigned) rows);
                k_store_kv_f32<<<sg, 256, 0, stream>>>(kptr, vptr, kl, vl, rows, start_pos, kv_dim);
                const int smem = std::max(1, start_pos + rows) * (int) sizeof(float);
                dim3 ag((unsigned) NH, (unsigned) rows);
                k_attn_causal_f32<<<ag, 128, (size_t) smem, stream>>>(qptr, kl, vl, sc.attn.f(), rows, start_pos, NH,
                                                              NKV, HD, 1.0f / sqrtf((float) HD), 0);
            }
            if (single) {
                if (!gemv_bf16_f32(sc.attn.f(), qdim, w.bo, H, nullptr, 0, nullptr, 0, nullptr, sc.cur.f(), err,
                                   nullptr, nullptr, 0.f, 1))
                    return false;
            } else {
                if (!linear_f32(sc.attn.f(), rows, qdim, w.o, H, nullptr, sc.norm.f(), err)) return false;
                k_add_f32<<<(unsigned) ((n_h + 255) / 256), 256, 0, stream>>>(sc.cur.f(), sc.norm.f(), n_h);
            }
            if (single) {
                if (!sc.gu.ensure((size_t) 2 * FF * 4, err)) return false;
                if (!gemv_bf16_f32(sc.cur.f(), H, w.bgate, FF, w.bup, FF, nullptr, 0, nullptr, sc.gu.f(), err,
                                   nullptr, w.ffn_norm, eps))
                    return false;
                if (!gemv_bf16_f32(sc.gu.f(), FF, w.bdown, H, nullptr, 0, nullptr, 0, nullptr, sc.cur.f(), err,
                                   sc.gu.f() + FF, nullptr, 0.f, 1))
                    return false;
            } else {
                k_rmsnorm_rows_f32<<<rb, 256, 0, stream>>>(sc.cur.f(), w.ffn_norm, sc.norm.f(), rows, H, eps);
                if (!linear_f32(sc.norm.f(), rows, H, w.gate, FF, nullptr, sc.gate.f(), err)) return false;
                if (!linear_f32(sc.norm.f(), rows, H, w.up, FF, nullptr, sc.up.f(), err)) return false;
                k_swiglu_f32<<<(unsigned) (((size_t) rows * FF + 255) / 256), 256, 0, stream>>>(sc.gate.f(), sc.up.f(),
                                                                                     (size_t) rows * FF);
                if (!linear_f32(sc.gate.f(), rows, FF, w.down, H, nullptr, sc.down.f(), err)) return false;
                k_add_f32<<<(unsigned) ((n_h + 255) / 256), 256, 0, stream>>>(sc.cur.f(), sc.down.f(), n_h);
            }
        }
        k_rmsnorm_rows_f32<<<1, 256, 0, stream>>>(sc.cur.f() + (size_t) (rows - 1) * H, final_norm, out_last, 1, H, eps);
        return true;
    }

    const ConvW& conv_weight(const std::string& name, bool transpose, std::string& err) {
        auto it = convs.find(name);
        if (it != convs.end()) return it->second;
        const T* t = get(name);
        if (!t || t->ndim != 3) {
            err = "qwen3tts: missing F32 conv weight " + name;
            static ConvW dummy{};
            return dummy;
        }
        const float* src_dev = reinterpret_cast<const float*>(t->p);
        if (t->bf16) {
            const auto fit = f32_weights.find(name);
            if (fit == f32_weights.end()) {
                err = "qwen3tts: missing converted conv weight " + name;
                static ConvW dummy{};
                return dummy;
            }
            src_dev = fit->second->f();
        }
        ConvW c;
        if (transpose) {
            c.cin = (int) t->dim[0]; c.cout = (int) t->dim[1]; c.k = (int) t->dim[2];
        } else {
            c.cout = (int) t->dim[0]; c.cin = (int) t->dim[1]; c.k = (int) t->dim[2];
        }
        const size_t n = (size_t) c.cin * c.cout * c.k * 4;
        float* w = nullptr;
        if (cudaMalloc((void**) &w, n) != cudaSuccess) {
            err = "qwen3tts: out of memory for conv " + name;
            static ConvW dummy{};
            return dummy;
        }
        owned.push_back(w);
        // Repack to [k][cout][cin] row-major on device.
        const size_t count = (size_t) c.cin * c.cout * c.k;
        k_conv_repack_f32<<<(unsigned) ((count + 255) / 256), 256, 0, stream>>>(
            src_dev, w, c.cin, c.cout, c.k, transpose ? 1 : 0, count);
        c.w = w;
        return convs.emplace(name, c).first->second;
    }

    bool conv1d_f32(const float* x, int Cin, int T, const std::string& wname, const float* bias, int Cout, int K,
                    int dilation, float* y, std::string& err) {
        const ConvW& cw = conv_weight(wname, false, err);
        if (!err.empty()) return false;
        if (cw.cin != Cin || cw.cout != Cout || cw.k != K) {
            err = "qwen3tts: conv geometry mismatch for " + wname;
            return false;
        }
        const int pad = (K - 1) * dilation;
        Buf shifted, tmp;
        if (!shifted.ensure((size_t) Cin * T * 4, err) || !tmp.ensure((size_t) Cout * T * 4, err)) return false;
        if (bias) k_conv1d_bias_f32<<<(unsigned) ((Cout * T + 255) / 256), 256, 0, stream>>>(y, bias, Cout, T);
        else cudaMemset(y, 0, (size_t) Cout * T * 4);
        const int pad_k = (K - 1) * dilation;
        for (int k = 0; k < K; ++k) {
            const size_t n = (size_t) Cin * T;
            k_shift_f32<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(x, shifted.f(), Cin, T, k * dilation, pad_k);
            if (!gemm_nn_f32(cw.w + (size_t) k * Cout * Cin, shifted.f(), tmp.f(), Cout, T, Cin, 0.f, err)) return false;
            k_add_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, tmp.f(), (size_t) Cout * T);
        }
        return true;
    }

    bool conv_transpose_f32(const float* x, int Cin, int T, const std::string& wname, const float* bias, int Cout,
                            int K, int stride, float* y, std::string& err) {
        const ConvW& cw = conv_weight(wname, true, err);
        if (!err.empty()) return false;
        if (cw.cin != Cin || cw.cout != Cout || cw.k != K) {
            err = "qwen3tts: conv_transpose geometry mismatch for " + wname;
            return false;
        }
        const int Tout = T * stride;
        if (bias) k_convtranspose_bias_f32<<<(unsigned) ((Cout * Tout + 255) / 256), 256, 0, stream>>>(y, bias, Cout, Tout);
        else cudaMemset(y, 0, (size_t) Cout * Tout * 4);
        Buf tmp;
        if (!tmp.ensure((size_t) Cout * T * 4, err)) return false;
        for (int k = 0; k < K; ++k) {
            if (!gemm_nn_f32(cw.w + (size_t) k * Cout * Cin, x, tmp.f(), Cout, T, Cin, 0.f, err)) return false;
            k_convtranspose_scatter_add_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(
                tmp.f(), y, Cout, T, stride, k, Tout);
        }
        return true;
    }

    // Conv1d over an explicitly padded signal; extracts stride-spaced columns of the valid conv.
    bool conv1d_general_f32(const float* x, int Cin, int T, const std::string& wname, const float* bias, int Cout,
                            int K, int dilation, int stride, int left, int right, int pad_mode, float* y,
                            std::string& err) {
        if (pad_mode == 1 && (left >= T || right >= T)) {
            err = "qwen3tts: reflect padding is longer than the signal";
            return false;
        }
        const int Tp = T + left + right;
        const int offset = (K - 1) * dilation;
        if (Tp <= offset) {
            err = "qwen3tts: conv input is shorter than its kernel";
            return false;
        }
        const int Tout = (Tp - 1 - offset) / stride + 1;
        Buf xpad, full;
        if (!xpad.ensure((size_t) Cin * Tp * 4, err) || !full.ensure((size_t) Cout * Tp * 4, err)) return false;
        k_pad1d_f32<<<(unsigned) (((size_t) Cin * Tp + 255) / 256), 256, 0, stream>>>(x, xpad.f(), Cin, T, left, right, pad_mode);
        if (!conv1d_f32(xpad.f(), Cin, Tp, wname, bias, Cout, K, dilation, full.f(), err)) return false;
        k_extract_strided_f32<<<(unsigned) (((size_t) Cout * Tout + 255) / 256), 256, 0, stream>>>(full.f(), y, Cout, Tp,
                                                                                       offset, stride, Tout);
        return true;
    }

    bool tdn_reflect_f32(const float* x, int Cin, int T, const std::string& module, int Cout, int K, int dilation,
                         bool relu, float* y, std::string& err) {
        const float* w = f32_any(module + ".conv.weight", err);
        if (!w) return false;
        const float* b = f32_any(module + ".conv.bias", err);
        if (!b) return false;
        if (K == 1) {
            if (!gemm_nn_f32(w, x, y, Cout, T, Cin, 0.f, err)) return false;
            k_bias_row_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, b, Cout, T);
        } else {
            const int eff = (K - 1) * dilation + 1;
            const int pad = (eff - 1) / 2;
            if (!conv1d_general_f32(x, Cin, T, module + ".conv.weight", b, Cout, K, dilation, 1, pad, pad, 1, y, err))
                return false;
        }
        if (relu) k_relu_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, (size_t) Cout * T);
        return true;
    }

    bool pointwise_f32(const float* x, int Cin, int T, const std::string& wname, const std::string& bname, int Cout,
                       float* y, std::string& err) {
        const float* w = f32_any(wname, err);
        if (!w) return false;
        if (!gemm_nn_f32(w, x, y, Cout, T, Cin, 0.f, err)) return false;
        if (!bname.empty()) {
            const float* b = f32_any(bname, err);
            if (!b) return false;
            k_bias_row_f32<<<(unsigned) (((size_t) Cout * T + 255) / 256), 256, 0, stream>>>(y, b, Cout, T);
        }
        return true;
    }

    bool speaker_embed(const float* pcm, int samples, std::vector<float>& out, std::string& err) {
        const int enc_dim = pack.speaker_enc_dim;
        if (enc_dim <= 0) {
            err = "qwen3tts: pack has no speaker encoder";
            return false;
        }
        std::vector<float> mel;
        int n_mels = 0, T = 0;
        if (!qwen3tts_mel_f32(pcm, samples, mel, n_mels, T, err)) return false;
        Buf d_mel, cur, td1, td2, resout, tmp, chunk, next, scale, mean, stdv;
        if (!d_mel.ensure(mel.size() * 4, err) || !cur.ensure((size_t) 512 * T * 4, err) ||
            !td1.ensure((size_t) 512 * T * 4, err) || !td2.ensure((size_t) 512 * T * 4, err) ||
            !resout.ensure((size_t) 512 * T * 4, err) || !tmp.ensure((size_t) 512 * T * 4, err) ||
            !chunk.ensure((size_t) 1536 * T * 4, err) || !next.ensure((size_t) 1536 * T * 4, err) ||
            !scale.ensure((size_t) 512 * 4, err) || !mean.ensure((size_t) 1536 * 4, err) ||
            !stdv.ensure((size_t) 1536 * 4, err))
            return false;
        CK(cudaMemcpy(d_mel.p, mel.data(), mel.size() * 4, cudaMemcpyHostToDevice));
        if (!tdn_reflect_f32(d_mel.f(), 128, T, "speaker_encoder.blocks.0", 512, 5, 1, true, cur.f(), err)) return false;
        Buf saved[3];
        const int dilations[3] = {2, 3, 4};
        for (int b = 1; b <= 3; ++b) {
            const std::string bp = "speaker_encoder.blocks." + std::to_string(b);
            if (!tdn_reflect_f32(cur.f(), 512, T, bp + ".tdnn1", 512, 1, 1, true, td1.f(), err)) return false;
            CK(cudaMemcpy(resout.p, td1.p, (size_t) 64 * T * 4, cudaMemcpyDeviceToDevice));
            for (int i = 1; i < 8; ++i) {
                const size_t nt = (size_t) 64 * T;
                k_res2net_input_f32<<<(unsigned) ((nt + 255) / 256), 256, 0, stream>>>(td1.f(), resout.f(), tmp.f(), i, 64, T,
                                                                            i >= 2 ? 1 : 0);
                if (!tdn_reflect_f32(tmp.f(), 64, T,
                                     bp + ".res2net_block.blocks." + std::to_string(i - 1), 64, 3, dilations[b - 1],
                                     true, resout.f() + (size_t) i * 64 * T, err))
                    return false;
            }
            if (!tdn_reflect_f32(resout.f(), 512, T, bp + ".tdnn2", 512, 1, 1, true, td2.f(), err)) return false;
            k_channel_stats_f32<<<512, 256, 0, stream>>>(td2.f(), mean.f(), stdv.f(), 512, T, 1e-12f);
            if (!pointwise_f32(mean.f(), 512, 1, bp + ".se_block.conv1.weight", bp + ".se_block.conv1.bias", 128,
                               tmp.f(), err))
                return false;
            k_relu_f32<<<1, 256, 0, stream>>>(tmp.f(), 128);
            if (!pointwise_f32(tmp.f(), 128, 1, bp + ".se_block.conv2.weight", bp + ".se_block.conv2.bias", 512,
                               scale.f(), err))
                return false;
            k_sigmoid_f32<<<1, 256, 0, stream>>>(scale.f(), 512);
            k_mul_channel_f32<<<(unsigned) (((size_t) 512 * T + 255) / 256), 256, 0, stream>>>(td2.f(), scale.f(), 512, T);
            const size_t nt = (size_t) 512 * T;
            k_add_f32<<<(unsigned) ((nt + 255) / 256), 256, 0, stream>>>(td2.f(), cur.f(), nt);
            cur.swap(td2);
            if (!saved[b - 1].ensure(nt * 4, err)) return false;
            CK(cudaMemcpy(saved[b - 1].p, cur.p, nt * 4, cudaMemcpyDeviceToDevice));
        }
        // Multi-layer feature aggregation over blocks 1..3.
        for (int i = 0; i < 3; ++i)
            CK(cudaMemcpy(chunk.f() + (size_t) i * 512 * T, saved[i].f(), (size_t) 512 * T * 4,
                          cudaMemcpyDeviceToDevice));
        if (!tdn_reflect_f32(chunk.f(), 1536, T, "speaker_encoder.mfa", 1536, 1, 1, true, next.f(), err)) return false;
        // Attentive statistics pooling.
        k_channel_stats_f32<<<1536, 256, 0, stream>>>(next.f(), mean.f(), stdv.f(), 1536, T, 1e-12f);
        Buf asp_tmp, big, attn, pooled, fc;
        if (!asp_tmp.ensure((size_t) 128 * T * 4, err) || !big.ensure((size_t) 4608 * T * 4, err) ||
            !attn.ensure((size_t) 1536 * T * 4, err) || !pooled.ensure((size_t) 3072 * 4, err) ||
            !fc.ensure((size_t) enc_dim * 4, err))
            return false;
        k_fill_asp_cat_f32<<<(unsigned) (((size_t) 1536 * T + 255) / 256), 256, 0, stream>>>(next.f(), mean.f(), stdv.f(),
                                                                                 big.f(), 1536, T);
        if (!tdn_reflect_f32(big.f(), 4608, T, "speaker_encoder.asp.tdnn", 128, 1, 1, true, asp_tmp.f(), err))
            return false;
        k_tanh_f32<<<(unsigned) (((size_t) 128 * T + 255) / 256), 256, 0, stream>>>(asp_tmp.f(), (size_t) 128 * T);
        if (!pointwise_f32(asp_tmp.f(), 128, T, "speaker_encoder.asp.conv.weight", "speaker_encoder.asp.conv.bias",
                           1536, attn.f(), err))
            return false;
        k_softmax_rows_f32<<<1536, 256, 0, stream>>>(attn.f(), 1536, T);
        k_weighted_stats_f32<<<1536, 256, 0, stream>>>(next.f(), attn.f(), mean.f(), stdv.f(), 1536, T, 1e-12f);
        CK(cudaMemcpy(pooled.p, mean.f(), (size_t) 1536 * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(pooled.f() + 1536, stdv.f(), (size_t) 1536 * 4, cudaMemcpyDeviceToDevice));
        if (!pointwise_f32(pooled.f(), 3072, 1, "speaker_encoder.fc.weight", "speaker_encoder.fc.bias", enc_dim,
                           fc.f(), err))
            return false;
        out.resize((size_t) enc_dim);
        CK(cudaMemcpy(out.data(), fc.p, out.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }

    // Causal Conv1d (MimiConv1d): left padding = effective kernel - stride, right padding chosen so the
    // output length is ceil((T - eff + pad_total) / stride) + 1 matches PyTorch.
    bool conv_causal_f32(const float* x, int Cin, int T, const std::string& wname, const std::string& bname, int Cout,
                         int K, int dilation, int stride, int pad_mode, Buf& out, int& Tout, std::string& err) {
        const int eff = (K - 1) * dilation + 1;
        const int pt = eff - stride;
        if (pt < 0) {
            err = "qwen3tts: invalid conv padding";
            return false;
        }
        const double nf = std::ceil((double) (T - eff + pt) / stride + 1.0) - 1.0;
        const int ideal = (int) ((long long) std::llround(nf) * stride + eff - pt);
        int right = ideal - T;
        if (right < 0) right = 0;
        const int Tp = T + pt + right;
        const int offset = (K - 1) * dilation;
        Tout = (Tp - 1 - offset) / stride + 1;
        if (Tout <= 0) {
            err = "qwen3tts: conv output is empty";
            return false;
        }
        const float* bias = nullptr;
        if (!bname.empty()) {
            bias = f32_any(bname, err);
            if (!bias) return false;
        }
        if (!out.ensure((size_t) Cout * Tout * 4, err)) return false;
        return conv1d_general_f32(x, Cin, T, wname, bias, Cout, K, dilation, stride, pt, right, pad_mode, out.f(),
                                  err);
    }

#include "impl_methods.cuh"

};
