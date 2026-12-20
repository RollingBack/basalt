// Cross-slot tower state: one batch of activated slots runs the 13 layers as n-token GEMMs, so the
// weight blob is read once per frame instead of once per slot.
struct BatchCtx {
    float* scratch = nullptr;
    float *hidden_in = nullptr, *state_a = nullptr, *state_b = nullptr, *unseen = nullptr;
    float *cat = nullptr, *mixed = nullptr, *xn = nullptr, *qkv = nullptr, *attn = nullptr;
    float *attn_in = nullptr, *h = nullptr, *fn = nullptr, *g = nullptr, *u = nullptr;
    float *gu = nullptr, *mid = nullptr, *head = nullptr;
    float* hidden_src = nullptr;                 // device staging for rows whose hidden arrives from the host
    StepDyn* dyn_h = nullptr;                    // pinned [kMaxBatch] decode staging (fixed address -> capturable memcpy)
    StepDyn* d_dyn = nullptr;                    // device [kMaxBatch] decode copy read by the kernels
    StepDyn* pdyn_h = nullptr;                   // pinned [kMaxBatch] prefill staging (separate: prefill is async)
    StepDyn* pdyn = nullptr;                     // device [kMaxBatch] prefill copy read by the kernels
    double *h_uni = nullptr, *d_uni = nullptr;   // pinned/device [kMaxBatch][16] residual uniforms
    int *h_codes = nullptr, *d_codes = nullptr;  // pinned/device [kMaxBatch][16] sampled codes
    cudaGraphExec_t gexec[TowerCuda::kMaxBatch + 1] = {};   // captured decode frame graph per active count
    int gexec_cap[TowerCuda::kMaxBatch + 1] = {};           // attention smem capacity baked in that graph
    cudaGraphExec_t pgexec[TowerCuda::kMaxBatch + 1] = {};  // captured prefill graph per row count
    int pgexec_cap[TowerCuda::kMaxBatch + 1] = {};
    bool graph_off = false;
    cudaStream_t stream = nullptr;

    ~BatchCtx() {
        for (int i = 0; i <= TowerCuda::kMaxBatch; ++i) {
            if (gexec[i]) cudaGraphExecDestroy(gexec[i]);
            if (pgexec[i]) cudaGraphExecDestroy(pgexec[i]);
        }
        if (stream) cudaStreamDestroy(stream);
        if (scratch) cudaFree(scratch);
        if (d_dyn) cudaFree(d_dyn);
        if (dyn_h) cudaFreeHost(dyn_h);
        if (pdyn) cudaFree(pdyn);
        if (pdyn_h) cudaFreeHost(pdyn_h);
        if (d_uni) cudaFree(d_uni);
        if (h_uni) cudaFreeHost(h_uni);
        if (d_codes) cudaFree(d_codes);
        if (h_codes) cudaFreeHost(h_codes);
    }

    bool init(int D, int I, int V, int q_w, int qkv_w, std::string& err) {
        const size_t per = (size_t) 13 * D + qkv_w + q_w + (size_t) 3 * I + V;
        if (cudaMalloc((void**) &scratch, per * TowerCuda::kMaxBatch * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of device memory for batch scratch";
            return false;
        }
        size_t at = 0;
        auto alloc = [&](size_t cnt) -> float* {
            float* p = scratch + at;
            at += cnt * TowerCuda::kMaxBatch;
            return p;
        };
        hidden_in = alloc(D);
        state_a = alloc(D);
        state_b = alloc(D);
        unseen = alloc(D);
        cat = alloc(2 * D);
        mixed = alloc(D);
        xn = alloc(D);
        qkv = alloc(qkv_w);
        attn = alloc(q_w);
        attn_in = alloc(D);
        h = alloc(D);
        fn = alloc(D);
        g = alloc(I);
        u = alloc(I);
        gu = alloc(I);
        mid = alloc(D);
        head = alloc(V);
        hidden_src = alloc(D);
        while (at < per * TowerCuda::kMaxBatch) scratch[at++] = 0.f;
        const int B = TowerCuda::kMaxBatch;
        if (cudaMalloc((void**) &d_dyn, (size_t) B * sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &dyn_h, (size_t) B * sizeof(StepDyn), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &pdyn, (size_t) B * sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &pdyn_h, (size_t) B * sizeof(StepDyn), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &d_uni, (size_t) B * 16 * sizeof(double)) != cudaSuccess ||
            cudaHostAlloc((void**) &h_uni, (size_t) B * 16 * sizeof(double), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &d_codes, (size_t) B * 16 * sizeof(int)) != cudaSuccess ||
            cudaHostAlloc((void**) &h_codes, (size_t) B * 16 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of memory for batch samples";
            return false;
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: cannot create batch stream";
            return false;
        }
        return true;
    }
};

struct TowerCuda::Shared {
    const TowerWeights* w = nullptr;
    const uint8_t* host_blob = nullptr;
    uint8_t* d_blob = nullptr;
    int layers = 0;
    int D = 0, I = 0, H = 0, V = 0, q_w = 0, kv_w = 0, qkv_w = 0;
    std::unique_ptr<BatchCtx> batch;

    ~Shared() {
        batch.reset();
        if (d_blob) cudaFree(d_blob);
    }
    const uint16_t* dev(const Bf16Mat& m) const {
        const size_t off = (size_t) (reinterpret_cast<const uint8_t*>(m.data) - host_blob);
        return reinterpret_cast<const uint16_t*>(d_blob + off);
    }
};

struct TowerCuda::Impl {
    std::shared_ptr<Shared> s;
    float* d_cache = nullptr;
    float* d_scratch = nullptr;
    int cap = 0;
    float *d_hidden_in = nullptr, *d_state_a = nullptr, *d_state_b = nullptr, *d_unseen = nullptr;
    float *d_cat = nullptr, *d_mixed = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_attn = nullptr;
    float *d_attn_in = nullptr, *d_h = nullptr, *d_fn = nullptr, *d_g = nullptr, *d_u = nullptr;
    float *d_gu = nullptr, *d_mid = nullptr, *d_head = nullptr, *d_hidden_src = nullptr;
    double* d_uni = nullptr;
    int* d_codes = nullptr;
    int* h_codes = nullptr;                 // pinned host buffer for the async D2H of the residual codes
    StepDyn* dyn_h = nullptr;               // pinned host staging for StepDyn (fixed address -> capturable memcpy)
    StepDyn* d_dyn = nullptr;               // device copy read by the tower kernels
    StepDyn* pre_dyn_h = nullptr;           // pinned [cap] prefill staging, one slot per row position (rows queue async)
    StepDyn* pre_dyn = nullptr;             // device [cap] prefill copy read by the tower kernels
    double* h_uni = nullptr;                // pinned host staging for the residual uniforms
    cudaGraphExec_t gexec = nullptr;        // captured per-frame tower graph (decode path)
    cudaEvent_t done = nullptr;             // prefill/mix completion, ordered before the shared batch stream
    bool graph_off = false;                 // capture unsupported: fall back to direct launches
    std::vector<float> head_host;
    cudaStream_t stream = nullptr;

    ~Impl() {
        if (gexec) cudaGraphExecDestroy(gexec);
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
        if (d_cache) cudaFree(d_cache);
        if (d_scratch) cudaFree(d_scratch);
        if (d_uni) cudaFree(d_uni);
        if (d_codes) cudaFree(d_codes);
        if (h_codes) cudaFreeHost(h_codes);
        if (d_dyn) cudaFree(d_dyn);
        if (dyn_h) cudaFreeHost(dyn_h);
        if (pre_dyn) cudaFree(pre_dyn);
        if (pre_dyn_h) cudaFreeHost(pre_dyn_h);
        if (h_uni) cudaFreeHost(h_uni);
    }

    const uint16_t* dev(const Bf16Mat& m) const { return s->dev(m); }

    // Per-slot scratch and stream over shared weights.
    bool init(std::shared_ptr<Shared> shared, std::string& err) {
        s = std::move(shared);
        const int D = s->D, I = s->I, V = s->V, q_w = s->q_w, qkv_w = s->qkv_w;
        const size_t exact = (size_t) 13 * D + qkv_w + q_w + (size_t) 3 * I + V;
        if (cudaMalloc((void**) &d_scratch, exact * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of device memory for scratch";
            return false;
        }
        size_t at = 0;
        auto alloc = [&](size_t cnt) -> float* {
            float* p = d_scratch + at;
            at += cnt;
            return p;
        };
        d_hidden_in = alloc(D);
        d_state_a = alloc(D);
        d_state_b = alloc(D);
        d_unseen = alloc(D);
        d_cat = alloc(2 * D);
        d_mixed = alloc(D);
        d_xn = alloc(D);
        d_qkv = alloc(qkv_w);
        d_attn = alloc(q_w);
        d_attn_in = alloc(D);
        d_h = alloc(D);
        d_fn = alloc(D);
        d_g = alloc(I);
        d_u = alloc(I);
        d_gu = alloc(I);
        d_mid = alloc(D);
        d_head = alloc(V);
        d_hidden_src = alloc(D);
        head_host.assign((size_t) V, 0.f);
        if (cudaMalloc((void**) &d_uni, 16 * sizeof(double)) != cudaSuccess ||
            cudaMalloc((void**) &d_codes, 16 * sizeof(int)) != cudaSuccess ||
            cudaMallocHost((void**) &h_codes, 16 * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**) &d_dyn, sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &dyn_h, sizeof(StepDyn), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &h_uni, 16 * sizeof(double), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of memory for residual samples";
            return false;
        }
        (void) cudaFuncSetAttribute(k_attn_gated, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        (void) cudaGetLastError();
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: cannot create stream";
            return false;
        }
        return true;
    }

    // One layer over `n_tok` contiguous rows of the per-call scratch (one row for the single-slot path).
    struct LayerIO {
        int n_tok = 1;
        float *hidden_in = nullptr, *hidden_out = nullptr, *unseen = nullptr, *cat = nullptr, *mixed = nullptr;
        float *xn = nullptr, *qkv = nullptr, *attn = nullptr, *attn_in = nullptr, *h = nullptr, *fn = nullptr;
        float *g = nullptr, *u = nullptr, *gu = nullptr, *mid = nullptr;
        const StepDyn* d_dyn = nullptr;
        int smem_cap = 0;
    };

    bool run_layer(const TowerWeights& tw, const TowerLayerWeights& L, int layer_idx, LayerIO& r, int allow_unseen,
                   const int* d_code_base, int code_stride, int code_off, cudaStream_t st, std::string& err) {
        const AudioGeometry& g = tw.geo;
        const int D = s->D, I = s->I, H = s->H, V = s->V, q_w = s->q_w, kv_w = s->kv_w, qkv_w = s->qkv_w;
        const int n = r.n_tok;
        k_mix_norm<<<n, 256, 0, st>>>(r.hidden_in, dev(L.embed), d_code_base, code_stride, code_off, allow_unseen, V,
                                      r.unseen, r.d_dyn, layer_idx, dev(L.enorm), dev(L.hnorm), r.cat, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.cat, 2 * D, dev(L.eh_proj), r.mixed, D, 2 * D, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda eh_proj: ") + e.what();
            return false;
        }
        k_zero_centered_rms<<<n, 256, 0, st>>>(r.mixed, dev(L.attn_norm), r.xn, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.xn, D, dev(L.wqkv), r.qkv, qkv_w, D, qkv_w, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda wqkv: ") + e.what();
            return false;
        }
        k_qk_norm_rope<<<dim3(g.n_head + g.n_local_heads, n), 256, 0, st>>>(
            r.qkv, dev(L.q_norm), dev(L.k_norm), g.n_head, g.n_local_heads, H,
            (int) std::lround((double) H * g.rotary_percent), q_w, kv_w, qkv_w, r.d_dyn, layer_idx, g.rope_base,
            g.norm_eps);
        k_copy_v<<<n, 256, 0, st>>>(r.qkv, r.d_dyn, kv_w, qkv_w, q_w, layer_idx);
        const float scale = 1.0f / std::sqrt((float) H);
        k_attn_gated<<<dim3(g.n_head, n), 512, (size_t) (r.smem_cap + 1) * sizeof(float), st>>>(
            r.qkv, r.d_dyn, layer_idx, g.n_head, g.n_local_heads, H, kv_w, q_w, qkv_w, scale, r.attn);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.attn, q_w, dev(L.wo), r.attn_in, D, q_w, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda wo: ") + e.what();
            return false;
        }
        k_residual_rms<<<n, 256, 0, st>>>(r.mixed, r.attn_in, dev(L.ffn_norm), r.h, r.fn, D, g.norm_eps);
        try {
            kernels::bf16_gemv_fp32_mmvf_pair(r.fn, D, dev(L.w1), r.g, I, I, dev(L.w3), r.u, I, I, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda w1/w3: ") + e.what();
            return false;
        }
        k_silu_mul<<<dim3((I + 255) / 256, n), 256, 0, st>>>(r.g, r.u, r.gu, I);
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(r.gu, I, dev(L.w2), r.mid, D, I, D, n, st);
        } catch (const std::exception& e) {
            err = std::string("tower_cuda w2: ") + e.what();
            return false;
        }
        k_residual_rms<<<n, 256, 0, st>>>(r.h, r.mid, dev(L.final_norm), nullptr, r.hidden_out, D, g.norm_eps);
        TCK(cudaGetLastError());
        return true;
    }
};

TowerCuda::TowerCuda() = default;
TowerCuda::~TowerCuda() = default;

bool TowerCuda::load(const TowerWeights& w, std::string& err) {
    ready_ = false;
    w_ = &w;
    geo_ = w.geo;
    impl_.reset();
    shared_.reset();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        (void) cudaGetLastError();
        return true;   // host fallback
    }
    auto sh = std::make_shared<Shared>();
    sh->w = &w;
    sh->host_blob = w.blob.data();
    const AudioGeometry& g = w.geo;
    sh->D = g.dim;
    sh->I = g.intermediate_size;
    sh->H = g.head_dim;
    sh->V = g.codebook_vocab;
    sh->q_w = g.n_head * g.head_dim;
    sh->kv_w = g.n_local_heads * g.head_dim;
    sh->qkv_w = 2 * sh->q_w + 2 * sh->kv_w;
    sh->layers = (int) (w.shared.size() + w.residual.size());
    if (sh->H > 256 || g.head_dim <= 0 || g.n_head <= 0 || g.n_local_heads <= 0 ||
        g.n_head % g.n_local_heads != 0) {
        err = "tower_cuda: unsupported tower head geometry";
        return false;
    }
    if (w.blob.empty() || w.blob.size() > (size_t) 4 * 1024 * 1024 * 1024) {
        err = "tower_cuda: bad weight blob";
        return false;
    }
    if (cudaMalloc((void**) &sh->d_blob, w.blob.size()) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "tower_cuda: out of device memory for tower weights";
        return false;
    }
    if (cudaMemcpy(sh->d_blob, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("tower_cuda upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    auto impl = std::make_unique<Impl>();
    if (!impl->init(sh, err)) return false;
    shared_ = std::move(sh);
    impl_ = std::move(impl);
    ready_ = true;
    return true;
}

std::unique_ptr<TowerCuda> TowerCuda::clone() const {
    auto out = std::make_unique<TowerCuda>();
    out->w_ = w_;
    out->geo_ = geo_;
    out->shared_ = shared_;
    if (ready_ && shared_ && impl_) {
        auto impl = std::make_unique<Impl>();
        std::string err;
        if (!impl->init(shared_, err)) return nullptr;
        out->impl_ = std::move(impl);
        out->ready_ = true;
    }
    return out;
}

bool TowerCuda::begin(int max_seq_len, std::string& err) {
    if (!w_) {
        err = "tower_cuda: load first";
        return false;
    }
    if (max_seq_len < 1) {
        err = "tower_cuda: max_seq_len < 1";
        return false;
    }
    if (!ready_) return cpu_.init(*w_, max_seq_len, err);
    if (max_seq_len > impl_->cap || !impl_->d_cache) {
        if (impl_->stream) cudaStreamSynchronize(impl_->stream);
        if (impl_->gexec) {                     // cache pointers are baked into the frame graph
            cudaGraphExecDestroy(impl_->gexec);
            impl_->gexec = nullptr;
        }
        if (impl_->d_cache) {
            cudaFree(impl_->d_cache);
            impl_->d_cache = nullptr;
            impl_->cap = 0;
        }
        if (impl_->pre_dyn) {
            cudaFree(impl_->pre_dyn);
            impl_->pre_dyn = nullptr;
        }
        if (impl_->pre_dyn_h) {
            cudaFreeHost(impl_->pre_dyn_h);
            impl_->pre_dyn_h = nullptr;
        }
        const size_t bytes = (size_t) shared_->layers * 2 * (size_t) max_seq_len * (size_t) shared_->kv_w * sizeof(float);
        if (cudaMalloc((void**) &impl_->d_cache, bytes) != cudaSuccess ||
            cudaMalloc((void**) &impl_->pre_dyn, (size_t) max_seq_len * sizeof(StepDyn)) != cudaSuccess ||
            cudaHostAlloc((void**) &impl_->pre_dyn_h, (size_t) max_seq_len * sizeof(StepDyn), cudaHostAllocDefault) !=
                cudaSuccess) {
            (void) cudaGetLastError();
            err = "tower_cuda: out of device memory for tower K/V caches";
            return false;
        }
        impl_->cap = max_seq_len;
    }
    return true;
}

void TowerCuda::set_seed(uint64_t seed) {
    rng_.seed(seed);
    if (!ready_) cpu_.set_seed(seed);
}

bool TowerCuda::prefill_row(const float* hidden_d, int position, const Frame& prev, const Frame& next, std::string& err) {
    return ready_ ? prefill_row_gpu(hidden_d, position, prev, next, err) : cpu_.prefill_row(hidden_d, position, prev, next, err);
}

bool TowerCuda::decode_step_launch(const float* logits, int64_t vocab, const float* hidden_d, int position,
                                   const Frame& prev, const SamplingParams& sampling, const int64_t* history,
                                   int n_history, std::string& err) {
    pending_.ids.clear();
    if (!ready_) {
        Frame out;
        if (!cpu_.decode_step(logits, vocab, hidden_d, position, prev, sampling, history, n_history, out, err))
            return false;
        pending_ = std::move(out);
        return true;
    }
    return decode_step_launch_gpu(logits, vocab, hidden_d, position, prev, sampling, history, n_history, err);
}

bool TowerCuda::decode_step_collect(Frame& out, std::string& err) {
    if (!ready_) {
        out = std::move(pending_);
        pending_.ids.clear();
        return true;
    }
    return decode_step_collect_gpu(out, err);
}

bool TowerCuda::decode_step(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                            const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                            std::string& err) {
    if (!decode_step_launch(logits, vocab, hidden_d, position, prev, sampling, history, n_history, err)) return false;
    return decode_step_collect(out, err);
}
