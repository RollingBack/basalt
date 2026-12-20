bool TowerCuda::prefill_row_gpu(const float* hidden_d, int position, const Frame& prev, const Frame& next,
                                std::string& err) {
    if (!impl_ || position < 0 || position >= impl_->cap) {
        err = "tower_cuda: position out of range";
        return false;
    }
    const AudioGeometry& g = geo_;
    if ((int) next.ids.size() != 1 + g.num_codebooks) {
        err = "tower_cuda: bad frame width";
        return false;
    }
    Impl& I = *impl_;
    const cudaStream_t stream = I.stream;
    if (!I.d_cache || !I.pre_dyn || !I.pre_dyn_h) {
        err = "tower_cuda: begin() before prefill";
        return false;
    }
    StepDyn& d = I.pre_dyn_h[position];    // per-position slot: rows queue async on the stream
    const float* hid_src = hidden_d;
    if (!is_device_ptr(hidden_d)) {     // host callers: stage the row on the device first
        TCK(cudaMemcpyAsync(I.d_hidden_src, hidden_d, (size_t) I.s->D * sizeof(float), cudaMemcpyHostToDevice, stream));
        hid_src = I.d_hidden_src;
    }
    d.hidden_src = hid_src;
    d.position = position;
    d.semantic = (next.ids[0] >= g.semantic_start_token && next.ids[0] <= g.semantic_end_token) ? 1 : 0;
    d.rows_n = 0;
    if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
        prev.ids[0] <= g.semantic_end_token) {
        for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
            const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) I.s->V - 1);
            d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * I.s->V + code);
        }
    }
    for (int li = 0; li < 16; ++li) d.code[li] = 0;
    const int c0 = (int) std::clamp(next.ids[1], (int64_t) 0, (int64_t) I.s->V - 1);
    for (size_t i = 0; i < w_->shared.size(); ++i) d.code[i] = c0;
    for (int j = 0; j < g.codebook_layers; ++j)
        d.code[w_->shared.size() + (size_t) j] = (int) std::clamp(next.ids[(size_t) (1 + j)], (int64_t) 0, (int64_t) I.s->V - 1);
    d.temperature = 0.f;
    d.top_k = 1;
    d.top_p = 1.f;
    d.cache_base = I.d_cache;
    d.cap = I.cap;
    TCK(cudaMemcpyAsync(I.pre_dyn + position, &d, sizeof(StepDyn), cudaMemcpyHostToDevice, stream));
    k_copy_in<<<1, 256, 0, stream>>>(I.pre_dyn + position, I.d_hidden_in, I.s->D);
    k_unseen_rows<<<1, 256, 0, stream>>>(I.dev(w_->codebook_embeddings), I.pre_dyn + position, I.s->D, I.d_unseen);
    Impl::LayerIO io{};
    io.n_tok = 1;
    io.d_dyn = I.pre_dyn + position;
    io.smem_cap = I.cap;
    io.hidden_in = I.d_hidden_in;
    io.hidden_out = I.d_state_a;
    io.unseen = I.d_unseen;
    io.cat = I.d_cat;
    io.mixed = I.d_mixed;
    io.xn = I.d_xn;
    io.qkv = I.d_qkv;
    io.attn = I.d_attn;
    io.attn_in = I.d_attn_in;
    io.h = I.d_h;
    io.fn = I.d_fn;
    io.g = I.d_g;
    io.u = I.d_u;
    io.gu = I.d_gu;
    io.mid = I.d_mid;
    int li = 0;
    for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
        if (!I.run_layer(*w_, w_->shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, stream, err)) return false;
        std::swap(io.hidden_in, io.hidden_out);
    }
    for (int j = 0; j < g.codebook_layers; ++j, ++li) {
        if (!I.run_layer(*w_, w_->residual[(size_t) j], li, io, 0, nullptr, 0, 0, stream, err)) return false;
        std::swap(io.hidden_in, io.hidden_out);
    }
    TCK(cudaGetLastError());
    return true;
}

bool TowerCuda::decode_step_launch_gpu(const float* logits, int64_t vocab, const float* hidden_d, int position,
                                       const Frame& prev, const SamplingParams& sampling, const int64_t* history,
                                       int n_history, std::string& err) {
    if (!impl_ || position < 0 || position >= impl_->cap) {
        err = "tower_cuda: position out of range";
        return false;
    }
    Frame& out = pending_;
    const AudioGeometry& g = geo_;
    Impl& I = *impl_;
    const cudaStream_t stream = I.stream;
    const int D = I.s->D, V = I.s->V;
    (void) D;
    (void) V;
    int64_t main_id = 0;
    if (!sample_tower_main(logits, vocab, g, sampling, rng_, history, n_history, main_id, err)) return false;
    out.ids.assign((size_t) (1 + g.num_codebooks), 0);
    out.ids[0] = main_id;
    const bool semantic = main_id >= g.semantic_start_token && main_id <= g.semantic_end_token;
    const int c0 = semantic ? (int) std::clamp(main_id - g.semantic_start_token, (int64_t) 0, (int64_t) I.s->V - 1) : 0;
    out.ids[1] = c0;

    // Per-frame dynamic inputs, uploaded once per launch as a StepDyn block.
    StepDyn& d = *I.dyn_h;
    const float* hid_src = hidden_d;
    if (!is_device_ptr(hidden_d)) {     // host callers: stage the row on the device first
        TCK(cudaMemcpyAsync(I.d_hidden_src, hidden_d, (size_t) I.s->D * sizeof(float), cudaMemcpyHostToDevice, stream));
        hid_src = I.d_hidden_src;
    }
    d.hidden_src = hid_src;
    d.position = position;
    d.semantic = semantic ? 1 : 0;
    d.rows_n = 0;
    if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
        prev.ids[0] <= g.semantic_end_token) {
        for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
            const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) I.s->V - 1);
            d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * I.s->V + code);
        }
    }
    for (int li = 0; li < 16; ++li) d.code[li] = c0;
    d.temperature = sampling.temperature;
    d.top_k = sampling.top_k;
    d.top_p = sampling.top_p;
    d.cache_base = I.d_cache;
    d.cap = I.cap;
    const int legal = std::min(g.residual_codebook, I.s->V);
    if (g.codebook_layers > 16) {
        err = "tower_cuda: too many residual layers";
        return false;
    }
    {
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (int j = 0; j < g.codebook_layers; ++j) I.h_uni[j] = uni(rng_);
    }

    // The whole frame: static pointers from this Impl are baked at capture, dynamic values ride in d_dyn / h_uni.
    auto launch_frame = [&]() -> bool {
        TCK(cudaMemcpyAsync(I.d_dyn, I.dyn_h, sizeof(StepDyn), cudaMemcpyHostToDevice, stream));
        k_copy_in<<<1, 256, 0, stream>>>(I.d_dyn, I.d_hidden_in, I.s->D);
        k_unseen_rows<<<1, 256, 0, stream>>>(I.dev(w_->codebook_embeddings), I.d_dyn, I.s->D, I.d_unseen);
        Impl::LayerIO io{};
        io.n_tok = 1;
        io.d_dyn = I.d_dyn;
        io.smem_cap = I.cap;
        io.hidden_in = I.d_hidden_in;
        io.hidden_out = I.d_state_a;
        io.unseen = I.d_unseen;
        io.cat = I.d_cat;
        io.mixed = I.d_mixed;
        io.xn = I.d_xn;
        io.qkv = I.d_qkv;
        io.attn = I.d_attn;
        io.attn_in = I.d_attn_in;
        io.h = I.d_h;
        io.fn = I.d_fn;
        io.g = I.d_g;
        io.u = I.d_u;
        io.gu = I.d_gu;
        io.mid = I.d_mid;
        int li = 0;
        for (size_t i = 0; i < w_->shared.size(); ++i, ++li) {
            if (!I.run_layer(*w_, w_->shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, stream, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
        }
        TCK(cudaMemcpyAsync(I.d_uni, I.h_uni, (size_t) g.codebook_layers * sizeof(double), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < g.codebook_layers; ++j, ++li) {
            const int* d_code = j == 0 ? nullptr : I.d_codes;
            if (!I.run_layer(*w_, w_->residual[(size_t) j], li, io, 0, d_code, 0, j - 1, stream, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
            try {
                kernels::bf16_gemv_fp32_mmvf(io.hidden_in, I.dev(w_->heads[(size_t) j]), I.d_head, I.s->D, legal,
                                             stream);
            } catch (const std::exception& e) {
                err = std::string("tower_cuda head: ") + e.what();
                return false;
            }
            k_sample_residual<<<1, 1024, 0, stream>>>(I.d_head, I.s->V, legal, I.d_dyn, I.d_uni, 0, j, I.d_codes, 0, j);
        }
        TCK(cudaMemcpyAsync(I.h_codes, I.d_codes, (size_t) g.codebook_layers * sizeof(int), cudaMemcpyDeviceToHost, stream));
        return true;                // no wait here: decode_step_collect syncs and reads h_codes
    };

    if (!I.gexec && !I.graph_off) {
        const cudaError_t be = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (be == cudaSuccess) {
            const bool okf = launch_frame();
            cudaGraph_t graph = nullptr;
            const cudaError_t ee = cudaStreamEndCapture(stream, &graph);
            if (okf && ee == cudaSuccess && graph) {
                const cudaError_t ie = cudaGraphInstantiate(&I.gexec, graph, 0);
                (void) cudaGraphDestroy(graph);
                if (ie != cudaSuccess || !I.gexec) {
                    I.gexec = nullptr;
                    I.graph_off = true;
                    basalt::log::warn("basalt fishdrama3", "tower frame graph instantiate failed (%s); direct launches", cudaGetErrorString(ie));
                    (void) cudaGetLastError();
                    return launch_frame();
                }
            } else {
                if (graph) cudaGraphDestroy(graph);
                I.graph_off = true;
                const cudaError_t ce = cudaPeekAtLastError();
                basalt::log::warn("basalt fishdrama3", "tower frame graph capture failed (%s); direct launches", cudaGetErrorString(ee != cudaSuccess ? ee : ce));
                (void) cudaGetLastError();
                return launch_frame();
            }
        } else {
            I.graph_off = true;
            basalt::log::warn("basalt fishdrama3", "tower frame graph begin failed (%s); direct launches", cudaGetErrorString(be));
            (void) cudaGetLastError();
        }
    }
    if (I.gexec) {
        TCK(cudaGraphLaunch(I.gexec, stream));
        return true;
    }
    return launch_frame();
}

bool TowerCuda::decode_step_collect_gpu(Frame& out, std::string& err) {
    Impl& I = *impl_;
    const AudioGeometry& g = geo_;
    TCK(cudaStreamSynchronize(I.stream));
    out = pending_;
    for (int j = 0; j < g.codebook_layers; ++j) {
        if (I.h_codes[j] < 0) {
            err = "tower: non-finite logits";
            return false;
        }
        out.ids[(size_t) (2 + j)] = I.h_codes[j];
    }
    return true;
}

bool TowerCuda::decode_batch_launch(const TowerBatchItem* items, int n, std::string& err) {
    if (!items || n < 1 || n > kMaxBatch) {
        err = "tower_cuda: bad batch size";
        return false;
    }
    TowerCuda* first = items[0].tower;
    if (!first || !first->ready_ || !first->impl_ || !first->shared_ || !first->shared_->w) {
        err = "tower_cuda: batch needs the device tower";
        return false;
    }
    Shared& sh = *first->shared_;
    const TowerWeights& w = *sh.w;
    const AudioGeometry& g = w.geo;
    if (g.codebook_layers > 16 || (int) w.shared.size() + (int) w.residual.size() > 16) {
        err = "tower_cuda: too many tower layers";
        return false;
    }
    int max_cap = 0;
    for (int i = 0; i < n; ++i) {
        const TowerBatchItem& it = items[i];
        TowerCuda* t = it.tower;
        if (!t || t->shared_ != first->shared_ || !t->ready_ || !t->impl_ || !it.hidden_d || !it.prev ||
            !it.sampling) {
            err = "tower_cuda: batch item outside the loaded weights";
            return false;
        }
        Impl& I = *t->impl_;
        if (!I.d_cache || it.position < 0 || it.position >= I.cap) {
            err = "tower_cuda: position out of range";
            return false;
        }
        max_cap = std::max(max_cap, I.cap);
    }
    if (!sh.batch) {
        auto bc = std::make_unique<BatchCtx>();
        if (!bc->init(sh.D, sh.I, sh.V, sh.q_w, sh.qkv_w, err)) return false;
        sh.batch = std::move(bc);
    }
    BatchCtx& bc = *sh.batch;
    const int legal = std::min(g.residual_codebook, sh.V);

    // Host side: sample each slot's main token and its residual uniforms; fill its StepDyn row.
    for (int i = 0; i < n; ++i) {
        const TowerBatchItem& it = items[i];
        TowerCuda& t = *it.tower;
        Impl& I = *t.impl_;
        Frame& out = t.pending_;
        int64_t main_id = 0;
        if (!sample_tower_main(it.logits, it.vocab, g, *it.sampling, t.rng_, it.history, it.n_history, main_id, err))
            return false;
        out.ids.assign((size_t) (1 + g.num_codebooks), 0);
        out.ids[0] = main_id;
        const bool semantic = main_id >= g.semantic_start_token && main_id <= g.semantic_end_token;
        const int c0 = semantic ? (int) std::clamp(main_id - g.semantic_start_token, (int64_t) 0, (int64_t) sh.V - 1) : 0;
        out.ids[1] = c0;
        StepDyn& d = bc.dyn_h[i];
        std::memset(&d, 0, sizeof(d));
        const float* hid = it.hidden_d;
        if (!is_device_ptr(hid)) {
            hid = bc.hidden_src + (size_t) i * (size_t) sh.D;
            TCK(cudaMemcpyAsync(bc.hidden_src + (size_t) i * (size_t) sh.D, it.hidden_d,
                                (size_t) sh.D * sizeof(float), cudaMemcpyHostToDevice, bc.stream));
        }
        d.hidden_src = hid;
        d.position = it.position;
        d.semantic = semantic ? 1 : 0;
        d.rows_n = 0;
        if ((int) it.prev->ids.size() == 1 + g.num_codebooks && it.prev->ids[0] >= g.semantic_start_token &&
            it.prev->ids[0] <= g.semantic_end_token) {
            for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
                const int64_t code = std::clamp(it.prev->ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) sh.V - 1);
                d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * sh.V + code);
            }
        }
        for (int li = 0; li < 16; ++li) d.code[li] = c0;
        d.temperature = it.sampling->temperature;
        d.top_k = it.sampling->top_k;
        d.top_p = it.sampling->top_p;
        d.cache_base = I.d_cache;
        d.cap = I.cap;
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (int j = 0; j < g.codebook_layers; ++j) bc.h_uni[(size_t) i * 16 + j] = uni(t.rng_);
        // Order the shared batch stream after this slot's prefill/mix stream.
        TCK(cudaEventRecord(I.done, I.stream));
        TCK(cudaStreamWaitEvent(bc.stream, I.done, 0));
    }

    Impl& I0 = *first->impl_;
    const cudaStream_t st = bc.stream;
    auto launch_frame = [&]() -> bool {
        TCK(cudaMemcpyAsync(bc.d_dyn, bc.dyn_h, (size_t) n * sizeof(StepDyn), cudaMemcpyHostToDevice, st));
        k_copy_in<<<n, 256, 0, st>>>(bc.d_dyn, bc.hidden_in, sh.D);
        k_unseen_rows<<<n, 256, 0, st>>>(sh.dev(w.codebook_embeddings), bc.d_dyn, sh.D, bc.unseen);
        Impl::LayerIO io{};
        io.n_tok = n;
        io.d_dyn = bc.d_dyn;
        io.smem_cap = max_cap;
        io.hidden_in = bc.hidden_in;
        io.hidden_out = bc.state_a;
        io.unseen = bc.unseen;
        io.cat = bc.cat;
        io.mixed = bc.mixed;
        io.xn = bc.xn;
        io.qkv = bc.qkv;
        io.attn = bc.attn;
        io.attn_in = bc.attn_in;
        io.h = bc.h;
        io.fn = bc.fn;
        io.g = bc.g;
        io.u = bc.u;
        io.gu = bc.gu;
        io.mid = bc.mid;
        int li = 0;
        for (size_t i = 0; i < w.shared.size(); ++i, ++li) {
            if (!I0.run_layer(w, w.shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, st, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
        }
        TCK(cudaMemcpyAsync(bc.d_uni, bc.h_uni, (size_t) n * 16 * sizeof(double), cudaMemcpyHostToDevice, st));
        for (int j = 0; j < g.codebook_layers; ++j, ++li) {
            const int* d_code = j == 0 ? nullptr : bc.d_codes;
            if (!I0.run_layer(w, w.residual[(size_t) j], li, io, 0, d_code, 16, j - 1, st, err)) return false;
            std::swap(io.hidden_in, io.hidden_out);
            try {
                kernels::bf16_gemv_fp32_mmvf_multi(io.hidden_in, sh.D, sh.dev(w.heads[(size_t) j]), bc.head, sh.V, sh.D,
                                                   legal, n, st);
            } catch (const std::exception& e) {
                err = std::string("tower_cuda head: ") + e.what();
                return false;
            }
            k_sample_residual<<<n, 1024, 0, st>>>(bc.head, sh.V, legal, bc.d_dyn, bc.d_uni, 16, j, bc.d_codes, 16, j);
        }
        TCK(cudaMemcpyAsync(bc.h_codes, bc.d_codes, (size_t) n * 16 * sizeof(int), cudaMemcpyDeviceToHost, st));
        return true;                // no wait here: decode_batch_collect syncs and reads h_codes
    };

    if (!bc.graph_off) {
        if (bc.gexec[n] && bc.gexec_cap[n] < max_cap) {   // attention smem is baked into the captured graph
            cudaGraphExecDestroy(bc.gexec[n]);
            bc.gexec[n] = nullptr;
            bc.gexec_cap[n] = 0;
        }
        if (!bc.gexec[n]) {
            const cudaError_t be = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            if (be != cudaSuccess) {
                bc.graph_off = true;
                (void) cudaGetLastError();
                basalt::log::warn("basalt fishdrama3", "tower batch graph begin failed (%s); direct launches", cudaGetErrorString(be));
            } else {
                const bool okf = launch_frame();
                cudaGraph_t graph = nullptr;
                const cudaError_t ee = cudaStreamEndCapture(st, &graph);
                if (!okf || ee != cudaSuccess || !graph) {
                    if (graph) cudaGraphDestroy(graph);
                    bc.graph_off = true;
                    const cudaError_t ce = cudaPeekAtLastError();
                    basalt::log::warn("basalt fishdrama3", "tower batch graph capture failed (%s); direct launches", cudaGetErrorString(ee != cudaSuccess ? ee : ce));
                    (void) cudaGetLastError();
                    if (!okf) return false;
                } else {
                    const cudaError_t ie = cudaGraphInstantiate(&bc.gexec[n], graph, 0);
                    (void) cudaGraphDestroy(graph);
                    if (ie != cudaSuccess || !bc.gexec[n]) {
                        bc.gexec[n] = nullptr;
                        bc.graph_off = true;
                        basalt::log::warn("basalt fishdrama3", "tower batch graph instantiate failed (%s); direct launches", cudaGetErrorString(ie));
                        (void) cudaGetLastError();
                    } else {
                        bc.gexec_cap[n] = max_cap;
                    }
                }
            }
        }
    }
    if (bc.gexec[n]) {
        TCK(cudaGraphLaunch(bc.gexec[n], st));
        return true;
    }
    return launch_frame();
}

bool TowerCuda::decode_batch_collect(TowerCuda* const* towers, int n, Frame* out, std::string& err) {
    if (!towers || !out || n < 1 || n > kMaxBatch || !towers[0] || !towers[0]->shared_ ||
        !towers[0]->shared_->batch) {
        err = "tower_cuda: bad batch collect";
        return false;
    }
    BatchCtx& bc = *towers[0]->shared_->batch;
    const AudioGeometry& g = towers[0]->geo_;
    TCK(cudaStreamSynchronize(bc.stream));
    for (int i = 0; i < n; ++i) {
        TowerCuda* t = towers[i];
        if (!t || t->shared_ != towers[0]->shared_) {
            err = "tower_cuda: batch collect across different weights";
            return false;
        }
        Frame f = std::move(t->pending_);
        f.ids.resize((size_t) (1 + g.num_codebooks), 0);
        for (int j = 0; j < g.codebook_layers; ++j) {
            const int c = bc.h_codes[(size_t) i * 16 + j];
            if (c < 0) {
                err = "tower: non-finite logits";
                return false;
            }
            f.ids[(size_t) (2 + j)] = c;
        }
        out[i] = std::move(f);
    }
    return true;
}

bool TowerCuda::prefill_batch(const TowerPrefillItem* items_all, int n_all, std::string& err) {
    if (!items_all || n_all < 1) {
        err = "tower_cuda: bad prefill batch";
        return false;
    }
    TowerCuda* first = items_all[0].tower;
    if (!first || !first->ready_ || !first->impl_ || !first->shared_ || !first->shared_->w) {
        err = "tower_cuda: prefill batch needs the device tower";
        return false;
    }
    Shared& sh = *first->shared_;
    const TowerWeights& w = *sh.w;
    const AudioGeometry& g = w.geo;
    if (g.codebook_layers > 16 || (int) w.shared.size() + (int) w.residual.size() > 16) {
        err = "tower_cuda: too many tower layers";
        return false;
    }
    if (!sh.batch) {
        auto bc = std::make_unique<BatchCtx>();
        if (!bc->init(sh.D, sh.I, sh.V, sh.q_w, sh.qkv_w, err)) return false;
        sh.batch = std::move(bc);
    }
    BatchCtx& bc = *sh.batch;
    Impl& I0 = *first->impl_;
    const cudaStream_t st = bc.stream;
    for (int off = 0; off < n_all; off += kMaxBatch) {
        const int n = std::min(kMaxBatch, n_all - off);
        const TowerPrefillItem* items = items_all + off;
        int max_cap = 0;
        for (int i = 0; i < n; ++i) {
            const TowerPrefillItem& it = items[i];
            TowerCuda* t = it.tower;
            if (!t || t->shared_ != first->shared_ || !t->ready_ || !t->impl_ || !it.hidden_d || !it.prev || !it.next) {
                err = "tower_cuda: prefill item outside the loaded weights";
                return false;
            }
            if ((int) it.next->ids.size() != 1 + g.num_codebooks) {
                err = "tower_cuda: bad frame width";
                return false;
            }
            Impl& I = *t->impl_;
            if (!I.d_cache || it.position < 0 || it.position >= I.cap) {
                err = "tower_cuda: position out of range";
                return false;
            }
            max_cap = std::max(max_cap, I.cap);
            StepDyn& d = bc.pdyn_h[i];
            std::memset(&d, 0, sizeof(d));
            const float* hid = it.hidden_d;
            if (!is_device_ptr(hid)) {
                hid = bc.hidden_src + (size_t) i * (size_t) sh.D;
                TCK(cudaMemcpyAsync(bc.hidden_src + (size_t) i * (size_t) sh.D, it.hidden_d,
                                    (size_t) sh.D * sizeof(float), cudaMemcpyHostToDevice, st));
            }
            d.hidden_src = hid;
            d.position = it.position;
            const Frame& next = *it.next;
            const Frame& prev = *it.prev;
            d.semantic = (next.ids[0] >= g.semantic_start_token && next.ids[0] <= g.semantic_end_token) ? 1 : 0;
            if ((int) prev.ids.size() == 1 + g.num_codebooks && prev.ids[0] >= g.semantic_start_token &&
                prev.ids[0] <= g.semantic_end_token) {
                for (int k = 1 + g.vq_backbone_codebooks; k < g.num_codebooks && d.rows_n < 32; ++k) {
                    const int64_t code = std::clamp(prev.ids[(size_t) (1 + k)], (int64_t) 0, (int64_t) sh.V - 1);
                    d.row_idx[d.rows_n++] = (int32_t) ((int64_t) k * sh.V + code);
                }
            }
            const int c0 = (int) std::clamp(next.ids[1], (int64_t) 0, (int64_t) sh.V - 1);
            for (size_t i2 = 0; i2 < w.shared.size(); ++i2) d.code[i2] = c0;
            for (int j = 0; j < g.codebook_layers; ++j)
                d.code[w.shared.size() + (size_t) j] =
                    (int) std::clamp(next.ids[(size_t) (1 + j)], (int64_t) 0, (int64_t) sh.V - 1);
            d.cache_base = I.d_cache;
            d.cap = I.cap;
        }
        auto launch = [&]() -> bool {
            TCK(cudaMemcpyAsync(bc.pdyn, bc.pdyn_h, (size_t) n * sizeof(StepDyn), cudaMemcpyHostToDevice, st));
            k_copy_in<<<n, 256, 0, st>>>(bc.pdyn, bc.hidden_in, sh.D);
            k_unseen_rows<<<n, 256, 0, st>>>(sh.dev(w.codebook_embeddings), bc.pdyn, sh.D, bc.unseen);
            Impl::LayerIO io{};
            io.n_tok = n;
            io.d_dyn = bc.pdyn;
            io.smem_cap = max_cap;
            io.hidden_in = bc.hidden_in;
            io.hidden_out = bc.state_a;
            io.unseen = bc.unseen;
            io.cat = bc.cat;
            io.mixed = bc.mixed;
            io.xn = bc.xn;
            io.qkv = bc.qkv;
            io.attn = bc.attn;
            io.attn_in = bc.attn_in;
            io.h = bc.h;
            io.fn = bc.fn;
            io.g = bc.g;
            io.u = bc.u;
            io.gu = bc.gu;
            io.mid = bc.mid;
            int li = 0;
            for (size_t i = 0; i < w.shared.size(); ++i, ++li) {
                if (!I0.run_layer(w, w.shared[i], li, io, i == 0 ? 1 : 0, nullptr, 0, 0, st, err)) return false;
                std::swap(io.hidden_in, io.hidden_out);
            }
            for (int j = 0; j < g.codebook_layers; ++j, ++li) {
                if (!I0.run_layer(w, w.residual[(size_t) j], li, io, 0, nullptr, 0, 0, st, err)) return false;
                std::swap(io.hidden_in, io.hidden_out);
            }
            TCK(cudaGetLastError());
            return true;
        };
        if (!bc.graph_off) {
            if (bc.pgexec[n] && bc.pgexec_cap[n] < max_cap) {
                cudaGraphExecDestroy(bc.pgexec[n]);
                bc.pgexec[n] = nullptr;
                bc.pgexec_cap[n] = 0;
            }
            if (!bc.pgexec[n]) {
                const cudaError_t be = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (be != cudaSuccess) {
                    bc.graph_off = true;
                    (void) cudaGetLastError();
                    basalt::log::warn("basalt fishdrama3", "tower prefill graph begin failed (%s); direct launches", cudaGetErrorString(be));
                } else {
                    const bool okf = launch();
                    cudaGraph_t graph = nullptr;
                    const cudaError_t ee = cudaStreamEndCapture(st, &graph);
                    if (!okf || ee != cudaSuccess || !graph) {
                        if (graph) cudaGraphDestroy(graph);
                        bc.graph_off = true;
                        const cudaError_t ce = cudaPeekAtLastError();
                        basalt::log::warn("basalt fishdrama3", "tower prefill graph capture failed (%s); direct launches", cudaGetErrorString(ee != cudaSuccess ? ee : ce));
                        (void) cudaGetLastError();
                        if (!okf) return false;
                    } else {
                        const cudaError_t ie = cudaGraphInstantiate(&bc.pgexec[n], graph, 0);
                        (void) cudaGraphDestroy(graph);
                        if (ie != cudaSuccess || !bc.pgexec[n]) {
                            bc.pgexec[n] = nullptr;
                            bc.graph_off = true;
                            basalt::log::warn("basalt fishdrama3", "tower prefill graph instantiate failed (%s); direct launches", cudaGetErrorString(ie));
                            (void) cudaGetLastError();
                        } else {
                            bc.pgexec_cap[n] = max_cap;
                        }
                    }
                }
            }
        }
        if (bc.pgexec[n]) TCK(cudaGraphLaunch(bc.pgexec[n], st));
        else if (!launch()) return false;
        if (off + n < n_all) TCK(cudaStreamSynchronize(st));   // next chunk overwrites pdyn_h
    }
    return true;
}

bool TowerCuda::mix_backbone(const float* text_d, const int64_t* ids, float* out_d, std::string& err) {
    if (!ready_ || !impl_ || !text_d || !ids || !out_d) {
        err = "tower_cuda: mix_backbone needs the device tower";
        return false;
    }
    const AudioGeometry& g = geo_;
    Impl& I = *impl_;
    RowList rows;
    const bool semantic = ids[0] >= g.semantic_start_token && ids[0] <= g.semantic_end_token;
    if (semantic && g.vq_backbone_codebooks > 0) {
        for (int c = 1; c < 1 + g.vq_backbone_codebooks && rows.n < 32; ++c) {
            const int64_t code = std::clamp(ids[1 + c], (int64_t) 0, (int64_t) I.s->V - 1);
            rows.row[rows.n++] = (int32_t) ((int64_t) c * I.s->V + code);
        }
    }
    const float scale = rows.n > 0 ? 1.0f / std::sqrt((float) (1 + rows.n)) : 1.0f;
    const uint16_t* table = rows.n > 0 ? I.dev(w_->codebook_embeddings) : nullptr;
    k_mix_backbone<<<1, 256, 0, I.stream>>>(text_d, table, rows, I.s->D, scale, out_d);
    TCK(cudaGetLastError());
    TCK(cudaStreamSynchronize(I.stream));
    return true;
}
