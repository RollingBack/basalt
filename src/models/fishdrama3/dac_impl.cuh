using dac_detail::DevBuf;
using dac_detail::Hist;
using dac_detail::WsPool;
using dac_detail::dac_s;
using dac_detail::dac_memcpy;
using dac_detail::dac_memset;
using dac_detail::grid;
using dac_detail::gemm_f32;
using dac_detail::conv1d_causal_gpu;
using dac_detail::conv_transpose_gpu;
using dac_detail::conv1d_stream;
using dac_detail::conv_transpose_stream;
using dac_detail::run_post_gpu;
using dac_detail::run_post_stream;
using dac_detail::kPostDim;
using dac_detail::kPostWindow;
using dac_detail::k_snake;
using dac_detail::k_gelu;
using dac_detail::k_tanh;
using dac_detail::k_cf_to_bt;
using dac_detail::k_bt_to_cf;
using dac_detail::k_add_bias_rows;
using dac_detail::k_mul_gamma_bt;
using dac_detail::k_residual_cf_bt;
using dac_detail::k_add_codebooks_folded;
using dac_detail::k_residual_trim;
using dac_detail::k_layer_norm;

struct DacCuda::Shared {
    DacCpu cpu_;
    float* d_w_ = nullptr;
    size_t w_n_ = 0;
    float* d_cb_table_ = nullptr;   // folded quantizer tables [semantic + residual codebooks][latent_dim]
    int cb_rows_ = 0;
    ~Shared() {
        if (d_w_) cudaFree(d_w_);
        if (d_cb_table_) cudaFree(d_cb_table_);
    }
};

struct DacCuda::Stream {
    int position = 0;
    int cache_start = 0;
    std::vector<dac_detail::DevBuf> keys, values;
    std::vector<int> cache_len;
    dac_detail::Hist up_tr[2], up_dw[2];
    dac_detail::Hist dec0;
    dac_detail::Hist dec_tr[4];
    dac_detail::Hist dec_ru[4][3];
    dac_detail::Hist dec_final;
    std::vector<int32_t> cpu_codes;
    int cpu_books = 0;
    dac_detail::WsPool pool;
    int32_t* d_codes = nullptr;
    size_t codes_cap = 0;
    float* pcm_pin = nullptr;
    size_t pcm_cap = 0;
    size_t pcm_n = 0;
    cudaEvent_t done = nullptr;
    bool inflight = false;
    ~Stream() {
        if (done) cudaEventDestroy(done);
        if (d_codes) cudaFree(d_codes);
        if (pcm_pin) cudaFreeHost(pcm_pin);
        pool.release();
    }
};

DacCuda::DacCuda() = default;
DacCuda::~DacCuda() {
    st_.reset();
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    blas_ = nullptr;
    if (stream_) cudaStreamDestroy((cudaStream_t) stream_);
    stream_ = nullptr;
}

bool DacCuda::encode_wav(const float* pcm, int n_samples, std::vector<int32_t>& codes, int& T, std::string& err) const {
    if (!shared_) { err = "dac: not loaded"; return false; }
    return shared_->cpu_.encode_wav(pcm, n_samples, codes, T, err);
}
int DacCuda::sample_rate() const { return shared_ ? shared_->cpu_.sample_rate() : 44100; }
int DacCuda::frame_samples() const { return shared_ ? shared_->cpu_.frame_samples() : 2048; }
bool DacCuda::has_encoder() const { return shared_ && shared_->cpu_.has_encoder(); }

std::unique_ptr<DacCuda> DacCuda::clone() const {
    if (!shared_) return nullptr;
    auto out = std::make_unique<DacCuda>();
    out->shared_ = shared_;
    out->ready_ = ready_;
    return out;
}

bool DacCuda::ensure_blas(std::string& err) const {
    if (blas_ && stream_) return true;
    if (!stream_) {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "dac_cuda: cannot create stream";
            return false;
        }
        stream_ = s;
    }
    if (!blas_) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "dac_cuda: cannot create cublas handle";
            return false;
        }
        blas_ = h;
    }
    if (cublasSetStream((cublasHandle_t) blas_, (cudaStream_t) stream_) != CUBLAS_STATUS_SUCCESS) {
        err = "dac_cuda: cublasSetStream failed";
        return false;
    }
    return true;
}

bool DacCuda::load(const AudioPack& pack, std::string& err) {
    ready_ = false;
    st_.reset();
    shared_ = std::make_shared<Shared>();
    if (!shared_->cpu_.load(pack, err)) {
        shared_.reset();
        return false;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        // Host-only fallback still usable.
        return true;
    }
    if (!ensure_blas(err)) {
        shared_.reset();
        return false;
    }
    shared_->w_n_ = shared_->cpu_.folded_.size();
    CK(cudaMalloc(&shared_->d_w_, shared_->w_n_ * sizeof(float)));
    CK(dac_memcpy(shared_->d_w_, shared_->cpu_.folded_.data(), shared_->w_n_ * sizeof(float), cudaMemcpyHostToDevice));
    // Fold each codebook's decode + out_proj into one [vocab, latent_dim] table: the quantizer decode becomes
    // one lookup/sum kernel instead of 10 dot-product launches with atomics (vLLM-Omni does the same as an
    // embedding_bag table).
    const int sem = shared_->cpu_.semantic_size_, res = shared_->cpu_.residual_size_, nr = shared_->cpu_.n_residual_;
    const int cd = shared_->cpu_.codebook_dim_, ld = shared_->cpu_.latent_dim_;
    shared_->cb_rows_ = sem + nr * res;
    std::vector<float> table((size_t) shared_->cb_rows_ * (size_t) ld);
    const float* fold = shared_->cpu_.folded_.data();
    auto fill = [&](const DacCpu::Tensor& cb, const DacCpu::Tensor& ow, const DacCpu::Tensor& ob, int vocab, int base) {
        for (int id = 0; id < vocab; ++id) {
            const float* row = fold + cb.off + (size_t) id * (size_t) cd;
            float* out = table.data() + (size_t) (base + id) * (size_t) ld;
            for (int o = 0; o < ld; ++o) {
                double acc = (double) fold[ob.off + (size_t) o];
                const float* wr = fold + ow.off + (size_t) o * (size_t) cd;
                for (int d = 0; d < cd; ++d) acc += (double) wr[d] * (double) row[d];
                out[o] = (float) acc;
            }
        }
    };
    fill(shared_->cpu_.sem_codebook_, shared_->cpu_.sem_out_w_, shared_->cpu_.sem_out_b_, sem, 0);
    for (int i = 0; i < nr; ++i)
        fill(shared_->cpu_.res_codebook_[(size_t) i], shared_->cpu_.res_out_w_[(size_t) i], shared_->cpu_.res_out_b_[(size_t) i], res, sem + i * res);
    CK(cudaMalloc(&shared_->d_cb_table_, table.size() * sizeof(float)));
    CK(dac_memcpy(shared_->d_cb_table_, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice));
    ready_ = true;
    return true;
}

bool DacCuda::from_indices(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav,
                           std::string& err) const {
    if (ready_) return from_indices_gpu(codes, num_codebooks, T, wav, err);
    return shared_->cpu_.from_indices(codes, num_codebooks, T, wav, err);
}

bool DacCuda::decode_prefix(const int32_t* codes, int num_codebooks, int T, int t0, std::vector<float>& wav_tail,
                            std::string& err) const {
    std::vector<float> wav;
    if (!from_indices(codes, num_codebooks, T, wav, err)) return false;
    const int fs = frame_samples();
    const size_t skip = (size_t) std::max(0, t0) * (size_t) fs;
    if (skip >= wav.size()) {
        wav_tail.clear();
        return true;
    }
    wav_tail.assign(wav.begin() + (std::ptrdiff_t) skip, wav.end());
    return true;
}

bool DacCuda::from_indices_gpu(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav,
                               std::string& err) const {
    if (num_codebooks != 1 + shared_->cpu_.n_residual_ || T < 1) {
        err = "dac: codes shape";
        return false;
    }
    if (!ensure_blas(err)) return false;
    struct TlsGuard {
        ~TlsGuard() { dac_detail::tls_dac_stream = nullptr; }
    } tls_guard;
    dac_detail::tls_dac_stream = (cudaStream_t) stream_;
    auto blas = (cublasHandle_t) blas_;
    const float* dw = shared_->d_w_;
    const DacCpu& c = shared_->cpu_;

    int32_t* d_codes = nullptr;
    CK(cudaMalloc(&d_codes, (size_t) num_codebooks * T * sizeof(int32_t)));
    CK(dac_memcpy(d_codes, codes, (size_t) num_codebooks * T * sizeof(int32_t), cudaMemcpyHostToDevice));

    DevBuf z;
    if (!z.alloc((size_t) c.latent_dim_ * T, err)) {
        cudaFree(d_codes);
        return false;
    }
    basalt::core::progress_at("speak dac", T);
    basalt::core::progress_beat();

    dim3 cb_grd(c.latent_dim_, grid(T, 256));
    k_add_codebooks_folded<<<cb_grd, 256, 0, dac_s()>>>(shared_->d_cb_table_, d_codes, z.p, T, c.latent_dim_, c.semantic_size_,
                                             c.residual_size_, c.n_residual_, c.semantic_size_);
    CK(cudaGetLastError());
    cudaFree(d_codes);

    DevBuf x;
    if (!x.alloc((size_t) T * kPostDim, err)) return false;
    k_cf_to_bt<<<grid(c.latent_dim_ * T), 256, 0, dac_s()>>>(z.p, x.p, c.latent_dim_, T);
    if (!run_post_gpu(blas, dw, c.post_, c.post_norm_, x, T, kPostWindow, err)) return false;
    if (!z.alloc((size_t) c.latent_dim_ * T, err)) return false;
    k_bt_to_cf<<<grid(c.latent_dim_ * T), 256, 0, dac_s()>>>(x.p, z.p, c.latent_dim_, T);

    int cur_T = T;
    DevBuf cur;
    cur.p = z.p;
    cur.n = z.n;
    z.p = nullptr;
    z.n = 0;

    for (int s = 0; s < 2; ++s) {
        const auto& U = c.up_[(size_t) s];
        DevBuf up;
        if (!conv_transpose_gpu(dw + U.t_w.off, dw + U.t_b.off, cur.p, kPostDim, kPostDim, cur_T, 2, 2, up, err))
            return false;
        cur_T = (int) (up.n / (size_t) kPostDim);
        DevBuf dwc;
        if (!conv1d_causal_gpu(blas, dw + U.dw_w.off, dw + U.dw_b.off, up.p, kPostDim, kPostDim, cur_T, 7, 1, 1, kPostDim,
                               dwc, err))
            return false;
        const int Tw = (int) (dwc.n / (size_t) kPostDim);
        DevBuf seq, normed, h;
        if (!seq.alloc((size_t) Tw * kPostDim, err)) return false;
        k_cf_to_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(dwc.p, seq.p, kPostDim, Tw);
        if (!normed.alloc((size_t) Tw * kPostDim, err)) return false;
        k_layer_norm<<<Tw, 256, 0, dac_s()>>>(seq.p, dw + U.norm_w.off, dw + U.norm_b.off, normed.p, Tw, kPostDim);
        if (!h.alloc((size_t) Tw * (kPostDim * 4), err)) return false;
        if (!gemm_f32(blas, normed.p, dw + U.pw1_w.off, h.p, Tw, kPostDim * 4, kPostDim, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim * 4), 256, 0, dac_s()>>>(h.p, dw + U.pw1_b.off, Tw, kPostDim * 4);
        k_gelu<<<grid((int) h.n), 256, 0, dac_s()>>>(h.p, (int) h.n);
        if (!gemm_f32(blas, h.p, dw + U.pw2_w.off, normed.p, Tw, kPostDim, kPostDim * 4, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.pw2_b.off, Tw, kPostDim);
        k_mul_gamma_bt<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.gamma.off, Tw, kPostDim);
        if (!cur.alloc((size_t) kPostDim * Tw, err)) return false;
        k_residual_cf_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(up.p, normed.p, cur.p, kPostDim, Tw);
        cur_T = Tw;
    }

    // decoder
    DevBuf d;
    {
        const auto& C0 = c.dec0_;
        int K = (int) C0.w.n2;
        if (!conv1d_causal_gpu(blas, dw + C0.w.off, dw + C0.b.off, cur.p, 1024, 1536, cur_T, K, 1, 1, 1, d, err))
            return false;
        cur_T = (int) (d.n / 1536u);
        cur.free();
        cur.p = d.p;
        cur.n = d.n;
        d.p = nullptr;
        d.n = 0;
    }

    int chin = 1536;
    const int rates[4] = {8, 8, 4, 2};
    for (int bi = 0; bi < 4; ++bi) {
        basalt::core::progress_at("speak dac", 100 + bi);
        basalt::core::progress_beat();
        const auto& B = c.dec_blocks_[bi];
        const int chout = chin / 2;
        DevBuf sn;
        if (!sn.alloc((size_t) chin * cur_T, err)) return false;
        k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + B.snake_alpha.off, sn.p, chin, cur_T);
        DevBuf up;
        if (!conv_transpose_gpu(dw + B.up.w.off, dw + B.up.b.off, sn.p, chin, chout, cur_T, 2 * rates[bi], rates[bi], up,
                                err))
            return false;
        cur_T = (int) (up.n / (size_t) chout);
        cur.free();
        cur.p = up.p;
        cur.n = up.n;
        up.p = nullptr;

        for (int r = 0; r < 3; ++r) {
            const auto& U = B.ru[r];
            DevBuf y;
            if (!y.alloc(cur.n, err)) return false;
            CK(dac_memcpy(y.p, cur.p, cur.n * sizeof(float), cudaMemcpyDeviceToDevice));
            if (!sn.alloc((size_t) chout * cur_T, err)) return false;
            k_snake<<<grid(chout * cur_T), 256, 0, dac_s()>>>(cur.p, dw + U.alpha0.off, sn.p, chout, cur_T);
            DevBuf c7;
            if (!conv1d_causal_gpu(blas, dw + U.conv7.w.off, dw + U.conv7.b.off, sn.p, chout, chout, cur_T, 7, 1,
                                   U.conv7.dilation, 1, c7, err))
                return false;
            const int T7 = (int) (c7.n / (size_t) chout);
            if (!sn.alloc((size_t) chout * T7, err)) return false;
            k_snake<<<grid(chout * T7), 256, 0, dac_s()>>>(c7.p, dw + U.alpha1.off, sn.p, chout, T7);
            DevBuf c1;
            if (!conv1d_causal_gpu(blas, dw + U.conv1.w.off, dw + U.conv1.b.off, sn.p, chout, chout, T7, 1, 1, 1, 1, c1,
                                   err))
                return false;
            const int T1 = (int) (c1.n / (size_t) chout);
            const int Tin = (int) (y.n / (size_t) chout);
            if (!cur.alloc((size_t) chout * T1, err)) return false;
            k_residual_trim<<<grid(chout * T1), 256, 0, dac_s()>>>(y.p, c1.p, cur.p, chout, Tin, T1);
            cur_T = T1;
        }
        chin = chout;
    }

    DevBuf snf, out1;
    if (!snf.alloc((size_t) chin * cur_T, err)) return false;
    k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + c.dec_final_alpha_.off, snf.p, chin, cur_T);
    if (!conv1d_causal_gpu(blas, dw + c.dec_final_.w.off, dw + c.dec_final_.b.off, snf.p, chin, 1, cur_T, 7, 1, 1, 1,
                           out1, err))
        return false;
    wav.resize(out1.n);
    DevBuf tanh_out;
    if (!tanh_out.alloc(out1.n, err)) return false;
    k_tanh<<<grid((int) out1.n), 256, 0, dac_s()>>>(out1.p, tanh_out.p, (int) out1.n);
    CK(dac_memcpy(wav.data(), tanh_out.p, out1.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize((cudaStream_t) stream_));
    return true;
}

int DacCuda::stream_position() const { return st_ ? st_->position : 0; }

bool DacCuda::begin_stream(std::string& err) {
    st_ = std::make_unique<Stream>();
    if (!ready_) return true;
    if (!ensure_blas(err)) return false;
    const size_t n_layers = shared_->cpu_.post_.size();
    st_->keys.resize(n_layers);
    st_->values.resize(n_layers);
    st_->cache_len.assign(n_layers, 0);
    st_->cache_start = 0;
    st_->position = 0;
    // First slab covers one 8-frame SPEAK push; a larger push grows overflow slabs.
    constexpr size_t kWs = 116566208;
    if (!st_->pool.ensure(kWs, err)) return false;
    if (cudaEventCreateWithFlags(&st_->done, cudaEventDisableTiming) != cudaSuccess) {
        err = "dac_cuda: cannot create event";
        return false;
    }
    return true;
}

bool DacCuda::poll_pcm(std::vector<float>& pcm, bool wait, std::string& err) {
    pcm.clear();
    if (!st_ || !st_->inflight) return true;
    if (!ready_ || !st_->done) return true;
    const cudaError_t q = wait ? cudaEventSynchronize(st_->done) : cudaEventQuery(st_->done);
    if (q == cudaErrorNotReady) return true;
    if (q != cudaSuccess) {
        err = std::string("dac poll: ") + cudaGetErrorString(q);
        return false;
    }
    pcm.assign(st_->pcm_pin, st_->pcm_pin + st_->pcm_n);
    st_->inflight = false;
    st_->pcm_n = 0;
    return true;
}

bool DacCuda::push_frames_async(const int32_t* codes, int num_codebooks, int n, std::string& err) {
    if (n < 1) return true;
    if (!st_) {
        err = "dac: begin_stream first";
        return false;
    }
    if (!ready_) {
        err = "dac: push_frames_async needs GPU path";
        return false;
    }
    std::vector<float> drain;
    if (st_->inflight && !poll_pcm(drain, true, err)) return false;
    std::vector<float> ignored;
    return push_frames_gpu(codes, num_codebooks, n, ignored, err);
}

bool DacCuda::push_frames(const int32_t* codes, int num_codebooks, int n, std::vector<float>& pcm, std::string& err) {
    pcm.clear();
    if (n < 1) return true;
    if (!st_) {
        err = "dac: begin_stream first";
        return false;
    }
    if (ready_) {
        if (!push_frames_async(codes, num_codebooks, n, err)) return false;
        return poll_pcm(pcm, true, err);
    }
    // Host fallback: accumulate codes and re-decode the full prefix, return only the new tail.
    if (num_codebooks != 1 + shared_->cpu_.n_residual_) {
        err = "dac: codes shape";
        return false;
    }
    st_->cpu_books = num_codebooks;
    const size_t old_T = (size_t) st_->position;
    std::vector<int32_t> next((size_t) num_codebooks * (old_T + (size_t) n));
    for (int c = 0; c < num_codebooks; ++c) {
        if (old_T > 0)
            std::memcpy(next.data() + (size_t) c * (old_T + (size_t) n),
                        st_->cpu_codes.data() + (size_t) c * old_T, old_T * sizeof(int32_t));
        std::memcpy(next.data() + (size_t) c * (old_T + (size_t) n) + old_T, codes + (size_t) c * n,
                    (size_t) n * sizeof(int32_t));
    }
    st_->cpu_codes.swap(next);
    std::vector<float> wav;
    if (!shared_->cpu_.from_indices(st_->cpu_codes.data(), num_codebooks, (int) old_T + n, wav, err)) return false;
    const size_t fs = (size_t) frame_samples();
    const size_t skip = old_T * fs;
    if (skip > wav.size()) {
        err = "dac: host stream length";
        return false;
    }
    pcm.assign(wav.begin() + (std::ptrdiff_t) skip, wav.end());
    st_->position += n;
    return true;
}

bool DacCuda::push_frames_gpu(const int32_t* codes, int num_codebooks, int n, std::vector<float>& pcm, std::string& err) {
    pcm.clear();
    if (num_codebooks != 1 + shared_->cpu_.n_residual_ || n < 1) {
        err = "dac: codes shape";
        return false;
    }
    if (!ensure_blas(err)) return false;
    Stream& S = *st_;
    S.pool.reset();
    struct TlsGuard {
        ~TlsGuard() {
            dac_detail::tls_pool = nullptr;
            dac_detail::tls_dac_stream = nullptr;
        }
    } tls_guard;
    dac_detail::tls_pool = &S.pool;
    dac_detail::tls_dac_stream = (cudaStream_t) stream_;
    auto blas = (cublasHandle_t) blas_;
    const float* dw = shared_->d_w_;
    const DacCpu& c = shared_->cpu_;
    const int pos0 = S.position;

    const size_t need_codes = (size_t) num_codebooks * (size_t) n;
    if (need_codes > S.codes_cap) {
        if (S.d_codes) cudaFree(S.d_codes);
        S.d_codes = nullptr;
        S.codes_cap = 0;
        CK(cudaMalloc(&S.d_codes, need_codes * sizeof(int32_t)));
        S.codes_cap = need_codes;
    }
    CK(dac_memcpy(S.d_codes, codes, need_codes * sizeof(int32_t), cudaMemcpyHostToDevice));

    DevBuf z;
    if (!z.alloc((size_t) c.latent_dim_ * n, err)) return false;
    dim3 cb_grd(c.latent_dim_, grid(n, 256));
    k_add_codebooks_folded<<<cb_grd, 256, 0, dac_s()>>>(shared_->d_cb_table_, S.d_codes, z.p, n, c.latent_dim_, c.semantic_size_,
                                             c.residual_size_, c.n_residual_, c.semantic_size_);
    CK(cudaGetLastError());

    DevBuf x;
    if (!x.alloc((size_t) n * kPostDim, err)) return false;
    k_cf_to_bt<<<grid(c.latent_dim_ * n), 256, 0, dac_s()>>>(z.p, x.p, c.latent_dim_, n);
    if (!run_post_stream(blas, dw, c.post_, c.post_norm_, x, n, pos0, kPostWindow, S.keys, S.values, S.cache_len,
                         S.cache_start, err))
        return false;
    if (!z.alloc((size_t) c.latent_dim_ * n, err)) return false;
    k_bt_to_cf<<<grid(c.latent_dim_ * n), 256, 0, dac_s()>>>(x.p, z.p, c.latent_dim_, n);

    int cur_T = n;
    DevBuf cur;
    cur.p = z.p;
    cur.n = z.n;
    cur.pooled = z.pooled;
    z.p = nullptr;
    z.n = 0;
    z.pooled = false;

    for (int s = 0; s < 2; ++s) {
        const auto& U = c.up_[(size_t) s];
        DevBuf up;
        if (!conv_transpose_stream(dw + U.t_w.off, dw + U.t_b.off, cur.p, kPostDim, kPostDim, cur_T, 2, 2, S.up_tr[s],
                                   up, err))
            return false;
        cur_T = (int) (up.n / (size_t) kPostDim);
        DevBuf dwc;
        if (!conv1d_stream(dw + U.dw_w.off, dw + U.dw_b.off, up.p, kPostDim, kPostDim, cur_T, 7, 1, kPostDim,
                           S.up_dw[s], dwc, err))
            return false;
        const int Tw = (int) (dwc.n / (size_t) kPostDim);
        DevBuf seq, normed, h;
        if (!seq.alloc((size_t) Tw * kPostDim, err)) return false;
        k_cf_to_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(dwc.p, seq.p, kPostDim, Tw);
        if (!normed.alloc((size_t) Tw * kPostDim, err)) return false;
        k_layer_norm<<<Tw, 256, 0, dac_s()>>>(seq.p, dw + U.norm_w.off, dw + U.norm_b.off, normed.p, Tw, kPostDim);
        if (!h.alloc((size_t) Tw * (kPostDim * 4), err)) return false;
        if (!gemm_f32(blas, normed.p, dw + U.pw1_w.off, h.p, Tw, kPostDim * 4, kPostDim, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim * 4), 256, 0, dac_s()>>>(h.p, dw + U.pw1_b.off, Tw, kPostDim * 4);
        k_gelu<<<grid((int) h.n), 256, 0, dac_s()>>>(h.p, (int) h.n);
        if (!gemm_f32(blas, h.p, dw + U.pw2_w.off, normed.p, Tw, kPostDim, kPostDim * 4, err)) return false;
        k_add_bias_rows<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.pw2_b.off, Tw, kPostDim);
        k_mul_gamma_bt<<<grid(Tw * kPostDim), 256, 0, dac_s()>>>(normed.p, dw + U.gamma.off, Tw, kPostDim);
        if (!cur.alloc((size_t) kPostDim * Tw, err)) return false;
        k_residual_cf_bt<<<grid(kPostDim * Tw), 256, 0, dac_s()>>>(up.p, normed.p, cur.p, kPostDim, Tw);
        cur_T = Tw;
    }

    DevBuf d;
    {
        const auto& C0 = c.dec0_;
        int K = (int) C0.w.n2;
        if (!conv1d_stream(dw + C0.w.off, dw + C0.b.off, cur.p, 1024, 1536, cur_T, K, 1, 1, S.dec0, d, err))
            return false;
        cur_T = (int) (d.n / 1536u);
        cur.free();
        cur.p = d.p;
        cur.n = d.n;
        cur.pooled = d.pooled;
        d.p = nullptr;
        d.n = 0;
        d.pooled = false;
    }

    int chin = 1536;
    const int rates[4] = {8, 8, 4, 2};
    for (int bi = 0; bi < 4; ++bi) {
        basalt::core::progress_at("speak dac", 100 + bi);
        basalt::core::progress_beat();
        const auto& B = c.dec_blocks_[bi];
        const int chout = chin / 2;
        DevBuf sn;
        if (!sn.alloc((size_t) chin * cur_T, err)) return false;
        k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + B.snake_alpha.off, sn.p, chin, cur_T);
        DevBuf up;
        if (!conv_transpose_stream(dw + B.up.w.off, dw + B.up.b.off, sn.p, chin, chout, cur_T, 2 * rates[bi], rates[bi],
                                   S.dec_tr[bi], up, err))
            return false;
        cur_T = (int) (up.n / (size_t) chout);
        cur.free();
        cur.p = up.p;
        cur.n = up.n;
        cur.pooled = up.pooled;
        up.p = nullptr;
        up.pooled = false;

        for (int r = 0; r < 3; ++r) {
            const auto& U = B.ru[r];
            DevBuf y;
            if (!y.alloc(cur.n, err)) return false;
            CK(dac_memcpy(y.p, cur.p, cur.n * sizeof(float), cudaMemcpyDeviceToDevice));
            if (!sn.alloc((size_t) chout * cur_T, err)) return false;
            k_snake<<<grid(chout * cur_T), 256, 0, dac_s()>>>(cur.p, dw + U.alpha0.off, sn.p, chout, cur_T);
            DevBuf c7;
            if (!conv1d_stream(dw + U.conv7.w.off, dw + U.conv7.b.off, sn.p, chout, chout, cur_T, 7, U.conv7.dilation, 1,
                               S.dec_ru[bi][r], c7, err))
                return false;
            const int T7 = (int) (c7.n / (size_t) chout);
            if (!sn.alloc((size_t) chout * T7, err)) return false;
            k_snake<<<grid(chout * T7), 256, 0, dac_s()>>>(c7.p, dw + U.alpha1.off, sn.p, chout, T7);
            DevBuf c1;
            // 1x1: no history
            Hist dummy;
            if (!conv1d_stream(dw + U.conv1.w.off, dw + U.conv1.b.off, sn.p, chout, chout, T7, 1, 1, 1, dummy, c1, err))
                return false;
            const int T1 = (int) (c1.n / (size_t) chout);
            const int Tin = (int) (y.n / (size_t) chout);
            if (!cur.alloc((size_t) chout * T1, err)) return false;
            k_residual_trim<<<grid(chout * T1), 256, 0, dac_s()>>>(y.p, c1.p, cur.p, chout, Tin, T1);
            cur_T = T1;
        }
        chin = chout;
    }

    DevBuf snf, out1;
    if (!snf.alloc((size_t) chin * cur_T, err)) return false;
    k_snake<<<grid(chin * cur_T), 256, 0, dac_s()>>>(cur.p, dw + c.dec_final_alpha_.off, snf.p, chin, cur_T);
    if (!conv1d_stream(dw + c.dec_final_.w.off, dw + c.dec_final_.b.off, snf.p, chin, 1, cur_T, 7, 1, 1, S.dec_final,
                       out1, err))
        return false;
    DevBuf tanh_out;
    if (!tanh_out.alloc(out1.n, err)) return false;
    k_tanh<<<grid((int) out1.n), 256, 0, dac_s()>>>(out1.p, tanh_out.p, (int) out1.n);
    if ((int) out1.n != n * frame_samples()) {
        err = "dac stream: expected " + std::to_string(n * frame_samples()) + " samples, got " +
              std::to_string(out1.n);
        return false;
    }
    if (out1.n > S.pcm_cap) {
        if (S.pcm_pin) cudaFreeHost(S.pcm_pin);
        S.pcm_pin = nullptr;
        S.pcm_cap = 0;
        CK(cudaHostAlloc(&S.pcm_pin, out1.n * sizeof(float), cudaHostAllocDefault));
        S.pcm_cap = out1.n;
    }
    CK(dac_memcpy(S.pcm_pin, tanh_out.p, out1.n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(S.done, (cudaStream_t) stream_));
    S.pcm_n = out1.n;
    S.inflight = true;
    S.position += n;
    return true;
}
