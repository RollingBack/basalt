
// Speak timing: accumulate per-phase ms, print every 40 rounds to the engine log.
constexpr int kPrefillSlice = 8;   // prompt rows prefilled per slot per round: keeps the load even across rounds
struct SpeakSpeed { double tower = 0, mix = 0, back = 0, head = 0, flush = 0, prefill = 0, dac = 0, gap = 0; long rounds = 0, frames = 0;
                    std::chrono::steady_clock::time_point last_exit{}; };
SpeakSpeed g_speed;
struct RoundStamp { ~RoundStamp() { g_speed.last_exit = std::chrono::steady_clock::now(); } };
struct AddMs {
    double* acc;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    explicit AddMs(double* a) : acc(a) {}
    ~AddMs() { *acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
};

bool is_semantic(const AudioGeometry& g, int64_t tok) {
    return tok >= g.semantic_start_token && tok <= g.semantic_end_token;
}

// Same mix as voice.cpp: token embedding, plus the extra backbone codebooks for a semantic frame, scaled.
void mix_backbone_emb(const AudioGeometry& g, const TowerWeights& tw, const float* text_emb, const int64_t* ids,
                      float* out) {
    const int D = g.dim;
    const int count = g.vq_backbone_codebooks;
    std::memcpy(out, text_emb, (size_t) D * sizeof(float));
    if (!is_semantic(g, ids[0]) || count < 1) return;
    const int V = g.codebook_vocab;
    const uint16_t* table = tw.codebook_embeddings.data;
    std::vector<float> extra((size_t) D, 0.f);
    for (int c = 1; c < 1 + count; ++c) {
        const int64_t code = std::clamp<int64_t>(ids[1 + c], 0, (int64_t) V - 1);
        const int64_t row = (int64_t) c * V + code;
        const uint16_t* e = table + row * D;
        for (int i = 0; i < D; ++i) extra[(size_t) i] += kernels::f32_from_bf16(e[i]);
    }
    const float scale = 1.0f / std::sqrt((float) (1 + count));
    for (int i = 0; i < D; ++i) out[i] = (text_emb[i] + extra[(size_t) i]) * scale;
}

struct SpeakSlot {
    std::unique_ptr<TowerCuda> tower;
    std::unique_ptr<DacCuda> dac;

    bool active = false;
    bool done = false;
    bool stop_flag = false;
    std::string finish;
    std::string error;

    // Request configuration copied at begin.
    model::ModelAdapter::SpeakRequest cfg;
    model::ModelAdapter::SpeakEncode encode;
    SamplingParams sampling;
    int64_t n_vocab = 0;
    int n_embd = 0;
    int max_context = 0;
    int max_new = 256;
    int first_every = 0;
    int steady_every = 0;
    bool any_length = false;

    // Reference clone.
    std::vector<int32_t> ref_codes;
    int ref_T = 0;
    bool has_ref = false;
    std::string ref_transcript;

    // Chunking and history.
    std::vector<std::string> chunks;
    size_t chunk_idx = 0;
    Drama3History history;
    int frames_total = 0;

    // Current chunk.
    std::vector<int64_t> prompt_frames;   // [rows * cols]
    int rows = 0, cols = 0, budget = 0;
    int prefill_row = 0;
    int step = 0;
    Frame prev;
    std::vector<Frame> frames;
    std::vector<int64_t> hist_main;
    int emitted_frames = 0;
    int next_emit = 0;
    int emit_stride = 0;

    enum class Phase { Decode, Sample } phase = Phase::Decode;
    bool gen_decode = false;
    int64_t decode_pos = 0;
    std::vector<float> emb, last_logits, last_hidden;
    std::vector<float> win_emb, win_hid;
    std::vector<int32_t> win_tok;
    int win_T = 0;
    float* d_text = nullptr;
    float* d_emb = nullptr;
    int d_rows = 0;

    ~SpeakSlot() {
        if (d_text) cudaFree(d_text);
        if (d_emb) cudaFree(d_emb);
    }
};

bool ensure_device_rows(SpeakSlot& s, int rows, std::string& err) {
    if (!s.tower || !s.tower->ok()) return true;
    if (s.d_rows >= rows && s.d_text && s.d_emb) return true;
    if (s.d_text) cudaFree(s.d_text);
    if (s.d_emb) cudaFree(s.d_emb);
    s.d_text = s.d_emb = nullptr;
    s.d_rows = 0;
    const size_t bytes = (size_t) rows * (size_t) s.n_embd * sizeof(float);
    if (cudaMalloc((void**) &s.d_text, bytes) != cudaSuccess || cudaMalloc((void**) &s.d_emb, bytes) != cudaSuccess) {
        err = "speak: out of device memory for embeddings";
        return false;
    }
    s.d_rows = rows;
    return true;
}

Frame prompt_frame(const SpeakSlot& s, int row) {
    Frame f;
    f.ids.resize((size_t) s.cols);
    for (int c = 0; c < s.cols; ++c) f.ids[(size_t) c] = s.prompt_frames[(size_t) row * (size_t) s.cols + (size_t) c];
    return f;
}

bool compute_embedding(SpeakSlot& s, model::ModelSession& sess, const AudioGeometry& g, const TowerWeights& tw,
                       const int64_t* ids, std::string& err) {
    const int32_t tok = (int32_t) ids[0];
    std::vector<float> text_emb((size_t) s.n_embd);
    if (model::Result e = sess.embed_tokens(&tok, 1, text_emb.data()); !e.ok()) {
        err = e.message;
        return false;
    }
    mix_backbone_emb(g, tw, text_emb.data(), ids, s.emb.data());
    return true;
}

bool speak_logits(model::ModelSession& sess, const AudioGeometry& g, const float* hidden, float* logits, int64_t n_vocab,
                  std::string& err) {
    const int row0 = (int) g.eos_token;
    const int nrows = (int) (g.semantic_end_token - g.eos_token + 1);
    if (row0 < 0 || nrows < 1 || (int64_t) row0 + nrows > n_vocab) {
        err = "speak: semantic head span is outside the vocabulary";
        return false;
    }
    std::vector<float> span((size_t) nrows);
    if (model::Result r = sess.head_span(hidden, row0, nrows, span.data()); !r.ok()) {
        err = r.message;
        return false;
    }
    std::fill(logits, logits + n_vocab, -std::numeric_limits<float>::infinity());
    std::memcpy(logits + row0, span.data(), (size_t) nrows * sizeof(float));
    return true;
}

bool fill_prompt_window(SpeakSlot& s, model::ModelSession& sess, const AudioGeometry& g, const TowerWeights& tw, int row0,
                        int T, std::string& err) {
    s.win_T = T;
    s.win_tok.resize((size_t) T);
    s.win_emb.resize((size_t) T * (size_t) s.n_embd);
    s.win_hid.resize((size_t) T * (size_t) s.n_embd);
    std::vector<float> text((size_t) T * (size_t) s.n_embd);
    for (int t = 0; t < T; ++t)
        s.win_tok[(size_t) t] = (int32_t) s.prompt_frames[(size_t) (row0 + t) * (size_t) s.cols];
    if (s.tower && s.tower->ok()) {
        if (!ensure_device_rows(s, kernels::kDecMaxT, err)) return false;
        if (model::Result e = sess.embed_tokens_device(s.win_tok.data(), T, s.d_text); !e.ok()) {
            err = e.message;
            return false;
        }
        for (int t = 0; t < T; ++t) {
            if (!s.tower->mix_backbone(s.d_text + (size_t) t * (size_t) s.n_embd,
                                       &s.prompt_frames[(size_t) (row0 + t) * (size_t) s.cols],
                                       s.d_emb + (size_t) t * (size_t) s.n_embd, err))
                return false;
        }
        return true;
    }
    if (model::Result e = sess.embed_tokens(s.win_tok.data(), T, text.data()); !e.ok()) {
        err = e.message;
        return false;
    }
    for (int t = 0; t < T; ++t)
        mix_backbone_emb(g, tw, text.data() + (size_t) t * (size_t) s.n_embd,
                         &s.prompt_frames[(size_t) (row0 + t) * (size_t) s.cols],
                         s.win_emb.data() + (size_t) t * (size_t) s.n_embd);
    return true;
}

// Push frames [from, from+n) of the current chunk's codes; codebook-major [num_codebooks][n].
void fill_codes(const SpeakSlot& s, const AudioGeometry& g, int from, int n, std::vector<int32_t>& codes) {
    codes.resize((size_t) g.num_codebooks * (size_t) n);
    for (int t = 0; t < n; ++t)
        for (int c = 0; c < g.num_codebooks; ++c)
            codes[(size_t) c * (size_t) n + (size_t) t] = (int32_t) s.frames[(size_t) (from + t)].ids[(size_t) (1 + c)];
}

bool deliver_pcm(int slot_idx, const model::ModelAdapter::SpeakSlotEmit& emit, const std::vector<float>& pcm, bool& aborted,
                 std::string& err) {
    if (pcm.empty()) return true;
    if (!emit(slot_idx, pcm.data(), (int) pcm.size())) {
        aborted = true;
        (void) err;
    }
    return true;
}

bool poll_and_deliver(SpeakSlot& s, int slot_idx, const model::ModelAdapter::SpeakSlotEmit& emit, bool wait, bool& aborted,
                      std::string& err) {
    if (!s.dac->ok()) return true;
    std::vector<float> pcm;
    if (!s.dac->poll_pcm(pcm, wait, err)) return false;
    return deliver_pcm(slot_idx, emit, pcm, aborted, err);
}

bool enqueue_async(SpeakSlot& s, const AudioGeometry& g, int from, int n, std::string& err) {
    std::vector<int32_t> codes;
    fill_codes(s, g, from, n, codes);
    return s.dac->push_frames_async(codes.data(), g.num_codebooks, n, err);
}

bool push_sync(SpeakSlot& s, const AudioGeometry& g, int from, int n, int slot_idx,
               const model::ModelAdapter::SpeakSlotEmit& emit, bool& aborted, std::string& err) {
    std::vector<int32_t> codes;
    fill_codes(s, g, from, n, codes);
    std::vector<float> pcm;
    if (!s.dac->push_frames(codes.data(), g.num_codebooks, n, pcm, err)) return false;
    return deliver_pcm(slot_idx, emit, pcm, aborted, err);
}

// Flush every generated frame not yet sent to DAC. `async` is the streaming DAC path used by voice.cpp.
bool flush_chunk(SpeakSlot& s, const AudioGeometry& g, int slot_idx, const model::ModelAdapter::SpeakSlotEmit& emit,
                 bool async, bool& aborted, std::string& err) {
    if (async) {
        if (!poll_and_deliver(s, slot_idx, emit, true, aborted, err)) return false;
        const int left = (int) s.frames.size() - s.emitted_frames;
        if (left > 0) {
            if (!enqueue_async(s, g, s.emitted_frames, left, err)) return false;
            s.emitted_frames = (int) s.frames.size();
            if (!poll_and_deliver(s, slot_idx, emit, true, aborted, err)) return false;
        }
        return true;
    }
    constexpr int kMaxPush = 8;
    while ((int) s.frames.size() > s.emitted_frames) {
        const int n = std::min(kMaxPush, (int) s.frames.size() - s.emitted_frames);
        if (!push_sync(s, g, s.emitted_frames, n, slot_idx, emit, aborted, err)) return false;
        s.emitted_frames += n;
        if (aborted) return true;
    }
    return true;
}

bool start_chunk(SpeakSlot& s, model::ModelSession& sess, const AudioGeometry& g, const TowerWeights& tw,
                 std::string& err) {
    if (s.chunk_idx >= s.chunks.size()) {
        err = "speak: no chunk";
        return false;
    }
    PromptRef pref;
    pref.transcript = s.ref_transcript;
    pref.codes = s.ref_codes.empty() ? nullptr : s.ref_codes.data();
    pref.T = s.ref_T;
    const auto candidates = s.history.candidates();
    std::vector<int64_t> frames;
    int rows = 0, cols = 0;
    bool accepted = false;
    std::string last_err;
    for (const auto& cand : candidates) {
        PromptRequest preq;
        preq.text = s.chunks[s.chunk_idx];
        preq.refs = s.has_ref ? &pref : nullptr;
        preq.n_refs = s.has_ref ? 1 : 0;
        preq.history = cand.empty() ? nullptr : cand.data();
        preq.n_history = (int) cand.size();
        std::vector<int64_t> fr;
        int rr = 0, cc = 0;
        std::string e;
        if (!build_voice_frames(g, preq, s.encode, fr, rr, cc, e)) {
            if (e.rfind("prompt has ", 0) == 0) {
                last_err = e;
                continue;   // too long with this much history: try less
            }
            err = e;
            return false;
        }
        if (s.max_context > 0 && (int64_t) rr + 1 > s.max_context) {
            last_err = "prompt has " + std::to_string(rr) + " rows; context is " + std::to_string(s.max_context);
            continue;
        }
        frames = std::move(fr);
        rows = rr;
        cols = cc;
        accepted = true;
        break;
    }
    if (!accepted) {
        err = last_err.empty() ? "speak: prompt does not fit the context" : last_err;
        return false;
    }
    int budget = s.max_new;
    if (s.max_context > 0) {
        const int limit = s.max_context - rows;
        if (limit < 1) {
            err = "speak: prompt rows + max_frames exceed context";
            return false;
        }
        budget = std::min(budget, limit);
    }
    if (budget < 1) {
        err = "speak: max_frames leaves no room after the prompt";
        return false;
    }
    if (!s.tower->begin(rows + budget + 8, err)) return false;
    s.prompt_frames = std::move(frames);
    s.rows = rows;
    s.cols = cols;
    basalt::log::info("basalt fishdrama3", "speak chunk=%d rows=%d cols=%d", (int) s.chunk_idx, rows, cols);
    s.budget = budget;
    s.prefill_row = 0;
    s.step = 0;
    s.frames.clear();
    s.emitted_frames = 0;
    s.next_emit = s.first_every;
    s.emit_stride = s.first_every;
    s.hist_main.clear();
    for (int i = 0; i < rows; ++i) s.hist_main.push_back(s.prompt_frames[(size_t) i * (size_t) cols]);
    s.last_logits.assign((size_t) s.n_vocab, 0.f);
    s.last_hidden.assign((size_t) s.n_embd, 0.f);
    s.emb.assign((size_t) s.n_embd, 0.f);
    s.decode_pos = 0;
    s.gen_decode = false;
    s.phase = SpeakSlot::Phase::Decode;
    s.win_T = 0;
    return true;
}
