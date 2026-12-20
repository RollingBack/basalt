// Additional kernels that need declarations before Impl? They are inside Impl inline asm-free functions:


bool Runtime::Impl::load_all(const std::string& path, std::string& err) {
    if (!init(err)) return false;
    return load_pack(path, err);
}

static std::string lower_str(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static float host_bf(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool Runtime::Impl::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out,
                               const StopPoll& stop, std::string& err) {
    out = {};
    out.sample_rate = pack.sample_rate;
    const auto& g = pack;
    const int H = g.hidden, TH = g.text_hidden, FF = g.ff, NH = g.n_heads, NKV = g.n_kv, HD = g.head_dim;
    const int CV = g.codec_vocab, G = g.num_groups;
    const bool is_base = g.model_type == "base";
    std::vector<float> ref_pcm_buf;
    const float* ref_pcm = p.reference_pcm;
    int ref_samples = p.reference_samples;
    if (is_base) {
        if (!p.reference_pcm || p.reference_samples <= 0) {
            err = "qwen3tts: base voice-clone models require reference audio";
            return false;
        }
        if (p.reference_rate <= 0) {
            err = "qwen3tts: reference audio sample rate must be positive";
            return false;
        }
        if (p.reference_rate != 24000) {
            ref_pcm_buf = basalt::core::resample_audio(p.reference_pcm, p.reference_samples, p.reference_rate,
                                                       24000);
            if (ref_pcm_buf.empty()) {
                err = "qwen3tts: reference audio resampling failed";
                return false;
            }
            ref_pcm = ref_pcm_buf.data();
            ref_samples = (int) ref_pcm_buf.size();
        }
    }
    const core::Json* tc = g.config.get("talker_config");
    if (!tc) { err = "qwen3tts: missing talker_config"; return false; }

    auto lookup_int = [&](const char* field, const std::string& name, int& val) -> bool {
        const core::Json* m = tc->get(field);
        if (!m || !m->is_object()) return false;
        const core::Json* v = m->get(name);
        if (!v || !v->is_number()) return false;
        val = (int) v->i64();
        return true;
    };
    std::string speaker = lower_str(p.speaker);
    bool has_speaker = false;
    int speaker_id = 0;
    bool is_dialect = false;
    std::string dialect;
    if (g.model_type == "custom_voice") {
        if (speaker.empty()) speaker = "serena";
        if (!lookup_int("spk_id", speaker, speaker_id)) {
            err = "qwen3tts: unknown speaker '" + p.speaker + "'";
            return false;
        }
        has_speaker = true;
        const core::Json* sd = tc->get("spk_is_dialect");
        if (sd && sd->is_object()) {
            const core::Json* v = sd->get(speaker);
            if (v) {
                if (v->is_string() && !v->s.empty()) { is_dialect = true; dialect = lower_str(v->s); }
                else if (v->type == core::Json::Type::Bool && v->b) { is_dialect = true; }
            }
        }
    }
    std::string lang = lower_str(p.language.empty() ? "auto" : p.language);
    int language_id = 0;
    bool has_lang = false;
    if (lang != "auto") {
        if (!lookup_int("codec_language_id", lang, language_id)) {
            err = "qwen3tts: unknown language '" + p.language + "'";
            return false;
        }
        has_lang = true;
    }
    if ((lang == "chinese" || lang == "auto") && has_speaker && is_dialect) {
        int d = 0;
        if (lookup_int("codec_language_id", dialect, d)) { language_id = d; has_lang = true; }
    }

    std::string instruct = p.instruct;
    if (g.model_type == "custom_voice" && g.config.get("tts_model_size") &&
        g.config.get("tts_model_size")->s == "0b6") instruct.clear();
    if (is_base) instruct.clear();

    std::string assistant = "<|im_start|>assistant\n" + p.text + "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<int32_t> input_ids32;
    if (!encode(assistant, input_ids32, err)) return false;
    std::vector<int> input_ids(input_ids32.begin(), input_ids32.end());
    if (input_ids.size() < 8) {
        err = "qwen3tts: prompt is too short";
        return false;
    }
    const int n_ids = (int) input_ids.size();

    auto project = [&](const std::vector<int>& ids, std::vector<float>& result) -> bool {
        std::vector<int> i32(ids.begin(), ids.end());
        return project_ids(i32, H, result, err);
    };
    std::vector<float> tts_proj;
    if (!project({g.tts_bos_id, g.tts_eos_id, g.tts_pad_id}, tts_proj)) return false;
    const float* tts_bos = tts_proj.data();
    const float* tts_eos = tts_proj.data() + H;
    const float* tts_pad = tts_proj.data() + 2 * H;

    std::vector<float> prompt;
    auto add_row_sum = [&](const float* a, const float* b) {
        const size_t base = prompt.size();
        prompt.resize(base + (size_t) H);
        for (int i = 0; i < H; ++i) prompt[base + (size_t) i] = a[i] + b[i];
    };
    auto add_row_single = [&](const float* a) {
        const size_t base = prompt.size();
        prompt.resize(base + (size_t) H);
        std::memcpy(prompt.data() + base, a, (size_t) H * sizeof(float));
    };
    auto append_rows = [&](const std::vector<float>& rows) { prompt.insert(prompt.end(), rows.begin(), rows.end()); };

    if (!instruct.empty()) {
        std::vector<int32_t> ins_ids;
        const std::string itext = "<|im_start|>user\n" + instruct + "<|im_end|>\n";
        if (!encode(itext, ins_ids, err)) return false;
        std::vector<int> iv(ins_ids.begin(), ins_ids.end());
        std::vector<float> rows;
        if (!project(iv, rows)) return false;
        append_rows(rows);
    }

    std::vector<int> role_ids(input_ids.begin(), input_ids.begin() + 3);
    std::vector<float> role_rows;
    if (!project(role_ids, role_rows)) return false;
    append_rows(role_rows);

    // codec conditioning embeddings
    std::vector<int> prefill_ids;
    if (!has_lang) prefill_ids = {g.codec_nothink_id, g.codec_think_bos_id, g.codec_think_eos_id};
    else prefill_ids = {g.codec_think_id, g.codec_think_bos_id, language_id, g.codec_think_eos_id};
    std::vector<float> pre_emb;
    if (!gather_embed_rows(codec_embedding, CV, prefill_ids, H, pre_emb, err)) return false;
    std::vector<float> tail_emb;
    if (!gather_embed_rows(codec_embedding, CV, {g.codec_pad_id, g.codec_bos_id}, H, tail_emb, err)) return false;
    std::vector<float> spk_emb;
    if (is_base) {
        if (g.speaker_enc_dim != H) {
            err = "qwen3tts: speaker embedding dim does not match talker hidden size";
            return false;
        }
        const bool ref_match = cache_ref_pcm.size() == (size_t) ref_samples &&
                               std::memcmp(cache_ref_pcm.data(), ref_pcm,
                                           (size_t) ref_samples * sizeof(float)) == 0;
        if (!ref_match) {
            cache_ref_pcm.assign(ref_pcm, ref_pcm + ref_samples);
            has_cache_spk = false;
            has_cache_codes = false;
        }
        if (has_cache_spk) {
            spk_emb = cache_spk;
        } else {
            if (!speaker_embed(ref_pcm, ref_samples, spk_emb, err)) return false;
            cache_spk = spk_emb;
            has_cache_spk = true;
        }
        has_speaker = true;
    } else if (has_speaker) {
        if (!gather_embed_rows(codec_embedding, CV, {speaker_id}, H, spk_emb, err)) return false;
    }
    std::vector<float> codec_in;
    codec_in.reserve(pre_emb.size() + spk_emb.size() + tail_emb.size());
    codec_in.insert(codec_in.end(), pre_emb.begin(), pre_emb.end());
    if (has_speaker) codec_in.insert(codec_in.end(), spk_emb.begin(), spk_emb.end());
    codec_in.insert(codec_in.end(), tail_emb.begin(), tail_emb.end());
    const int codec_rows = (int) (codec_in.size() / (size_t) H);

    std::vector<float> pad_emb;
    if (!gather_embed_rows(codec_embedding, CV, {g.codec_pad_id}, H, pad_emb, err)) return false;

    for (int j = 0; j < codec_rows - 2; ++j) add_row_sum(tts_pad, codec_in.data() + (size_t) j * H);
    add_row_sum(tts_bos, codec_in.data() + (size_t) (codec_rows - 2) * H);

    std::vector<float> trailing_rows;
    std::vector<int32_t> icl_prefix_codes;
    int icl_prefix_frames = 0;
    const std::vector<int> body_ids(input_ids.begin() + 3, input_ids.end() - 5);
    if (is_base && !p.reference_transcript.empty()) {
        // ICL voice clone: prompt carries the reference transcript + reference audio codes.
        std::vector<int> ref_codes;
        int ref_frames = 0;
        if (has_cache_codes) {
            ref_codes.assign(cache_ref_codes.begin(), cache_ref_codes.end());
            ref_frames = cache_ref_frames;
        } else {
            if (!tokenizer_encode(ref_pcm, ref_samples, ref_codes, ref_frames, err)) return false;
            cache_ref_codes.assign(ref_codes.begin(), ref_codes.end());
            cache_ref_frames = ref_frames;
            has_cache_codes = true;
        }
        icl_prefix_codes.assign(ref_codes.begin(), ref_codes.end());
        icl_prefix_frames = ref_frames;
        const std::string ref_text = "<|im_start|>assistant\n" + p.reference_transcript + "<|im_end|>\n";
        std::vector<int32_t> ref_ids32;
        if (!encode(ref_text, ref_ids32, err)) return false;
        if (ref_ids32.size() < 5) {
            err = "qwen3tts: reference transcript is too short";
            return false;
        }
        std::vector<int> ref_body(ref_ids32.begin() + 3, ref_ids32.end() - 2);
        std::vector<int> text_ids = ref_body;
        text_ids.insert(text_ids.end(), body_ids.begin(), body_ids.end());
        std::vector<float> text_rows;
        if (!text_ids.empty() && !project(text_ids, text_rows)) return false;
        text_rows.insert(text_rows.end(), tts_eos, tts_eos + H);
        const int T1 = (int) (text_rows.size() / (size_t) H);
        const int T2 = 1 + ref_frames;
        std::vector<float> ich_rows((size_t) T2 * H, 0.f);
        std::memcpy(ich_rows.data(), codec_in.data() + (size_t) (codec_rows - 1) * H, (size_t) H * sizeof(float));
        for (int t = 0; t < ref_frames; ++t) {
            float* dst = ich_rows.data() + (size_t) (t + 1) * H;
            const int c0 = ref_codes[(size_t) t * G];
            for (int i = 0; i < H; ++i) dst[i] = host_bf(h_codec_emb[(size_t) c0 * H + (size_t) i]);
            for (int j = 0; j < G - 1; ++j) {
                const auto& tab = h_cp_emb[(size_t) j];
                const int tok = ref_codes[(size_t) t * G + (size_t) (j + 1)];
                for (int i = 0; i < H; ++i) dst[i] += host_bf(tab[(size_t) tok * H + (size_t) i]);
            }
        }
        if (T1 > T2) {
            for (int r = 0; r < T2; ++r)
                add_row_sum(text_rows.data() + (size_t) r * H, ich_rows.data() + (size_t) r * H);
            trailing_rows.assign(text_rows.begin() + (size_t) T2 * H, text_rows.end());
        } else {
            for (int r = 0; r < T2; ++r) {
                const float* tr = r < T1 ? text_rows.data() + (size_t) r * H : tts_pad;
                add_row_sum(tr, ich_rows.data() + (size_t) r * H);
            }
            trailing_rows.assign(tts_pad, tts_pad + H);
        }
    } else if (is_base) {
        // generate_voice_clone defaults to non_streaming_mode=False: the first text token is in the prompt,
        // the remaining text tokens plus tts_eos are fed one per frame.
        const int first_text_id = input_ids[3];
        std::vector<float> first_row;
        if (!project({first_text_id}, first_row)) return false;
        add_row_sum(first_row.data(), codec_in.data() + (size_t) (codec_rows - 1) * H);
        std::vector<int> trailing_ids(input_ids.begin() + 4, input_ids.end() - 5);
        if (!trailing_ids.empty()) {
            std::vector<float> rows;
            if (!project(trailing_ids, rows)) return false;
            trailing_rows.insert(trailing_rows.end(), rows.begin(), rows.end());
        }
        trailing_rows.insert(trailing_rows.end(), tts_eos, tts_eos + H);
    } else {
        if (!body_ids.empty()) {
            std::vector<float> body_rows;
            if (!project(body_ids, body_rows)) return false;
            for (size_t r = 0; r < body_ids.size(); ++r)
                add_row_sum(body_rows.data() + r * (size_t) H, pad_emb.data());
        }
        add_row_sum(tts_eos, pad_emb.data());
        add_row_sum(tts_pad, codec_in.data() + (size_t) (codec_rows - 1) * H);
        trailing_rows.assign(tts_pad, tts_pad + H);
    }

    const int P = (int) (prompt.size() / (size_t) H);
    const int max_new = std::max(1, std::min(p.max_new_frames, 2048));
    const int max_seq = std::min(8192, P + max_new + 4);
    if (P + max_new + 4 > max_seq) {
        err = "qwen3tts: prompt + max_frames exceeds the 8192-token working context";
        return false;
    }
    Buf d_prompt, d_kc, d_vc, last_hidden, cp_kc, cp_vc, cp_in, cp_in_c, cp_out, cp_row_h, cp_row_c, logits_buf,
        talk_row_h, talk_logits_buf;
    if (!d_prompt.ensure((size_t) P * H * 4, err)) return false;
    CK(cudaMemcpy(d_prompt.p, prompt.data(), prompt.size() * 4, cudaMemcpyHostToDevice));
    const size_t trailing_count = trailing_rows.size() / (size_t) H;
    Buf trailing_dev;
    {
        std::vector<float> th(trailing_rows);
        th.insert(th.end(), tts_pad, tts_pad + H);
        if (!trailing_dev.ensure(th.size() * 4, err)) return false;
        CK(cudaMemcpy(trailing_dev.p, th.data(), th.size() * 4, cudaMemcpyHostToDevice));
    }
    const int kv_dim = NKV * HD;
    if (!d_kc.ensure((size_t) g.n_layers * max_seq * kv_dim * 4, err) ||
        !d_vc.ensure((size_t) g.n_layers * max_seq * kv_dim * 4, err) ||
        !last_hidden.ensure((size_t) H * 4, err) || !cp_out.ensure((size_t) g.cp_hidden * 4, err) ||
        !cp_kc.ensure((size_t) g.cp_layers * 18 * g.cp_kv * g.cp_head_dim * 4, err) ||
        !cp_vc.ensure((size_t) g.cp_layers * 18 * g.cp_kv * g.cp_head_dim * 4, err) ||
        !cp_in.ensure((size_t) 2 * H * 4, err) || !cp_in_c.ensure((size_t) 2 * g.cp_hidden * 4, err) ||
        !cp_row_h.ensure((size_t) H * 4, err) || !cp_row_c.ensure((size_t) g.cp_hidden * 4, err) ||
        !logits_buf.ensure((size_t) std::max(CV, g.cp_vocab) * 4, err) ||
        !talk_row_h.ensure((size_t) H * 4, err) || !talk_logits_buf.ensure((size_t) CV * 4, err)) return false;

    Buf talk_pos_buf, cp_pos_buf, cp_tok_buf, cp_t0_buf;
    if (!talk_pos_buf.ensure(4, err) || !cp_pos_buf.ensure(18 * 4, err) || !cp_tok_buf.ensure(16 * 4, err) ||
        !cp_t0_buf.ensure(4, err))
        return false;
    {
        int cppos[18];
        for (int i = 0; i < 18; ++i) cppos[i] = i;
        CK(cudaMemcpy(cp_pos_buf.p, cppos, sizeof cppos, cudaMemcpyHostToDevice));
    }
    const int* cp_pos_dev = reinterpret_cast<const int*>(cp_pos_buf.p);
    const int* cp_t0_dev = reinterpret_cast<const int*>(cp_t0_buf.p);
    LayerScratch tsc, csc;
    // CUDA graph(s) for the code predictor: greedy runs the whole 15-codebook chain on the GPU in one graph;
    // sampling captures each decode position and replays it every frame.
    struct GraphSet {
        std::vector<cudaGraphExec_t> execs;
        cudaGraphExec_t greedy_exec = nullptr;
        ~GraphSet() {
            for (cudaGraphExec_t e : execs)
                if (e) cudaGraphExecDestroy(e);
            if (greedy_exec) cudaGraphExecDestroy(greedy_exec);
        }
    } cp_graphs;
    bool use_cp_graphs = true;
    const bool cp_greedy = p.temperature <= 0.f;
    {
        const int cqdim = g.cp_heads * g.cp_head_dim, ckv = g.cp_kv * g.cp_head_dim;
        if (!csc.ensure(2, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv, g.cp_head_dim, err) ||
            !csc.qkv.ensure((size_t) (cqdim + 2 * ckv) * 4, err) ||
            !csc.gu.ensure((size_t) 2 * g.cp_ff * 4, err))
            return false;
        if (cp_greedy) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                use_cp_graphs = false;
            } else {
                bool ok = true;
                k_copy_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(last_hidden.f(), cp_in.f(), (size_t) H);
                k_gather_bf16_tok_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                    codec_embedding, cp_t0_dev, cp_in.f() + H, H);
                const float* row0 = cp_in.f();
                const float* row1 = cp_in.f() + H;
                if (H != g.cp_hidden) {
                    ok = gemv_bf16_f32(cp_in.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                       cp_proj_b, cp_in_c.f(), err);
                    row0 = cp_in_c.f();
                    row1 = row0 + g.cp_hidden;
                    if (ok)
                        ok = gemv_bf16_f32(cp_in.f() + H, H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                           cp_proj_b, cp_in_c.f() + g.cp_hidden, err);
                }
                if (ok)
                    ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                        g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 0, row0, 1,
                                        cp_final_norm, cp_out.f(), csc, cp_pos_dev, 18, err);
                if (ok)
                    ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                        g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 1, row1, 1,
                                        cp_final_norm, cp_out.f(), csc, cp_pos_dev + 1, 18, err);
                if (ok)
                    ok = gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[0], g.cp_vocab, nullptr, 0,
                                       nullptr, 0, nullptr, logits_buf.f(), err);
                int* toks = reinterpret_cast<int*>(cp_tok_buf.p);
                for (int j = 0; j < G - 1 && ok; ++j) {
                    k_argmax_f32<<<1, 256, 0, stream>>>(logits_buf.f(), g.cp_vocab, toks + j + 1);
                    if (j < G - 2) {
                        k_gather_bf16_tok_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                            cp_codec_embedding[(size_t) j], toks + j + 1, cp_row_h.f(), H);
                        const float* cin = cp_row_h.f();
                        if (H != g.cp_hidden) {
                            ok = gemv_bf16_f32(cp_row_h.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                               cp_proj_b, cp_row_c.f(), err);
                            cin = cp_row_c.f();
                        }
                        if (ok)
                            ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                                g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18,
                                                2 + j, cin, 1, cp_final_norm, cp_out.f(), csc, cp_pos_dev + j + 2,
                                                18, err);
                        if (ok)
                            ok = gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[(size_t) (j + 1)],
                                               g.cp_vocab, nullptr, 0, nullptr, 0, nullptr, logits_buf.f(), err);
                    }
                }
                const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
                if (!ok || ec != cudaSuccess) {
                    if (graph) cudaGraphDestroy(graph);
                    use_cp_graphs = false;
                } else {
                    const cudaError_t ie = cudaGraphInstantiateWithFlags(&cp_graphs.greedy_exec, graph, 0);
                    cudaGraphDestroy(graph);
                    use_cp_graphs = ie == cudaSuccess;
                }
            }
        } else {
            for (int j = 0; j < G - 2 && use_cp_graphs; ++j) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    use_cp_graphs = false;
                    break;
                }
                bool ok = true;
                const float* cin = cp_row_h.f();
                if (H != g.cp_hidden) {
                    ok = gemv_bf16_f32(cp_row_h.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                       cp_proj_b, cp_row_c.f(), err);
                    cin = cp_row_c.f();
                }
                if (ok)
                    ok = forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                        g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 2 + j, cin, 1,
                                        cp_final_norm, cp_out.f(), csc, cp_pos_dev + j + 2, 18, err);
                if (ok)
                    ok = gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[(size_t) (j + 1)], g.cp_vocab,
                                       nullptr, 0, nullptr, 0, nullptr, logits_buf.f(), err);
                const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
                if (!ok || ec != cudaSuccess) {
                    if (graph) cudaGraphDestroy(graph);
                    use_cp_graphs = false;
                    break;
                }
                cudaGraphExec_t exec = nullptr;
                const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                if (ie != cudaSuccess) {
                    use_cp_graphs = false;
                    break;
                }
                cp_graphs.execs.push_back(exec);
            }
        }
    }
    if (!forward_layers(talker_layers, g.n_layers, H, FF, NH, NKV, HD, g.eps, g.rope_theta, d_kc.f(), d_vc.f(),
                        max_seq, 0, d_prompt.f(), P, talker_final_norm, last_hidden.f(), tsc, nullptr, 0, err))
        return false;

    std::vector<int32_t> codes;
    codes.reserve((size_t) max_new * (size_t) G);
    std::vector<int> hist;
    std::mt19937_64 rng(p.seed != 0 ? p.seed : 0x9e3779b97f4a7c15ull);
    std::vector<float> logits_host((size_t) CV);
    std::vector<int> frame_codes((size_t) G);
    bool stopped = false;
    int frames = 0;

    auto talk_logits = [&]() -> bool {
        if (!gemv_bf16_f32(last_hidden.f(), H, codec_head_bf, CV, nullptr, 0, nullptr, 0, nullptr,
                           talk_logits_buf.f(), err))
            return false;
        CK(cudaMemcpy(logits_host.data(), talk_logits_buf.p, (size_t) CV * 4, cudaMemcpyDeviceToHost));
        return true;
    };
    if (!talk_logits()) return false;

    // Talker decode graph: rows=1, position read from device to reuse one graph across frames.
    struct TalkGraph {
        cudaGraphExec_t exec = nullptr;
        ~TalkGraph() {
            if (exec) cudaGraphExecDestroy(exec);
        }
    } talk_graph;
    bool use_talk_graph = true;
    {
        if (!tsc.ensure(1, H, FF, NH, NKV, HD, err) ||
            !tsc.qkv.ensure((size_t) (NH * HD + 2 * NKV * HD) * 4, err) ||
            !tsc.gu.ensure((size_t) 2 * FF * 4, err))
            return false;
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            use_talk_graph = false;
        } else {
            bool ok = forward_layers(talker_layers, g.n_layers, H, FF, NH, NKV, HD, g.eps, g.rope_theta,
                                     d_kc.f(), d_vc.f(), max_seq, 0, talk_row_h.f(), 1, talker_final_norm,
                                     last_hidden.f(), tsc, reinterpret_cast<const int*>(talk_pos_buf.p), max_seq,
                                     err);
            if (ok)
                ok = gemv_bf16_f32(last_hidden.f(), H, codec_head_bf, CV, nullptr, 0, nullptr, 0, nullptr,
                                   talk_logits_buf.f(), err);
            const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
            if (!ok || ec != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                use_talk_graph = false;
            } else {
                const cudaError_t ie = cudaGraphInstantiateWithFlags(&talk_graph.exec, graph, 0);
                cudaGraphDestroy(graph);
                use_talk_graph = ie == cudaSuccess;
            }
        }
    }
    auto read_talk_logits = [&]() -> bool {
        const cudaError_t e = cudaMemcpyAsync(logits_host.data(), talk_logits_buf.p, (size_t) CV * 4,
                                              cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) {
            err = std::string("qwen3tts: talker logits copy failed: ") + cudaGetErrorString(e);
            return false;
        }
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (se != cudaSuccess) {
            err = std::string("qwen3tts: talker logits sync failed: ") + cudaGetErrorString(se);
            return false;
        }
        return true;
    };

    while (frames < max_new) {
        if (stop && stop()) { stopped = true; break; }
        // min_new_tokens = 2 from the reference wrapper: the first two steps cannot stop.
        if (frames < 2) logits_host[(size_t) g.codec_eos_id] = -INFINITY;
        int t0 = sample_host(logits_host, hist, p, true, rng);
        if (t0 == g.codec_eos_id) break;
        frame_codes[0] = t0;

        // Code predictor: prefill [past_hidden, codec_embedding(t0)], then 15 codebooks.
        if (use_cp_graphs && cp_greedy) {
            k_set_int<<<1, 1, 0, stream>>>(reinterpret_cast<int*>(cp_t0_buf.p), t0);
            const cudaError_t le = cudaGraphLaunch(cp_graphs.greedy_exec, stream);
            if (le != cudaSuccess) {
                err = std::string("qwen3tts: code predictor greedy graph failed: ") + cudaGetErrorString(le);
                return false;
            }
            int htoks[16] = {};
            const cudaError_t ce = cudaMemcpyAsync(htoks, reinterpret_cast<const int*>(cp_tok_buf.p) + 1,
                                                   15 * sizeof(int), cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                err = std::string("qwen3tts: code predictor tokens copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
            const cudaError_t se = cudaStreamSynchronize(stream);
            if (se != cudaSuccess) {
                err = std::string("qwen3tts: code predictor tokens sync failed: ") + cudaGetErrorString(se);
                return false;
            }
            for (int j = 0; j < G - 1; ++j) frame_codes[(size_t) (j + 1)] = htoks[j];
        } else {
            k_copy_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(last_hidden.f(), cp_in.f(), (size_t) H);
            k_gather_bf16_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(codec_embedding, t0,
                                                                                     cp_in.f() + H, H);
            const float* cp_pre_input = cp_in.f();
            if (H != g.cp_hidden) {
                if (!linear_f32(cp_in.f(), 2, H, cp_proj_w, g.cp_hidden, cp_proj_b, cp_in_c.f(), err)) return false;
                cp_pre_input = cp_in_c.f();
            }
            if (!forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv, g.cp_head_dim,
                                g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 0, cp_pre_input, 2, cp_final_norm,
                                cp_out.f(), csc, nullptr, 0, err))
                return false;
            std::vector<float> cpl((size_t) g.cp_vocab);
            auto read_cp_logits = [&](std::vector<float>& dst) -> bool {
                const cudaError_t e = cudaMemcpyAsync(dst.data(), logits_buf.p, dst.size() * 4,
                                                      cudaMemcpyDeviceToHost, stream);
                if (e != cudaSuccess) {
                    err = std::string("qwen3tts: cp logits copy failed: ") + cudaGetErrorString(e);
                    return false;
                }
                const cudaError_t se = cudaStreamSynchronize(stream);
                if (se != cudaSuccess) {
                    err = std::string("qwen3tts: cp logits sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
                return true;
            };
            if (use_cp_graphs) {
                if (!gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[0], g.cp_vocab, nullptr, 0, nullptr, 0,
                                   nullptr, logits_buf.f(), err))
                    return false;
                if (!read_cp_logits(cpl)) return false;
                std::vector<int> nohist;
                frame_codes[1] = sample_host(cpl, nohist, p, false, rng);
                for (int j = 0; j < G - 2; ++j) {
                    k_gather_bf16_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                        cp_codec_embedding[(size_t) j], frame_codes[(size_t) (j + 1)], cp_row_h.f(), H);
                    const cudaError_t le = cudaGraphLaunch(cp_graphs.execs[(size_t) j], stream);
                    if (le != cudaSuccess) {
                        err = std::string("qwen3tts: code predictor graph failed: ") + cudaGetErrorString(le);
                        return false;
                    }
                    if (!read_cp_logits(cpl)) return false;
                    frame_codes[(size_t) (j + 2)] = sample_host(cpl, nohist, p, false, rng);
                }
            } else {
                for (int j = 0; j < G - 1; ++j) {
                    if (!gemv_bf16_f32(cp_out.f(), g.cp_hidden, cp_lm_head_bf[(size_t) j], g.cp_vocab, nullptr, 0,
                                       nullptr, 0, nullptr, logits_buf.f(), err))
                        return false;
                    if (!read_cp_logits(cpl)) return false;
                    std::vector<int> nohist;
                    const int tok = sample_host(cpl, nohist, p, false, rng);
                    frame_codes[(size_t) (j + 1)] = tok;
                    if (j < G - 2) {
                        k_gather_bf16_one_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(
                            cp_codec_embedding[(size_t) j], tok, cp_row_h.f(), H);
                        const float* cin = cp_row_h.f();
                        if (H != g.cp_hidden) {
                            if (!gemv_bf16_f32(cp_row_h.f(), H, cp_proj_bf, g.cp_hidden, nullptr, 0, nullptr, 0,
                                               cp_proj_b, cp_row_c.f(), err))
                                return false;
                            cin = cp_row_c.f();
                        }
                        if (!forward_layers(cp_layers, g.cp_layers, g.cp_hidden, g.cp_ff, g.cp_heads, g.cp_kv,
                                            g.cp_head_dim, g.eps, g.rope_theta, cp_kc.f(), cp_vc.f(), 18, 2 + j,
                                            cin, 1, cp_final_norm, cp_out.f(), csc, cp_pos_dev + j + 2, 18, err))
                            return false;
                    }
                }
            }
        }
        for (int c = 0; c < G; ++c) codes.push_back(frame_codes[(size_t) c]);
        hist.push_back(t0);
        ++frames;
        out.frames = frames;
        if (frames >= max_new) break;

        // Next Talker row: sum of the frame's 16 codec embeddings + the current trailing text row.
        {
            const size_t trail_idx = (size_t) (frames - 1) < trailing_count ? (size_t) (frames - 1)
                                                                            : trailing_count;
            FrameEmbArg ea{};
            ea.t[0] = codec_embedding;
            ea.ids[0] = t0;
            for (int j = 0; j < G - 1; ++j) {
                ea.t[j + 1] = cp_codec_embedding[(size_t) j];
                ea.ids[j + 1] = frame_codes[(size_t) (j + 1)];
            }
            k_frame_row_f32<<<(unsigned) ((H + 255) / 256), 256, 0, stream>>>(ea, trailing_dev.f() + trail_idx * (size_t) H,
                                                                   talk_row_h.f(), H);
        }
        const int pos = P + frames - 1;
        k_set_int<<<1, 1, 0, stream>>>(reinterpret_cast<int*>(talk_pos_buf.p), pos);
        if (use_talk_graph) {
            const cudaError_t le = cudaGraphLaunch(talk_graph.exec, stream);
            if (le != cudaSuccess) {
                err = std::string("qwen3tts: talker graph failed: ") + cudaGetErrorString(le);
                return false;
            }
            if (!read_talk_logits()) return false;
        } else {
            if (!forward_layers(talker_layers, g.n_layers, H, FF, NH, NKV, HD, g.eps, g.rope_theta, d_kc.f(),
                                d_vc.f(), max_seq, pos, talk_row_h.f(), 1, talker_final_norm, last_hidden.f(), tsc,
                                reinterpret_cast<const int*>(talk_pos_buf.p), max_seq, err))
                return false;
            if (!talk_logits()) return false;
        }
    }
    if (!stopped && frames == 0) {
        err = "qwen3tts: model produced no audio frames";
        return false;
    }
    out.codes = std::move(codes);
    out.frames = frames;
    out.sample_rate = g.sample_rate;
    if (p.codec_decode && frames > 0) {
        if (icl_prefix_frames > 0) {
            // The Python wrapper decodes reference codes + generated codes and cuts the reference prefix.
            std::vector<int32_t> all;
            all.reserve(icl_prefix_codes.size() + out.codes.size());
            all.insert(all.end(), icl_prefix_codes.begin(), icl_prefix_codes.end());
            all.insert(all.end(), out.codes.begin(), out.codes.end());
            std::vector<float> full;
            if (!codec_decode(all, icl_prefix_frames + frames, full, err)) return false;
            const double cut_d = (double) icl_prefix_frames / (double) (icl_prefix_frames + frames) * (double) full.size();
            const size_t trim = (size_t) cut_d;
            if (trim >= full.size()) {
                err = "qwen3tts: decoder output is shorter than the reference prefix";
                return false;
            }
            out.pcm.assign(full.begin() + (long long) trim, full.end());
        } else {
            if (!codec_decode(out.codes, frames, out.pcm, err)) return false;
        }
    }
    return true;
}

bool Runtime::Impl::warmup(std::string& err) {
    auto encode = [](const std::string&, std::vector<int32_t>& ids, std::string&) -> bool {
        ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        return true;
    };
    SynthParams wp;
    wp.text = "warmup";
    wp.speaker = "Serena";
    wp.language = "Auto";
    wp.max_new_frames = 2;
    wp.temperature = 0.f;
    wp.repetition_penalty = 1.05f;
    wp.seed = 1;
    std::vector<float> zeros(12000, 0.f);
    if (pack.model_type == "base") {
        wp.reference_pcm = zeros.data();
        wp.reference_samples = (int) zeros.size();
        wp.reference_rate = 24000;
        wp.reference_transcript = "warmup";
    }
    SynthOutput wo;
    std::string werr;
    // The first run can fail on unusual dummy prompts; warmup is best effort.
    synthesize(wp, encode, wo, [] { return false; }, werr);
    std::vector<int32_t> codes((size_t) 32 * (size_t) pack.num_groups, 0);
    std::vector<float> pcm;
    codec_decode(codes, 32, pcm, werr);
    (void) err;
    return true;
}

Runtime::Runtime() : impl_(new Impl) {}
Runtime::~Runtime() = default;

bool Runtime::load(const std::string& pack_path, std::string& err) {
    if (loaded_) return true;
    if (!impl_->load_all(pack_path, err)) return false;
    loaded_ = true;
    sample_rate_ = impl_->pack.sample_rate;
    num_groups_ = impl_->pack.num_groups;
    return true;
}

bool Runtime::synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                         std::string& err) {
    if (!loaded_) { err = "qwen3tts: model is not loaded"; return false; }
    return impl_->synthesize(p, encode, out, stop, err);
}

bool Runtime::warmup(std::string& err) {
    if (!loaded_) { err = "qwen3tts: model is not loaded"; return false; }
    return impl_->warmup(err);
}
