// Qwen3-style runtime test for Ming-3.0-tts-0.5B: tokenizes the contract prompt from the pack, runs the
// Qwen2 backbone + flow head + AudioVAE decoder, and compares against the Python-reference golden case.
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/core/model_file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/ming/frontend.hpp"
#include "models/ming/pack.hpp"
#include "models/ming/runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using basalt::models::ming::Runtime;
using basalt::models::ming::SynthOutput;
using basalt::models::ming::SynthParams;
using basalt::models::ming::TextEncode;

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

static std::vector<double> rms_envelope(const std::vector<float>& x, size_t frame) {
    std::vector<double> out;
    for (size_t i = 0; i + frame <= x.size(); i += frame) {
        double s = 0;
        for (size_t j = 0; j < frame; ++j) s += (double) x[i + j] * (double) x[i + j];
        out.push_back(std::sqrt(s));
    }
    return out;
}

static double cosine_d(const std::vector<double>& a, const std::vector<double>& b) {
    const size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

static bool read_f32(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg() / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (out.size() * 4));
    return (bool) f;
}

static bool read_wav_f32_mono(const std::string& path, std::vector<float>& pcm, int& rate) {
    std::ifstream wf(path, std::ios::binary);
    std::string wb((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
    if (wb.size() < 44) return false;
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(wb.data());
    uint32_t fmt = 0, ch = 0, bits = 0, data_off = 0, data_size = 0;
    rate = 0;
    for (size_t at = 12; at + 8 <= wb.size();) {
        const uint32_t sz = (uint32_t) pb[at + 4] | ((uint32_t) pb[at + 5] << 8) |
                            ((uint32_t) pb[at + 6] << 16) | ((uint32_t) pb[at + 7] << 24);
        if (std::memcmp(pb + at, "fmt ", 4) == 0 && at + 24 <= wb.size()) {
            fmt = (uint32_t) pb[at + 8] | ((uint32_t) pb[at + 9] << 8);
            ch = (uint32_t) pb[at + 10] | ((uint32_t) pb[at + 11] << 8);
            rate = (int) ((uint32_t) pb[at + 12] | ((uint32_t) pb[at + 13] << 8) |
                          ((uint32_t) pb[at + 14] << 16) | ((uint32_t) pb[at + 15] << 24));
            bits = (uint32_t) pb[at + 22] | ((uint32_t) pb[at + 23] << 8);
        } else if (std::memcmp(pb + at, "data", 4) == 0) {
            data_off = (uint32_t) at + 8;
            data_size = sz;
        }
        at += 8u + sz + (sz & 1u);
    }
    if (fmt != 3 || ch != 1 || bits != 32 || !data_off || data_off + data_size > wb.size()) return false;
    pcm.resize(data_size / 4);
    std::memcpy(pcm.data(), pb + data_off, data_size);
    return true;
}

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_MING_PACK");
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "ming_runtime_test: skip (BASALT_MING_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "ming_runtime_test: skip (no GPU)\n");
        return 77;
    }
    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(pack_path, err) || !file.load_meta(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> vj, tj, mer;
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(file.range("tokenizer/token_type.json"), tj, err) ||
        !basalt::core::read_range(file.range("tokenizer/merges.txt"), mer, err)) {
        std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
        return 1;
    }
    basalt::program::Tokenizer tok;
    tok.set_pretokenize(&basalt::program::tokenizer::pretok_qwen2);
    if (!tok.load(std::string_view((const char*) vj.data(), vj.size()),
                  std::string_view((const char*) mer.data(), mer.size()),
                  std::string_view((const char*) tj.data(), tj.size()), err)) {
        std::fprintf(stderr, "tok load: %s\n", err.c_str());
        return 1;
    }
    TextEncode encode = [&](const std::string& s, std::vector<int32_t>& ids, std::string& e) -> bool {
        std::vector<basalt::program::Tokenizer::Span> spans;
        std::vector<size_t> cuts;
        return tok.encode(s, true, spans, cuts, ids, e);
    };
    std::vector<uint8_t> tok_cfg;
    if (!basalt::core::read_range(file.range("tokenizer/tokenizer.json"), tok_cfg, err)) {
        std::fprintf(stderr, "tokenizer config: %s\n", err.c_str());
        return 1;
    }
    const bool pack_nfc = std::string_view((const char*) tok_cfg.data(), tok_cfg.size())
                              .find("\"normalizer\": \"nfc\"") != std::string_view::npos;
    tok.set_nfc(pack_nfc);
    const basalt::core::Json* ming_meta = file.meta().get("ming");
    const bool tiny_pack = ming_meta && ming_meta->get("model_type") && ming_meta->get("model_type")->is_string() &&
                           ming_meta->get("model_type")->s == "lingv3_tts";
    if (tiny_pack && !pack_nfc) {
        std::fprintf(stderr, "tiny pack tokenizer.json is missing normalizer nfc\n");
        return 1;
    }
    if (tiny_pack) {
        // Ming-3.0-tts-tiny tokenizer contract and voice-design golden.
        const char* names[] = {"<role>", "</role>", "<|role_end|>", "<spk>", "</spk>", "<audio>", "<audioPatch>"};
        const int want[] = {157151, 157152, 156895, 157175, 157176, 157165, 157164};
        for (int i = 0; i < 7; ++i) {
            std::vector<int32_t> ids;
            if (!encode(names[i], ids, err) || ids.size() != 1 || ids[0] != want[i]) {
                std::fprintf(stderr, "tiny tokenizer contract: %s\n", names[i]);
                return 1;
            }
        }
        // NFC: decomposed e + combining acute encodes identically to the precomposed character.
        std::vector<int32_t> dec_ids, comp_ids;
        if (!encode("e\xCC\x81", dec_ids, err) || !encode("\xC3\xA9", comp_ids, err) ||
            dec_ids != comp_ids || dec_ids.empty()) {
            std::fprintf(stderr, "tiny tokenizer NFC normalization differs\n");
            return 1;
        }
        Runtime rt;
        if (!rt.load(pack_path, err)) {
            std::fprintf(stderr, "tiny load: %s\n", err.c_str());
            return 1;
        }
        const auto check_golden = [&](const std::string& name, const SynthParams& sp, double min_first,
                                      double min_worst) -> bool {
            SynthOutput so;
            if (!rt.synthesize(sp, encode, so, [] { return false; }, err)) {
                std::fprintf(stderr, "tiny %s synthesize: %s\n", name.c_str(), err.c_str());
                return false;
            }
            std::vector<float> gl;
            if (!read_f32(std::string(MING_GOLDEN_DIR) + "/" + name + "_latents.f32", gl)) {
                std::fprintf(stderr, "cannot read tiny %s golden\n", name.c_str());
                return false;
            }
            const int gf = (int) (gl.size() / 64);
            double first = 0.0, worst = 1.0;
            for (int k = 0; k < std::min(so.frames, gf); ++k) {
                std::vector<float> a(so.latents.begin() + (size_t) k * 64,
                                     so.latents.begin() + (size_t) (k + 1) * 64);
                std::vector<float> b(gl.begin() + (size_t) k * 64, gl.begin() + (size_t) (k + 1) * 64);
                const double c = cosine(a, b);
                std::printf("  %s step %d cosine %.4f\n", name.c_str(), k, c);
                if (k == 0) first = c;
                if (c < worst) worst = c;
            }
            std::printf("tiny %s golden: frames=%d/%d first=%.4f worst=%.4f\n", name.c_str(), so.frames, gf,
                        first, worst);
            if (so.frames != gf || so.pcm.size() != (size_t) so.frames * 3528) {
                std::fprintf(stderr, "tiny %s bad output shape\n", name.c_str());
                return false;
            }
            if (first < min_first || worst < min_worst) {
                std::fprintf(stderr, "tiny %s drifted from golden\n", name.c_str());
                return false;
            }
            return true;
        };
        SynthParams p;
        p.text = "Hello world.";
        p.instruct = "cheerful";
        p.language = "Auto";
        p.max_new_frames = 16;
        p.seed = 1234;
        p.trim_silence = false;
        SynthOutput out;
        const auto t0 = std::chrono::steady_clock::now();
        if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
            std::fprintf(stderr, "tiny synthesize: %s\n", err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> glat, gwave;
        if (!read_f32(std::string(MING_GOLDEN_DIR) + "/voice_design_latents.f32", glat) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/voice_design_wave.f32", gwave)) {
            std::fprintf(stderr, "cannot read tiny golden\n");
            return 1;
        }
        const int gsteps = (int) (glat.size() / 64);
        std::printf("tiny_runtime_test: frames=%d/%d pcm=%zu/%zu rate=%d time=%.1fms\n", out.frames, gsteps,
                    out.pcm.size(), gwave.size(), out.sample_rate, ms);
        double worst = 1.0, first_cos = 0.0;
        int worst_step = 0;
        for (int k = 0; k < std::min(out.frames, gsteps); ++k) {
            std::vector<float> a(out.latents.begin() + (size_t) k * 64, out.latents.begin() + (size_t) (k + 1) * 64);
            std::vector<float> b(glat.begin() + (size_t) k * 64, glat.begin() + (size_t) (k + 1) * 64);
            const double c = cosine(a, b);
            std::printf("  tiny step %d cosine %.4f\n", k, c);
            if (k == 0) first_cos = c;
            if (c < worst) { worst = c; worst_step = k; }
        }
        const auto env_out = rms_envelope(out.pcm, 1764);
        const auto env_gold = rms_envelope(gwave, 1764);
        const double env_cos = cosine_d(env_out, env_gold);
        std::printf("tiny golden: frames=%d/%d worst_step=%d cos=%.4f env_cos=%.4f\n", out.frames, gsteps,
                    worst_step, worst, env_cos);
        // Reference-audio clone (seed task: right-padded AudioVAE latent + CAM++ speaker row + transcript).
        {
            std::vector<float> ref_pcm;
            int ref_rate = 0;
            if (!read_wav_f32_mono(std::string(MING_GOLDEN_DIR) + "/spk_fixture.wav", ref_pcm, ref_rate)) {
                std::fprintf(stderr, "cannot read tiny clone fixture\n");
                return 1;
            }
            SynthParams pc;
            pc.text = "Hello world.";
            pc.language = "English";
            pc.max_new_frames = 8;
            pc.seed = 1234;
            pc.trim_silence = false;
            pc.reference_pcm = ref_pcm.data();
            pc.reference_samples = (int) ref_pcm.size();
            pc.reference_rate = ref_rate;
            pc.reference_transcript = "Some prompt transcript.";
            SynthOutput oc;
            if (!rt.synthesize(pc, encode, oc, [] { return false; }, err)) {
                std::fprintf(stderr, "tiny seed synthesize: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> glat2;
            if (!read_f32(std::string(MING_GOLDEN_DIR) + "/seed_latents.f32", glat2)) {
                std::fprintf(stderr, "cannot read tiny seed golden\n");
                return 1;
            }
            const int g2 = (int) (glat2.size() / 64);
            double worst2 = 1.0;
            for (int k = 0; k < std::min(oc.frames, g2); ++k) {
                std::vector<float> a(oc.latents.begin() + (size_t) k * 64,
                                     oc.latents.begin() + (size_t) (k + 1) * 64);
                std::vector<float> b(glat2.begin() + (size_t) k * 64, glat2.begin() + (size_t) (k + 1) * 64);
                const double c = cosine(a, b);
                std::printf("  seed step %d cosine %.4f\n", k, c);
                if (c < worst2) worst2 = c;
            }
            std::printf("tiny seed golden: frames=%d/%d worst=%.4f\n", oc.frames, g2, worst2);
            if (oc.frames != g2 || oc.pcm.size() != (size_t) oc.frames * 3528) {
                std::fprintf(stderr, "tiny seed bad output shape\n");
                return 1;
            }
            if (worst2 < 0.5) {
                std::fprintf(stderr, "tiny seed drifted from golden\n");
                return 1;
            }
            // x-vector-only clone (no transcript): CAM++ speaker row, no acoustic prompt.
            SynthParams px = pc;
            px.reference_transcript.clear();
            px.language = "Auto";
            px.max_new_frames = 4;
            if (!check_golden("xvector", px, 0.8, 0.4)) return 1;
        }
        // Freeform instruction and built-in IP caption paths.
        {
            SynthParams pf;
            pf.text = "Hello world.";
            pf.instruct = "Speaking instruction: Speak in this style: Speak in a warm voice";
            pf.max_new_frames = 4;
            pf.seed = 1234;
            pf.trim_silence = false;
            if (!check_golden("freeform", pf, 0.8, 0.4)) return 1;
            SynthParams pi;
            pi.text = "Hello world.";
            pi.speaker = "UK_George";
            pi.max_new_frames = 4;
            pi.seed = 1234;
            pi.trim_silence = false;
            if (!check_golden("ip", pi, 0.8, 0.4)) return 1;
        }
        // Long text: two fragments, the second anchored to the first waveform as an AudioVAE prompt.
        {
            SynthParams pl;
            pl.text = "Hello world. Hello world. Hello world. Hello world. Hello world. Hello world. "
                      "Hello world. Hello world. Hello world. Hello world. Hello world. Hello world. Hello world.";
            pl.instruct = "cheerful";
            pl.max_new_frames = 2;
            pl.seed = 1234;
            pl.trim_silence = false;
            if (!check_golden("long_style", pl, 0.8, 0.3)) return 1;
        }
        // Podcast: two ordered reference speakers, concatenated AudioVAE prompt and canonical dialogue.
        {
            std::vector<float> p1, p2;
            int sr1 = 0, sr2 = 0;
            if (!read_wav_f32_mono(std::string(MING_GOLDEN_DIR) + "/spk_fixture.wav", p1, sr1) ||
                !read_wav_f32_mono(std::string(MING_GOLDEN_DIR) + "/spk_fixture2.wav", p2, sr2)) {
                std::fprintf(stderr, "cannot read tiny podcast fixtures\n");
                return 1;
            }
            SynthParams pp;
            pp.text = "speaker_1: Hello world.\nspeaker_2: Hi there.";
            pp.seed = 1235;
            pp.trim_silence = false;
            pp.references = {{p1.data(), (int) p1.size(), sr1, "Some prompt transcript."},
                             {p2.data(), (int) p2.size(), sr2, "Another transcript."}};
            if (!check_golden("podcast", pp, 0.8, 0.3)) return 1;
            SynthParams bad = pp;
            bad.references.resize(1);
            SynthOutput bo;
            if (rt.synthesize(bad, encode, bo, [] { return false; }, err)) {
                std::fprintf(stderr, "tiny podcast accepted a single reference\n");
                return 1;
            }
        }
        if (out.frames != gsteps || out.pcm.size() != (size_t) out.frames * 3528) {
            std::fprintf(stderr, "tiny voice_design bad output shape\n");
            return 1;
        }
        if (first_cos < 0.9 || env_cos < 0.85) {
            std::fprintf(stderr, "tiny voice_design drifted (first %.4f env %.4f)\n", first_cos, env_cos);
            return 1;
        }
        return 0;
    }
    // Validate the contract's pinned token ids.
    {
        const char* names[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
                               "<|vision_pad|>", "<audioPatch>", "<audio>"};
        const int want[] = {151643, 151644, 151645, 151652, 151653, 151654, 151705, 151706};
        for (int i = 0; i < 8; ++i) {
            std::vector<int32_t> ids;
            if (!encode(names[i], ids, err) || ids.size() != 1 || ids[0] != want[i]) {
                std::fprintf(stderr, "tokenizer contract: %s\n", names[i]);
                return 1;
            }
        }
    }
    // Text frontend parity against the Python split_text golden (max semantic length 24).
    {
        std::ifstream jf2(std::string(MING_GOLDEN_DIR) + "/frontend.json", std::ios::binary);
        jf2.seekg(0, std::ios::end);
        std::string js((size_t) jf2.tellg(), '\0');
        jf2.seekg(0);
        jf2.read(js.data(), (std::streamsize) js.size());
        basalt::core::Json fj;
        if (!basalt::core::parse_json(js.data(), js.size(), fj, err)) {
            std::fprintf(stderr, "cannot parse frontend golden: %s\n", err.c_str());
            return 1;
        }
        const auto* texts = fj.get("texts");
        const auto* sems = fj.get("sem_lengths");
        const auto* want = fj.get("fragments");
        if (!texts || !sems || !want || texts->items.size() != sems->items.size() ||
            texts->items.size() != want->items.size()) {
            std::fprintf(stderr, "bad frontend golden shape\n");
            return 1;
        }
        for (size_t i = 0; i < texts->items.size(); ++i) {
            const std::string& text = texts->items[i].s;
            if (basalt::models::ming::semantic_length(text) != (size_t) sems->items[i].i64()) {
                std::fprintf(stderr, "frontend semantic length differs for case %zu\n", i);
                return 1;
            }
            std::vector<std::string> got;
            if (!basalt::models::ming::split_text(text, 24, got, err)) {
                std::fprintf(stderr, "frontend split_text failed for case %zu: %s\n", i, err.c_str());
                return 1;
            }
            const auto& expected = want->items[i].items;
            bool same = got.size() == expected.size();
            for (size_t k = 0; same && k < got.size(); ++k) same = got[k] == expected[k].s;
            if (!same) {
                std::fprintf(stderr, "frontend fragments differ for case %zu (got %zu want %zu)\n", i, got.size(),
                             expected.size());
                for (size_t k = 0; k < got.size(); ++k) std::fprintf(stderr, "  got[%zu]=%s\n", k, got[k].c_str());
                for (size_t k = 0; k < expected.size(); ++k)
                    std::fprintf(stderr, "  want[%zu]=%s\n", k, expected[k].s.c_str());
                return 1;
            }
        }
        std::printf("frontend golden: %zu cases ok\n", texts->items.size());
    }

    Runtime rt;
    if (!rt.load(pack_path, err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    std::string werr;
    rt.warmup(werr);

    // Speaker encoder parity on the committed 16 kHz fixture (+ Python ONNX reference embedding).
    {
        std::ifstream wf(std::string(MING_GOLDEN_DIR) + "/spk_fixture.wav", std::ios::binary);
        std::string wb((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
        if (wb.size() < 44) { std::fprintf(stderr, "cannot read speaker fixture\n"); return 1; }
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(wb.data());
        uint32_t rate = 0, data_off = 0, data_size = 0, ch = 0, bits = 0, fmt = 0;
        size_t at = 12;
        while (at + 8 <= wb.size()) {
            const uint8_t* cid = pb + at;
            uint32_t sz = (uint32_t) pb[at + 4] | ((uint32_t) pb[at + 5] << 8) | ((uint32_t) pb[at + 6] << 16) |
                          ((uint32_t) pb[at + 7] << 24);
            if (std::memcmp(cid, "fmt ", 4) == 0 && at + 24 <= wb.size()) {
                fmt = (uint32_t) pb[at + 8] | ((uint32_t) pb[at + 9] << 8);
                ch = (uint32_t) pb[at + 10] | ((uint32_t) pb[at + 11] << 8);
                rate = (uint32_t) pb[at + 12] | ((uint32_t) pb[at + 13] << 8) | ((uint32_t) pb[at + 14] << 16) |
                       ((uint32_t) pb[at + 15] << 24);
                bits = (uint32_t) pb[at + 22] | ((uint32_t) pb[at + 23] << 8);
            } else if (std::memcmp(cid, "data", 4) == 0) {
                data_off = at + 8;
                data_size = sz;
            }
            at += 8u + sz + (sz & 1u);
        }
        if (fmt != 3 || ch != 1 || bits != 32 || !data_off || data_off + data_size > wb.size()) {
            std::fprintf(stderr, "unexpected speaker fixture wav format\n");
            return 1;
        }
        std::vector<float> pcm(data_size / 4);
        std::memcpy(pcm.data(), pb + data_off, data_size);
        std::vector<float> emb;
        if (!rt.speaker_embedding(pcm.data(), (int) pcm.size(), (int) rate, emb, err)) {
            std::fprintf(stderr, "speaker_embedding: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> expected;
        if (!read_f32(std::string(MING_GOLDEN_DIR) + "/spk_fixture_emb.f32", expected) || expected.size() != 192) {
            std::fprintf(stderr, "cannot read speaker fixture embedding\n");
            return 1;
        }
        const double cos = cosine(emb, expected);
        std::printf("speaker fixture cosine vs python: %.6f (our %.5f %.5f %.5f vs %.5f %.5f %.5f)\n", cos,
                    emb[0], emb[1], emb[2], expected[0], expected[1], expected[2]);
        if (cos < 0.9999) { std::fprintf(stderr, "speaker embedding differs\n"); return 1; }
        std::vector<float> long_pcm;
        for (int r = 0; r < 3; ++r) long_pcm.insert(long_pcm.end(), pcm.begin(), pcm.end());
        std::vector<float> emb_long, expected_long;
        if (!rt.speaker_embedding(long_pcm.data(), (int) long_pcm.size(), (int) rate, emb_long, err) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/spk_fixture_long_emb.f32", expected_long) ||
            expected_long.size() != 192) {
            std::fprintf(stderr, "speaker long fixture failed\n");
            return 1;
        }
        const double cos_long = cosine(emb_long, expected_long);
        std::printf("speaker long (multi-segment) cosine vs python: %.6f\n", cos_long);
        if (cos_long < 0.999) { std::fprintf(stderr, "speaker long embedding differs\n"); return 1; }
    }

    // AudioVAE encoder parity on the Python-reference fixture (waveform + posterior noise -> latent).
    {
        std::vector<float> vae_wav, vae_noise, vae_ref, vae_lat;
        if (!read_f32(std::string(MING_GOLDEN_DIR) + "/audio_vae_waveform.f32", vae_wav) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/audio_vae_noise.f32", vae_noise) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/audio_vae_latent.f32", vae_ref)) {
            std::fprintf(stderr, "cannot read audio_vae fixtures\n");
            return 1;
        }
        if (!rt.encode_waveform(vae_wav.data(), (int) vae_wav.size(), vae_noise.data(), (int) vae_noise.size(),
                                vae_lat, err)) {
            std::fprintf(stderr, "encode_waveform: %s\n", err.c_str());
            return 1;
        }
        const double c = cosine(vae_lat, vae_ref);
        std::printf("audio_vae encoder latent cosine vs python: %.6f (len %zu/%zu)\n", c, vae_lat.size(),
                    vae_ref.size());
        if (vae_lat.size() != vae_ref.size() || c < 0.99) {
            std::fprintf(stderr, "audio_vae encoder drifted\n");
            return 1;
        }
    }

    // Reference-audio voice clone parity (Python golden: front-padded audio_vae waveform,
    // transcript "Some prompt transcript.", CAM++ speaker embedding, seed 1895, 12 steps).
    {
        std::vector<float> vae_wav, vae_noise, prompt_ref, spk_ref, lat_ref;
        if (!read_f32(std::string(MING_GOLDEN_DIR) + "/audio_vae_waveform.f32", vae_wav) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/audio_vae_noise.f32", vae_noise) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/clone_prompt_latent.f32", prompt_ref) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/clone_spk.f32", spk_ref) ||
            !read_f32(std::string(MING_GOLDEN_DIR) + "/clone_latents.f32", lat_ref)) {
            std::fprintf(stderr, "cannot read clone fixtures\n");
            return 1;
        }
        std::vector<float> padded(vae_wav.size() + 1764, 0.f);
        std::memcpy(padded.data() + 1764, vae_wav.data(), vae_wav.size() * 4);
        std::vector<float> prompt_lat, spk;
        if (!rt.encode_waveform(padded.data(), (int) padded.size(), vae_noise.data(), (int) vae_noise.size(),
                                prompt_lat, err)) {
            std::fprintf(stderr, "clone prompt encode: %s\n", err.c_str());
            return 1;
        }
        const double cprompt = cosine(prompt_lat, prompt_ref);
        std::printf("clone prompt latent cosine vs python: %.6f\n", cprompt);
        if (cprompt < 0.99) { std::fprintf(stderr, "clone prompt latent drifted\n"); return 1; }
        if (!rt.speaker_embedding(vae_wav.data(), (int) vae_wav.size(), 44100, spk, err)) {
            std::fprintf(stderr, "clone speaker_embedding: %s\n", err.c_str());
            return 1;
        }
        const double cspk = cosine(spk, spk_ref);
        std::printf("clone speaker embedding (44.1k resample) cosine vs python: %.6f\n", cspk);
        if (cspk < 0.999) { std::fprintf(stderr, "clone speaker embedding drifted\n"); return 1; }

        SynthParams pc;
        pc.text = "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer.";
        pc.language = "Auto";
        pc.max_new_frames = 12;
        pc.seed = 1895;
        pc.trim_silence = false;
        pc.reference_pcm = vae_wav.data();
        pc.reference_samples = (int) vae_wav.size();
        pc.reference_rate = 44100;
        pc.reference_transcript = "Some prompt transcript.";
        SynthOutput oc;
        if (!rt.synthesize(pc, encode, oc, [] { return false; }, err)) {
            std::fprintf(stderr, "clone synthesize: %s\n", err.c_str());
            return 1;
        }
        const int gref_steps = (int) (lat_ref.size() / 64);
        const int ccmp = std::min(oc.frames, gref_steps);
        double cworst = 1.0, cfirst = 0.0;
        for (int k = 0; k < ccmp; ++k) {
            std::vector<float> a(oc.latents.begin() + (size_t) k * 64, oc.latents.begin() + (size_t) (k + 1) * 64);
            std::vector<float> b(lat_ref.begin() + (size_t) k * 64, lat_ref.begin() + (size_t) (k + 1) * 64);
            const double c = cosine(a, b);
            if (k == 0) cfirst = c;
            if (k < 4) std::printf("  clone step %d cosine %.4f\n", k, c);
            if (c < cworst) cworst = c;
        }
        std::printf("clone golden: frames=%d/%d first_cos=%.4f worst=%.4f\n", oc.frames, gref_steps, cfirst, cworst);
        if (oc.frames <= 0 || oc.pcm.size() != (size_t) oc.frames * 3528 || cfirst < 0.9 || cworst < 0.25) {
            std::fprintf(stderr, "clone drifted from python\n");
            return 1;
        }

        // x-vector-only clone (no transcript): CAM++ speaker row, no acoustic prompt.
        SynthParams px = pc;
        px.reference_transcript.clear();
        px.max_new_frames = 6;
        SynthOutput ox;
        if (!rt.synthesize(px, encode, ox, [] { return false; }, err)) {
            std::fprintf(stderr, "x-vector clone synthesize: %s\n", err.c_str());
            return 1;
        }
        if (ox.frames <= 0 || ox.pcm.size() != (size_t) ox.frames * 3528) {
            std::fprintf(stderr, "x-vector clone bad output\n");
            return 1;
        }
        double e2 = 0;
        for (float v : ox.pcm) e2 += (double) v * (double) v;
        const double rms = std::sqrt(e2 / (double) ox.pcm.size());
        std::printf("x-vector clone: frames=%d rms=%.5f\n", ox.frames, rms);
        if (rms < 1e-4) { std::fprintf(stderr, "x-vector clone produced silence\n"); return 1; }
    }

    const std::string text =
        "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer.";
    SynthParams p;
    p.text = text;
    p.language = "Auto";
    p.max_new_frames = 1000;
    p.seed = 1895;
    p.trim_silence = false;
    SynthOutput out;
    const auto t0 = std::chrono::steady_clock::now();
    if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
        std::fprintf(stderr, "synthesize: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("ming_runtime_test: frames=%d pcm=%zu rate=%d time=%.1fms\n", out.frames, out.pcm.size(),
                out.sample_rate, ms);
    if (out.frames <= 0 || out.pcm.size() != (size_t) out.frames * 3528) {
        std::fprintf(stderr, "bad output shape\n");
        return 1;
    }

    // Compare with the Python-reference golden case (steps, latents, waveform).
    const std::string golden_dir = MING_GOLDEN_DIR;
    std::vector<float> wav1;
    if (!read_f32(golden_dir + "/generate_wav1.f32", wav1)) {
        std::fprintf(stderr, "cannot read golden wav\n");
        return 1;
    }
    std::vector<float> glat;
    if (!read_f32(golden_dir + "/generate_latents.f32", glat)) {
        std::fprintf(stderr, "cannot read golden latents\n");
        return 1;
    }
    const int gsteps = (int) (glat.size() / 64);
    double worst = 1.0;
    int worst_step = 0;
    int early_bad = 0;
    for (int k = 0; k < std::min(out.frames, gsteps); ++k) {
        std::vector<float> a(out.latents.begin() + (size_t) k * 64, out.latents.begin() + (size_t) (k + 1) * 64);
        std::vector<float> b(glat.begin() + (size_t) k * 64, glat.begin() + (size_t) (k + 1) * 64);
        const double c = cosine(a, b);
        if (k < 12) std::printf("  step %d cosine %.4f\n", k, c);
        if (k < 10 && c < 0.9) ++early_bad;
        if (c < worst) { worst = c; worst_step = k; }
    }
    const auto env_out = rms_envelope(out.pcm, 1764);
    const auto env_gold = rms_envelope(wav1, 1764);
    const double env_cos = cosine_d(env_out, env_gold);
    std::printf("ming golden: frames=%d (golden %d) wav_env_cos=%.6f worst_step=%d cos=%.4f pcm_len=%zu/%zu\n",
                out.frames, gsteps, env_cos, worst_step, worst, out.pcm.size(), wav1.size());
    if (std::abs(out.frames - gsteps) > 4) {
        std::fprintf(stderr, "frame count drifted from golden\n");
        return 1;
    }
    if (early_bad > 0) {
        std::fprintf(stderr, "opening steps drifted from golden\n");
        return 1;
    }
    if (worst < 0.25 || env_cos < 0.75) {
        std::fprintf(stderr, "audio drifted (worst %.6f envelope %.6f)\n", worst, env_cos);
        return 1;
    }
    // Long CJK text: frontend splits into two fragments; later fragments anchor to the first waveform.
    {
        const std::string sent = "\xe4\xbb\x8a\xe5\xa4\xa9\xe5\xa4\xa9\xe6\xb0\x94\xe5\xbe\x88\xe5\xa5\xbd\xe3\x80\x82";
        std::string long_text;
        for (int i = 0; i < 9; ++i) long_text += sent;
        if (basalt::models::ming::text_chunk_budget(long_text) != 50) {
            std::fprintf(stderr, "unexpected chunk budget\n");
            return 1;
        }
        std::vector<std::string> frags;
        if (!basalt::models::ming::split_text(long_text, 50, frags, err) || frags.size() < 2) {
            std::fprintf(stderr, "long text did not split\n");
            return 1;
        }
        SynthParams pl = p;
        pl.text = long_text;
        pl.max_new_frames = 4;
        pl.trim_silence = false;
        SynthOutput ol;
        const auto tl = std::chrono::steady_clock::now();
        if (!rt.synthesize(pl, encode, ol, [] { return false; }, err)) {
            std::fprintf(stderr, "multi-fragment synthesize: %s\n", err.c_str());
            return 1;
        }
        const double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl).count();
        std::printf("multi-fragment: fragments=%zu frames=%d pcm=%zu time=%.1fms\n", frags.size(), ol.frames,
                    ol.pcm.size(), ms2);
        if (ol.frames != (int) frags.size() * 4 || ol.pcm.size() != (size_t) ol.frames * 3528 ||
            ol.latents.size() != (size_t) ol.frames * 64) {
            std::fprintf(stderr, "multi-fragment shape differs\n");
            return 1;
        }
    }

    if (const char* dump = argc > 2 ? argv[2] : nullptr; dump && *dump) {
        std::ofstream df(dump, std::ios::binary);
        df.write(reinterpret_cast<const char*>(out.pcm.data()), (std::streamsize) (out.pcm.size() * 4));
    }
    return 0;
}
