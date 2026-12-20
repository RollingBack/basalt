// Qwen3-TTS 12Hz runtime test: tokenizes each prompt from the pack, runs Talker + code predictor + codec
// decoder, and checks the five released checkpoints (0.6B/1.7B Base, CustomVoice and 1.7B VoiceDesign)
// against Python-reference goldens, plus a non-24kHz reference-audio resample smoke.
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/core/model_file.hpp"
#include "basalt/core/resample.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/qwen3tts/pack.hpp"
#include "models/qwen3tts/runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using basalt::models::qwen3tts::Runtime;
using basalt::models::qwen3tts::SynthOutput;
using basalt::models::qwen3tts::SynthParams;
using basalt::models::qwen3tts::TextEncode;

struct GoldenCase {
    std::string name, text, speaker, language, instruct, reference, reference_transcript, pcm_file;
    int max_frames = 25, reference_rate = 24000;
    std::vector<int32_t> codes;
};

static bool read_bytes(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg());
    f.seekg(0);
    f.read(out.data(), (std::streamsize) out.size());
    return (bool) f;
}

static bool read_f32(const std::string& path, std::vector<float>& out) {
    std::string raw;
    if (!read_bytes(path, raw) || raw.size() % 4) return false;
    out.resize(raw.size() / 4);
    std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

static std::string jstr(const basalt::core::Json& o, const char* key) {
    const auto* v = o.get(key);
    return v && v->is_string() ? v->s : std::string();
}

static int jint(const basalt::core::Json& o, const char* key, int fallback) {
    const auto* v = o.get(key);
    return v && v->is_number() ? (int) v->i64() : fallback;
}

static bool load_case(const basalt::core::Json& cases, const std::string& name, GoldenCase& g, std::string& err) {
    const auto* c = cases.get(name);
    if (!c || !c->is_object()) {
        err = "golden case missing: " + name;
        return false;
    }
    g = {};
    g.name = name;
    g.text = jstr(*c, "text");
    g.speaker = jstr(*c, "speaker");
    g.language = jstr(*c, "language");
    g.instruct = jstr(*c, "instruct");
    g.reference = jstr(*c, "reference");
    g.reference_transcript = jstr(*c, "reference_transcript");
    g.pcm_file = jstr(*c, "pcm");
    g.max_frames = jint(*c, "max_frames", 25);
    g.reference_rate = jint(*c, "reference_rate", 24000);
    const auto* codes = c->get("codes");
    if (!codes || !codes->is_array()) {
        err = "golden case " + name + ": no codes";
        return false;
    }
    for (const auto& frame : codes->items) {
        if (!frame.is_array()) {
            err = "golden case " + name + ": a code frame is not an array";
            return false;
        }
        for (const auto& v : frame.items) g.codes.push_back((int32_t) v.i64());
    }
    return true;
}

static bool check_case(Runtime& rt, const TextEncode& encode, const GoldenCase& g, const std::string& dir) {
    SynthParams p;
    p.text = g.text;
    p.speaker = g.speaker;
    p.language = g.language;
    p.instruct = g.instruct;
    p.max_new_frames = g.max_frames;
    p.temperature = 0.f;
    p.top_k = 50;
    p.top_p = 1.f;
    p.repetition_penalty = 1.05f;
    std::vector<float> ref;
    if (!g.reference.empty()) {
        if (!read_f32(dir + "/" + g.reference, ref)) {
            std::fprintf(stderr, "  %-18s cannot read reference %s\n", g.name.c_str(), g.reference.c_str());
            return false;
        }
        p.reference_pcm = ref.data();
        p.reference_samples = (int) ref.size();
        p.reference_rate = g.reference_rate;
        p.reference_transcript = g.reference_transcript;
    }
    SynthOutput out;
    std::string err;
    if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
        std::fprintf(stderr, "  %-18s synthesize: %s\n", g.name.c_str(), err.c_str());
        return false;
    }
    const int groups = rt.num_groups();
    if (out.frames * groups != (int) g.codes.size() || out.frames <= 0) {
        std::fprintf(stderr, "  %-18s got %d frames (%zu codes), expected %zu codes\n", g.name.c_str(), out.frames,
                     out.codes.size(), g.codes.size());
        return false;
    }
    for (size_t i = 0; i < g.codes.size(); ++i) {
        if (out.codes[i] != g.codes[i]) {
            std::fprintf(stderr, "  %-18s frame %zu code %d: got %d, expected %d\n", g.name.c_str(), i / (size_t) groups,
                         (int) (i % (size_t) groups), out.codes[i], g.codes[i]);
            return false;
        }
    }
    if (out.pcm.size() != (size_t) out.frames * 1920 || out.sample_rate != 24000) {
        std::fprintf(stderr, "  %-18s bad pcm shape %zu at %d Hz\n", g.name.c_str(), out.pcm.size(), out.sample_rate);
        return false;
    }
    std::vector<float> golden;
    if (!read_f32(dir + "/" + g.pcm_file, golden) || out.pcm.size() != golden.size()) {
        std::fprintf(stderr, "  %-18s golden pcm %s missing or wrong length\n", g.name.c_str(), g.pcm_file.c_str());
        return false;
    }
    double maxdiff = 0.0;
    for (size_t i = 0; i < golden.size(); ++i)
        maxdiff = std::max(maxdiff, (double) std::fabs(out.pcm[i] - golden[i]));
    if (maxdiff > 1e-3) {
        std::fprintf(stderr, "  %-18s pcm differs from %s: max|diff|=%.8f\n", g.name.c_str(), g.pcm_file.c_str(),
                     maxdiff);
        return false;
    }
    std::printf("  %-18s frames=%2d pcm=%6zu max|diff|=%.8f ok\n", g.name.c_str(), out.frames, out.pcm.size(), maxdiff);
    return true;
}

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_QWEN3TTS_PACK");
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "qwen3tts_runtime_test: skip (BASALT_QWEN3TTS_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "qwen3tts_runtime_test: skip (no GPU)\n");
        return 77;
    }
    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(pack_path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    basalt::models::qwen3tts::Pack qp;
    if (!qp.open(pack_path, err)) {
        std::fprintf(stderr, "pack: %s\n", err.c_str());
        return 1;
    }
    const std::string model_type = qp.model_type;
    const auto* size_json = qp.config.get("tts_model_size");
    const std::string model_size = size_json && size_json->is_string() ? size_json->s : std::string();

    std::vector<uint8_t> vj, tj, mer, tokj;
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(file.range("tokenizer/token_type.json"), tj, err) ||
        !basalt::core::read_range(file.range("tokenizer/merges.txt"), mer, err) ||
        !basalt::core::read_range(file.range("tokenizer/tokenizer.json"), tokj, err)) {
        std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
        return 1;
    }
    basalt::program::Tokenizer tok;
    tok.set_pretokenize(&basalt::program::tokenizer::pretok_qwen35);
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
    Runtime rt;
    if (!rt.load(pack_path, err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    const std::string dir = QWEN3TTS_GOLDEN_DIR;
    std::string js;
    if (!read_bytes(dir + "/golden_cases.json", js)) {
        std::fprintf(stderr, "cannot read golden_cases.json in %s\n", dir.c_str());
        return 1;
    }
    basalt::core::Json root;
    if (!basalt::core::parse_json(js.data(), js.size(), root, err)) {
        std::fprintf(stderr, "golden_cases.json: %s\n", err.c_str());
        return 1;
    }
    const auto* cases = root.get("cases");
    if (!cases || !cases->is_object()) {
        std::fprintf(stderr, "golden_cases.json: no cases\n");
        return 1;
    }
    std::vector<std::string> names;
    std::string prefix = model_size == "0b6" ? "06b" : (model_size == "1b7" ? "17b" : "");
    if (prefix.empty()) {
        std::fprintf(stderr, "qwen3tts_runtime_test: unknown tts_model_size '%s'\n", model_size.c_str());
        return 1;
    }
    if (model_type == "base") {
        names = {prefix + "_base_xvec", prefix + "_base_icl"};
    } else if (model_type == "custom_voice") {
        names = model_size == "0b6" ? std::vector<std::string>{"06b_cv_zh", "06b_cv_ins_ignored"}
                                    : std::vector<std::string>{"17b_cv_zh", "17b_cv_ins"};
    } else if (model_type == "voice_design") {
        names = {"17b_vd"};
    } else {
        std::fprintf(stderr, "qwen3tts_runtime_test: unknown model type '%s'\n", model_type.c_str());
        return 1;
    }
    std::printf("qwen3tts_runtime_test: %s %s\n", model_type.c_str(), model_size.c_str());
    int failures = 0;
    for (const auto& name : names) {
        GoldenCase g;
        if (!load_case(*cases, name, g, err) || !check_case(rt, encode, g, dir)) ++failures;
    }
    if (model_type == "base" && failures == 0) {
        std::vector<float> ref;
        if (!read_f32(dir + "/golden_full.f32", ref)) {
            std::fprintf(stderr, "  resample 48k smoke: cannot read reference\n");
            ++failures;
        } else {
            std::vector<float> ref48 = basalt::core::resample_audio(ref.data(), (int) ref.size(), 24000, 48000);
            SynthParams p;
            p.text = "Hello.";
            p.language = "English";
            p.max_new_frames = 4;
            p.temperature = 0.f;
            p.top_k = 50;
            p.top_p = 1.f;
            p.repetition_penalty = 1.05f;
            p.reference_pcm = ref48.data();
            p.reference_samples = (int) ref48.size();
            p.reference_rate = 48000;
            SynthOutput out;
            if (!rt.synthesize(p, encode, out, [] { return false; }, err) || out.frames <= 0 || out.pcm.empty()) {
                std::fprintf(stderr, "  resample 48k smoke: %s\n", err.c_str());
                ++failures;
            } else {
                std::printf("  resample-48k       frames=%2d pcm=%6zu ok\n", out.frames, out.pcm.size());
            }
        }
    }
    return failures ? 1 : 0;
}
