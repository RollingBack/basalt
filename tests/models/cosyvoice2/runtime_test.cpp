// tests/models/cosyvoice2/runtime_test.cpp - end-to-end CosyVoice2 synthesis parity against the reference golden:
// zero-shot prompt audio (native 24 kHz bin) + golden text tokens -> speech tokens, mel and 24 kHz waveform.
// The pack comes from BASALT_COSYVOICE2_PACK (missing: skip 77).
#include "models/cosyvoice2/runtime.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

std::string g_dir = COSYVOICE2_GOLDEN_DIR;
int failures = 0;

std::vector<float> read_bin(const char* name) {
    const std::string p = g_dir + "\\" + name;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) {
        std::printf("FAIL missing %s\n", p.c_str());
        std::exit(2);
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t) n);
    if (n > 0 && fread(v.data(), 4, (size_t) n, f) != (size_t) n) std::exit(2);
    fclose(f);
    return v;
}

std::vector<int32_t> read_json_ints(const char* name, const char* key) {
    FILE* f = fopen((g_dir + "\\" + name).c_str(), "rb");
    if (!f) std::exit(2);
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string s((size_t) n, '\0');
    if (n > 0 && fread(s.data(), 1, (size_t) n, f) != (size_t) n) std::exit(2);
    fclose(f);
    std::vector<int32_t> out;
    const size_t key_pos = s.find(key);
    if (key_pos == std::string::npos) return out;
    int depth = 0;
    bool started = false;
    for (size_t p = key_pos + std::string(key).size(); p < s.size(); ++p) {
        const char c = s[p];
        if (c == '[') { ++depth; started = true; continue; }
        if (c == ']') { --depth; if (started && depth == 0) break; continue; }
        if (depth >= 1 && (c == '-' || (c >= '0' && c <= '9'))) {
            char* end = nullptr;
            const long v = std::strtol(s.c_str() + p, &end, 10);
            out.push_back((int32_t) v);
            p = (size_t) (end - s.c_str()) - 1;
        }
    }
    return out;
}

double cosine(const float* a, const float* b, size_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ab += (double) a[i] * (double) b[i];
        aa += (double) a[i] * (double) a[i];
        bb += (double) b[i] * (double) b[i];
    }
    return (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 0.0;
}

void check_f32(const char* what, const std::vector<float>& got, const std::vector<float>& want,
               double cos_gate, double abs_gate) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: length %zu vs %zu\n", what, got.size(), want.size());
        ++failures;
        return;
    }
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) m = std::max(m, (double) std::fabs((double) got[i] - (double) want[i]));
    const double c = cosine(got.data(), want.data(), got.size());
    std::printf("%s %s: n=%zu cos=%.9f maxabs=%.6g\n", (c >= cos_gate && m <= abs_gate) ? "ok  " : "FAIL",
                what, got.size(), c, m);
    if (c < cos_gate || m > abs_gate) ++failures;
}

}  // namespace

int main() {
    using namespace basalt::models::cosyvoice2;
    const char* pack = std::getenv("BASALT_COSYVOICE2_PACK");
    if (!pack) {
        std::printf("cosyvoice2_runtime_test: BASALT_COSYVOICE2_PACK is not set, skipping\n");
        return 77;
    }
    Runtime rt;
    std::string err;
    if (!rt.load(pack, err)) {
        std::printf("cosyvoice2_runtime_test: pack unavailable (%s), skipping\n", err.c_str());
        return 77;
    }

    const std::vector<int32_t> text_tokens = read_json_ints("mi_tokens.json", "text");
    const std::vector<int32_t> prompt_tokens = read_json_ints("mi_tokens.json", "prompt_text");
    const std::vector<int32_t> want_tokens = read_json_ints("golden.json", "gen_tokens");
    const std::vector<float> prompt_pcm = read_bin("frontend_audio24.f32.bin");   // native 24 kHz prompt

    TextEncode encode = [&](const std::string& text, std::vector<int32_t>& ids, std::string& e) -> bool {
        if (text == "TEXT") ids = text_tokens;
        else if (text == "PROMPT_TEXT") ids = prompt_tokens;
        else { e = "runtime_test: unexpected text"; return false; }
        return true;
    };

    SynthParams params;
    params.text = "TEXT";
    params.prompt_text = "PROMPT_TEXT";
    params.prompt_pcm = prompt_pcm.data();
    params.prompt_samples = (int) prompt_pcm.size();
    params.prompt_rate = 24000;
    params.seed = 1986;
    params.debug_capture = true;

    SynthOutput out;
    if (!rt.synthesize(params, encode, out, StopPoll(), err)) {
        std::printf("FAIL synthesize: %s\n", err.c_str());
        return 1;
    }

    if (out.speech_tokens != want_tokens) {
        size_t d = 0;
        while (d < out.speech_tokens.size() && d < want_tokens.size() && out.speech_tokens[d] == want_tokens[d]) ++d;
        std::printf("FAIL speech tokens: n=%zu vs %zu first diff at %zu (got %d want %d)\n", out.speech_tokens.size(),
                    want_tokens.size(), d, d < out.speech_tokens.size() ? out.speech_tokens[d] : -1,
                    d < want_tokens.size() ? want_tokens[d] : -1);
        ++failures;
    } else {
        std::printf("ok   speech tokens: %zu exact match\n", out.speech_tokens.size());
    }
    check_f32("mel", out.mel, read_bin("mel.f32.bin"), 0.999, 0.5);
    check_f32("audio", out.pcm, read_bin("hift_audio.f32.bin"), 0.99, 0.1);
    check_f32("spk_embedding", out.spk_embedding, read_bin("mi_llm_embedding.f32.bin"), 0.999, 0.05);
    check_f32("prompt_feat", out.prompt_feat, read_bin("mi_prompt_speech_feat.f32.bin"), 0.999, 0.05);
    check_f32("whisper_mel", out.whisper_mel, read_bin("tok_mel128.f32.bin"), 0.999, 0.05);
    check_f32("llm_hidden", out.llm_hidden, read_bin("llm_hidden.f32.bin"), 0.999, 0.5);

    std::printf(failures ? "cosyvoice2_runtime_test: %d FAILURES\n" : "cosyvoice2_runtime_test: end-to-end parity\n",
                failures);
    return failures ? 1 : 0;
}
