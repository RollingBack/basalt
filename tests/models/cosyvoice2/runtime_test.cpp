// tests/models/cosyvoice2/runtime_test.cpp - end-to-end CosyVoice2 synthesis parity against the reference golden:
// zero-shot prompt audio (native 24 kHz bin) + golden text tokens -> speech tokens, mel and 24 kHz waveform.
// The pack comes from BASALT_COSYVOICE2_PACK (missing: skip 77).
#include "basalt/core/model_file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/cosyvoice2/runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string g_dir = COSYVOICE2_GOLDEN_DIR;
int failures = 0;

std::vector<float> read_bin(const char* name) {
    const std::string p = g_dir + "/" + name;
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
    FILE* f = fopen((g_dir + "/" + name).c_str(), "rb");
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

int main(int argc, char** argv) {
    using namespace basalt::models::cosyvoice2;
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool use_cuda = mode == "cuda";
    const bool cpu_slots = mode == "cpu_slots";
    const bool cuda_slots = mode == "cuda_slots";
    if (use_cuda || cuda_slots) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            std::printf("cosyvoice2_runtime_test: no CUDA device, skipping\n");
            return 77;
        }
    }
    const char* pack = std::getenv("BASALT_COSYVOICE2_PACK");
    if (!pack) {
        std::printf("cosyvoice2_runtime_test: BASALT_COSYVOICE2_PACK is not set, skipping\n");
        return 77;
    }
    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(pack, err) || !file.load_meta(err)) {
        std::printf("cosyvoice2_runtime_test: model file unavailable (%s), skipping\n", err.c_str());
        return 77;
    }
    std::vector<uint8_t> vj, tj, mer, tok_cfg;
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(file.range("tokenizer/token_type.json"), tj, err) ||
        !basalt::core::read_range(file.range("tokenizer/merges.txt"), mer, err) ||
        !basalt::core::read_range(file.range("tokenizer/tokenizer.json"), tok_cfg, err)) {
        std::printf("cosyvoice2_runtime_test: tokenizer unavailable (%s), skipping\n", err.c_str());
        return 77;
    }
    basalt::program::Tokenizer tok;
    tok.set_pretokenize(&basalt::program::tokenizer::pretok_qwen2);
    if (!tok.load(std::string_view((const char*) vj.data(), vj.size()),
                  std::string_view((const char*) mer.data(), mer.size()),
                  std::string_view((const char*) tj.data(), tj.size()), err)) {
        std::printf("cosyvoice2_runtime_test: tokenizer load failed (%s)\n", err.c_str());
        return 1;
    }
    const bool pack_nfc = std::string_view((const char*) tok_cfg.data(), tok_cfg.size())
                              .find("\"normalizer\": \"nfc\"") != std::string_view::npos;
    tok.set_nfc(pack_nfc);
    std::mutex encode_mu;
    TextEncode encode = [&](const std::string& text, std::vector<int32_t>& ids, std::string& e) -> bool {
        std::lock_guard<std::mutex> lk(encode_mu);
        std::vector<basalt::program::Tokenizer::Span> spans;
        std::vector<size_t> cuts;
        return tok.encode(text, true, spans, cuts, ids, e);
    };

    const std::string text = "你好，世界。这是一段用于测试的语音合成中文文本，请清晰地读出来。";
    const std::string prompt_text = "希望你以后能够做得比我还好哟。";
    const std::vector<int32_t> want_text_tokens = read_json_ints("mi_tokens.json", "text");
    const std::vector<int32_t> want_prompt_tokens = read_json_ints("mi_tokens.json", "prompt_text");
    const std::vector<int32_t> want_tokens = read_json_ints("golden.json", "gen_tokens");
    const std::vector<float> prompt_pcm = read_bin("frontend_audio24.f32.bin");   // native 24 kHz prompt

    std::vector<int32_t> text_tokens, prompt_tokens;
    if (!encode(text, text_tokens, err) || !encode(prompt_text, prompt_tokens, err)) {
        std::printf("cosyvoice2_runtime_test: tokenizer encode failed (%s)\n", err.c_str());
        return 1;
    }
    if (text_tokens != want_text_tokens || prompt_tokens != want_prompt_tokens) {
        std::printf("FAIL tokenizer: text %zu/%zu prompt %zu/%zu\n", text_tokens.size(), want_text_tokens.size(),
                    prompt_tokens.size(), want_prompt_tokens.size());
        return 1;
    }
    std::printf("ok   tokenizer: text %zu tokens, prompt %zu tokens\n", text_tokens.size(), prompt_tokens.size());

    Runtime rt;
    if (!rt.load(pack, err)) {
        std::printf("cosyvoice2_runtime_test: pack unavailable (%s), skipping\n", err.c_str());
        return 77;
    }

    SynthParams params;
    params.text = text;
    params.prompt_text = prompt_text;
    params.prompt_pcm = prompt_pcm.data();
    params.prompt_samples = (int) prompt_pcm.size();
    params.prompt_rate = 24000;
    params.seed = 1986;
    params.debug_capture = true;

    if (cpu_slots) {
        // Two adapter-style CPU fallback slots share one Runtime and the global CPU pool. A short
        // generation is enough to expose lost or crossed pool work without paying for the full golden audio.
        params.max_new_tokens = 16;
        params.debug_capture = false;
        SynthOutput out0, out1;
        std::string err0, err1;
        bool ok0 = false, ok1 = false;
        std::thread t0([&] { ok0 = rt.synthesize(params, encode, out0, StopPoll(), err0); });
        std::thread t1([&] { ok1 = rt.synthesize(params, encode, out1, StopPoll(), err1); });
        t0.join();
        t1.join();
        if (!ok0) { std::printf("FAIL cpu_slots slot 0: %s\n", err0.c_str()); ++failures; }
        if (!ok1) { std::printf("FAIL cpu_slots slot 1: %s\n", err1.c_str()); ++failures; }
        if (ok0 && ok1) {
            if (out0.speech_tokens != out1.speech_tokens) {
                std::printf("FAIL cpu_slots: slots disagree on %zu vs %zu tokens\n", out0.speech_tokens.size(),
                            out1.speech_tokens.size());
                ++failures;
            }
            if (out0.mel != out1.mel || out0.pcm != out1.pcm) {
                std::printf("FAIL cpu_slots: slots disagree on mel/pcm\n");
                ++failures;
            }
            const size_t n = std::min(out0.speech_tokens.size(), want_tokens.size());
            if (out0.speech_tokens.size() != 16 || n != 16) {
                std::printf("FAIL cpu_slots: expected 16 tokens, got %zu\n", out0.speech_tokens.size());
                ++failures;
            } else {
                for (size_t i = 0; i < n; ++i) {
                    if (out0.speech_tokens[i] != want_tokens[i]) {
                        std::printf("FAIL cpu_slots: token %zu got %d want %d\n", i, out0.speech_tokens[i],
                                    want_tokens[i]);
                        ++failures;
                        break;
                    }
                }
            }
            if (!failures) std::printf("ok   cpu_slots: two concurrent CPU fallback slots match\n");
        }
        std::printf(failures ? "cosyvoice2_runtime_test: %d FAILURES\n" : "cosyvoice2_runtime_test: cpu slots ok\n",
                    failures);
        return failures ? 1 : 0;
    }

    if (cuda_slots) {
        // Two adapter-style CUDA slots share one Runtime, device pool and cuBLAS forwarders while using
        // different sequence lengths; this is where per-call kernel configuration races would surface.
        params.debug_capture = false;
        SynthParams short_params = params, long_params = params;
        short_params.max_new_tokens = 16;
        long_params.max_new_tokens = 32;
        SynthOutput out_short, out_long;
        std::string err_short, err_long;
        bool ok_short = false, ok_long = false;
        std::thread t0([&] { ok_short = rt.synthesize_cuda(short_params, encode, out_short, StopPoll(), err_short); });
        std::thread t1([&] { ok_long = rt.synthesize_cuda(long_params, encode, out_long, StopPoll(), err_long); });
        t0.join();
        t1.join();
        if (!ok_short) { std::printf("FAIL cuda_slots short: %s\n", err_short.c_str()); ++failures; }
        if (!ok_long) { std::printf("FAIL cuda_slots long: %s\n", err_long.c_str()); ++failures; }
        if (ok_short && ok_long) {
            if (out_short.speech_tokens.size() != 16 || out_long.speech_tokens.size() != 32) {
                std::printf("FAIL cuda_slots: expected 16/32 tokens, got %zu/%zu\n", out_short.speech_tokens.size(),
                            out_long.speech_tokens.size());
                ++failures;
            }
            if (out_long.speech_tokens.size() >= out_short.speech_tokens.size()) {
                for (size_t i = 0; i < out_short.speech_tokens.size(); ++i) {
                    if (out_long.speech_tokens[i] != out_short.speech_tokens[i]) {
                        std::printf("FAIL cuda_slots: token %zu differs between slots\n", i);
                        ++failures;
                        break;
                    }
                }
            }
            const size_t n = std::min(out_short.speech_tokens.size(), want_tokens.size());
            for (size_t i = 0; i < n; ++i) {
                if (out_short.speech_tokens[i] != want_tokens[i]) {
                    std::printf("FAIL cuda_slots: token %zu got %d want %d\n", i, out_short.speech_tokens[i],
                                want_tokens[i]);
                    ++failures;
                    break;
                }
            }
        }
        if (!failures) std::printf("ok   cuda_slots: two concurrent CUDA slots match\n");
        std::printf(failures ? "cosyvoice2_runtime_test: %d FAILURES\n" : "cosyvoice2_runtime_test: cuda slots ok\n",
                    failures);
        return failures ? 1 : 0;
    }

    SynthOutput out;
    const bool ok = use_cuda ? rt.synthesize_cuda(params, encode, out, StopPoll(), err)
                             : rt.synthesize(params, encode, out, StopPoll(), err);
    if (!ok) {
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
