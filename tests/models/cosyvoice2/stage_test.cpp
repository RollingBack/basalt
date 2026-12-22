// tests/models/cosyvoice2/nn_test.cpp - stage parity of the native CosyVoice2 networks against the reference
// golden bins. Usage: cosyvoice2_nn_test [campp|sanm|llm|flow|hift|e2e]; the pack comes from
// BASALT_COSYVOICE2_PACK (missing: skip 77).
#include "models/cosyvoice2/model.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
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

std::vector<int32_t> read_json_ints(const char* name, const char* key, int occurrence) {
    // minimal extraction of one integer array from the golden JSON (nested lists included)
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
        if (c == '[') {
            ++depth;
            started = true;
            continue;
        }
        if (c == ']') {
            --depth;
            if (started && depth == 0) break;
            continue;
        }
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

basalt::models::cosyvoice2::Model& model() {
    static basalt::models::cosyvoice2::Model m;
    static bool loaded = false;
    if (!loaded) {
        const char* pack = std::getenv("BASALT_COSYVOICE2_PACK");
        std::string err;
        if (!pack || !m.load(pack, err)) {
            std::printf("cosyvoice2_nn_test: pack unavailable (%s), skipping\n", err.c_str());
            std::exit(77);
        }
        loaded = true;
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt::models::cosyvoice2;
    const std::string stage_arg = argc > 1 ? argv[1] : "all";
    const std::vector<std::string> stage_list = stage_arg == "all"
        ? std::vector<std::string>{"pool_race", "wn_race", "reload_cache", "campp", "sanm", "llm", "flow", "hift_decode"}
        : std::vector<std::string>{stage_arg};
    for (const std::string& stage : stage_list) {
    if (stage == "pool") {
        volatile double sink = 0.0;
        parallel_for(1000000, [&](int64_t i) { sink += (double) (i & 1); });
        std::printf("pool ok: %g\n", (double) sink);
        return 0;
    }
    if (stage == "pool_race") {
        // Adapter CPU fallback runs one synthesize per slot thread; the pool must not let those jobs
        // overwrite each other's shared work state.
        constexpr int64_t n = 200000;
        std::atomic<int64_t> sum0{0}, sum1{0};
        std::thread t0([&] { parallel_for(n, [&](int64_t i) { sum0.fetch_add(i); }); });
        std::thread t1([&] { parallel_for(n, [&](int64_t i) { sum1.fetch_add(2 * i); }); });
        t0.join();
        t1.join();
        const int64_t want0 = n * (n - 1) / 2;
        const int64_t got0 = sum0.load(), got1 = sum1.load();
        bool ok = got0 == want0 && got1 == 2 * want0;
        if (!ok) {
            std::printf("FAIL pool_race: %lld/%lld vs %lld/%lld\n", (long long) got0, (long long) got1,
                        (long long) want0, (long long) 2 * want0);
            return 1;
        }
        std::printf("ok   pool_race: concurrent parallel_for jobs are independent\n");
        if (stage_arg != "all") return 0;
        continue;
    }
    Model& m = model();
    if (stage == "load") {
        std::printf("load ok: %zu gguf bytes, %zu tensors\n", m.bytes.size(), m.pack.tensors.size());
        return 0;
    }
    if (stage == "reload_cache") {
        std::string err;
        const char* name = "sanm.blocks.0.attn.query.weight";
        const TensorInfo* info = m.info(name);
        const float* first = m.wn(name, err);
        if (!info || !first) {
            std::printf("FAIL reload_cache: %s\n", err.c_str());
            return 1;
        }
        const int64_t K = info->shape[0], N = info->shape[1];
        std::vector<float> want(first, first + (size_t) K * N);
        m.transposed[name].assign(4, -1.f);   // a stale cache would survive reload without this poison
        const char* pack = std::getenv("BASALT_COSYVOICE2_PACK");
        if (!m.load(pack, err)) {
            std::printf("FAIL reload_cache: reload: %s\n", err.c_str());
            return 1;
        }
        const float* second = m.wn(name, err);
        bool ok = second != nullptr;
        for (int64_t i = 0; ok && i < (int64_t) want.size(); ++i) ok = second[i] == want[i];
        if (!ok) {
            std::printf("FAIL reload_cache: stale or missing transpose for %s (%s)\n", name, err.c_str());
            return 1;
        }
        std::printf("ok   reload_cache: pack reload drops stale transposed weights\n");
        if (stage_arg != "all") return 0;
        continue;
    }
    if (stage == "wn_race") {
        const char* names[] = {"sanm.blocks.0.attn.query.weight", "sanm.blocks.0.attn.key.weight"};
        const float* pointers[2] = {nullptr, nullptr};
        std::string errors[2];
        std::thread threads[2];
        for (int i = 0; i < 2; ++i) {
            threads[i] = std::thread([&, i] { pointers[i] = m.wn(names[i], errors[i]); });
        }
        for (auto& thread : threads) thread.join();
        bool ok = pointers[0] && pointers[1] && errors[0].empty() && errors[1].empty();
        for (int i = 0; i < 2 && ok; ++i) {
            const TensorInfo* info = m.info(names[i]);
            const float* source = m.w(names[i]);
            const int64_t K = info->shape[0], N = info->shape[1];
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t k = 0; k < K; ++k) {
                    if (pointers[i][(size_t) n * K + k] != source[(size_t) k * N + n]) {
                        std::printf("FAIL wn_race: mismatch in %s at [%lld,%lld]\n", names[i],
                                    (long long) n, (long long) k);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
        }
        if (!ok) {
            std::printf("FAIL wn_race: %s / %s\n", errors[0].c_str(), errors[1].c_str());
            return 1;
        }
        std::printf("ok   wn_race: concurrent transpose is correct\n");
        if (stage_arg != "all") return 0;
        continue;
    }
    if (stage == "weights") {
        for (const char* name : {"campp.xvector.transit1.linear.weight", "campp.xvector.transit2.linear.weight"}) {
            const TensorInfo* t = m.info(name);
            const float* p = m.w(name);
            std::printf("%s: offset=%llu bytes=%llu shape0=%lld first=%.8g %.8g\n", name,
                        (unsigned long long) (t ? t->offset : 0), (unsigned long long) (t ? t->bytes : 0),
                        (long long) (t && !t->shape.empty() ? t->shape[0] : -1), p ? p[0] : 0.f, p ? p[1] : 0.f);
        }
        return 0;
    }

    if (stage == "campp") {
        const std::vector<float> fbank = read_bin("frontend_fbank80.f32.bin");
        const std::vector<float> want = read_bin("mi_llm_embedding.f32.bin");
        std::vector<float> emb;
        std::string err;
        if (!campp_forward(m, fbank.data(), 346, emb, err)) {
            std::printf("FAIL campp: %s\n", err.c_str());
            return 1;
        }
        check_f32("campp_embedding192", emb, want, 0.9999, 0.05);
    } else if (stage == "sanm") {
        const std::vector<float> mel = read_bin("tok_mel128.f32.bin");   // [1, 128, T]
        const int T = 348;
        std::vector<int32_t> tokens;
        std::string err;
        if (!sanm_forward(m, mel.data(), T, tokens, err)) {
            std::printf("FAIL sanm: %s\n", err.c_str());
            return 1;
        }
        const std::vector<int32_t> want = read_json_ints("mi_tokens.json", "llm_prompt_speech_token", 1);
        if (tokens != want) {
            size_t d = 0;
            while (d < tokens.size() && d < want.size() && tokens[d] == want[d]) ++d;
            std::printf("FAIL sanm tokens: n=%zu vs %zu first diff at %zu (got %d want %d)\n", tokens.size(),
                        want.size(), d, d < tokens.size() ? tokens[d] : -1, d < want.size() ? want[d] : -1);
            ++failures;
        } else {
            std::printf("ok   sanm tokens: %zu exact match\n", tokens.size());
        }
    } else if (stage == "llm") {
        const std::vector<int32_t> text = read_json_ints("mi_tokens.json", "text", 1);
        const std::vector<int32_t> prompt = read_json_ints("mi_tokens.json", "prompt_text", 1);
        const std::vector<int32_t> pspeech = read_json_ints("mi_tokens.json", "llm_prompt_speech_token", 1);
        LlmResult res;
        std::string err;
        CudaRng rng;
        rng.seed = 1986;
        rng.draw = 0;
        if (!llm_decode(m, text, prompt, pspeech, 620, rng, res, err)) {
            std::printf("FAIL llm: %s\n", err.c_str());
            return 1;
        }
        const std::vector<int32_t> want = read_json_ints("golden.json", "gen_tokens", 1);
        if (res.tokens != want) {
            size_t d = 0;
            while (d < res.tokens.size() && d < want.size() && res.tokens[d] == want[d]) ++d;
            std::printf("FAIL llm tokens: n=%zu vs %zu first diff at %zu (got %d want %d)\n", res.tokens.size(),
                        want.size(), d, d < res.tokens.size() ? res.tokens[d] : -1, d < want.size() ? want[d] : -1);
            ++failures;
        } else {
            std::printf("ok   llm tokens: %zu exact match\n", res.tokens.size());
        }
        check_f32("llm_hidden", res.hidden, read_bin("llm_hidden.f32.bin"), 0.999, 1.0);
        check_f32("llm_logp0", res.logp0, read_bin("llm_logp_step0.f32.bin"), 0.999, 1.0);
    } else if (stage == "flow") {
        const std::vector<int32_t> pspeech = read_json_ints("mi_tokens.json", "llm_prompt_speech_token", 1);
        const std::vector<int32_t> gen = read_json_ints("golden.json", "gen_tokens", 1);
        const std::vector<float> spk = read_bin("mi_llm_embedding.f32.bin");
        const std::vector<float> pfeat = read_bin("mi_prompt_speech_feat.f32.bin");
        FlowResult res;
        std::string err;
        if (!flow_forward(m, spk.data(), pspeech.data(), (int) pspeech.size(), gen.data(), (int) gen.size(),
                          pfeat.data(), 174, res, err)) {
            std::printf("FAIL flow: %s\n", err.c_str());
            return 1;
        }
        check_f32("flow_spk80", res.spk80, read_bin("flow_spk80.f32.bin"), 0.999, 0.5);
        check_f32("flow_tok_emb", res.tok_emb, read_bin("flow_tok_emb.f32.bin"), 0.999, 0.5);
        check_f32("flow_enc_h", res.enc_h, read_bin("flow_enc_h.f32.bin"), 0.999, 0.5);
        check_f32("flow_mu", res.mu, read_bin("flow_mu.f32.bin"), 0.999, 0.5);
        check_f32("flow_cond", res.cond, read_bin("flow_cond.f32.bin"), 0.999, 0.5);
        check_f32("flow_x0", res.x0, read_bin("flow_x0.f32.bin"), 0.999, 0.5);
        check_f32("flow_tspan", res.tspan, read_bin("flow_tspan.f32.bin"), 0.9999, 0.01);
        check_f32("flow_steps", res.steps, read_bin("flow_steps.f32.bin"), 0.999, 0.5);
        check_f32("flow_mel", res.mel, read_bin("mel.f32.bin"), 0.999, 0.5);
    } else if (stage == "hift_decode") {
        const std::vector<float> mel = read_bin("mel.f32.bin");
        const std::vector<float> source = read_bin("hift_source.f32.bin");
        const int Tm = (int) (mel.size() / 80);
        const int L = (int) source.size();
        HiftResult res;
        std::string err;
        if (!hift_decode(m, mel.data(), Tm, source.data(), L, res, err)) {
            std::printf("FAIL hift_decode: %s\n", err.c_str());
            return 1;
        }
        check_f32("hift_ups0", res.ups[0], read_bin("hift_ups0.f32.bin"), 0.999, 0.5);
        check_f32("hift_ups1", res.ups[1], read_bin("hift_ups1.f32.bin"), 0.999, 0.5);
        check_f32("hift_ups2", res.ups[2], read_bin("hift_ups2.f32.bin"), 0.999, 0.5);
        check_f32("hift_conv_post", res.conv_post, read_bin("hift_conv_post.f32.bin"), 0.999, 0.5);
        check_f32("hift_audio", res.audio, read_bin("hift_audio.f32.bin"), 0.99, 0.1);
    } else if (stage == "hift") {
        const std::vector<float> mel = read_bin("mel.f32.bin");   // [80, Tm]
        const int Tm = (int) (mel.size() / 80);
        CudaRng rng;
        rng.seed = 1986;
        rng.draw = 388;   // CUDA draws consumed by the LLM decode (rng.json: hift_start offset 1552 / 4)
        HiftResult res;
        std::string err;
        if (!hift_forward(m, mel.data(), Tm, rng, res, err)) {
            std::printf("FAIL hift: %s\n", err.c_str());
            return 1;
        }
        check_f32("hift_f0", res.f0, read_bin("hift_f0.f32.bin"), 0.999, 0.5);
        check_f32("hift_rand_ini", res.rand_ini, read_bin("hift_rand_ini.f32.bin"), 0.9999, 0.001);
        check_f32("hift_sine_waves", res.sine_waves, read_bin("hift_sine_waves.f32.bin"), 0.999, 0.5);
        check_f32("hift_sine_uv", res.sine_uv, read_bin("hift_sine_uv.f32.bin"), 0.9999, 0.001);
        check_f32("hift_sine_noise", res.sine_noise, read_bin("hift_sine_noise.f32.bin"), 0.999, 0.5);
        check_f32("hift_source", res.source, read_bin("hift_source.f32.bin"), 0.999, 0.5);
        check_f32("hift_conv_pre", res.conv_pre, read_bin("hift_conv_pre.f32.bin"), 0.999, 0.5);
        check_f32("hift_ups0", res.ups[0], read_bin("hift_ups0.f32.bin"), 0.999, 0.5);
        check_f32("hift_ups1", res.ups[1], read_bin("hift_ups1.f32.bin"), 0.999, 0.5);
        check_f32("hift_ups2", res.ups[2], read_bin("hift_ups2.f32.bin"), 0.999, 1.0);
        check_f32("hift_conv_post", res.conv_post, read_bin("hift_conv_post.f32.bin"), 0.999, 0.5);
        check_f32("hift_audio", res.audio, read_bin("hift_audio.f32.bin"), 0.99, 0.1);
    } else {
        std::printf("unknown stage %s\n", stage.c_str());
        return 2;
    }

    }
    std::printf(failures ? "nn_test(%s): %d FAILURES\n" : "nn_test(%s): stage matches\n", stage_arg.c_str(), failures);
    return failures ? 1 : 0;
}
