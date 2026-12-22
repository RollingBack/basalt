// tests/models/cosyvoice2/cuda_networks_test.cu - CUDA vs CPU parity for the CosyVoice2 CAM++, SANM, Flow and HiFT
// networks on the golden inputs. Skips with 77 when no CUDA device or pack is available.
#include "models/cosyvoice2/model.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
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

void check_f32(const char* what, const std::vector<float>& a, const std::vector<float>& b,
               double cos_gate = 0.999, double abs_gate = 0.5) {
    if (a.size() != b.size()) {
        std::printf("FAIL %s: size %zu vs %zu\n", what, a.size(), b.size());
        ++failures;
        return;
    }
    double ab = 0.0, aa = 0.0, bb = 0.0, m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += (double) a[i] * (double) b[i];
        aa += (double) a[i] * (double) a[i];
        bb += (double) b[i] * (double) b[i];
        m = std::max(m, (double) std::fabs((double) a[i] - (double) b[i]));
    }
    const double c = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 0.0;
    std::printf("%s %s: n=%zu cos=%.9f maxabs=%.6g\n", (c >= cos_gate && m <= abs_gate) ? "ok  " : "FAIL", what,
                a.size(), c, m);
    if (c < cos_gate || m > abs_gate) ++failures;
}

void check_tokens(const char* what, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a != b) {
        size_t d = 0;
        while (d < a.size() && d < b.size() && a[d] == b[d]) ++d;
        std::printf("FAIL %s: n=%zu vs %zu first diff at %zu\n", what, a.size(), b.size(), d);
        ++failures;
    } else {
        std::printf("ok   %s: %zu exact match\n", what, a.size());
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt::models::cosyvoice2;
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("cosyvoice2_cuda_networks_test: no CUDA device, skipping\n");
        return 77;
    }
    const char* pack = std::getenv("BASALT_COSYVOICE2_PACK");
    if (!pack) {
        std::printf("cosyvoice2_cuda_networks_test: BASALT_COSYVOICE2_PACK is not set, skipping\n");
        return 77;
    }
    Model m;
    std::string err;
    if (!m.load(pack, err)) {
        std::printf("cosyvoice2_cuda_networks_test: pack unavailable (%s), skipping\n", err.c_str());
        return 77;
    }
    const std::string stage_arg = argc > 1 ? argv[1] : "all";
    const std::vector<std::string> stages = stage_arg == "all"
        ? std::vector<std::string>{"campp", "sanm", "flow", "hift_decode", "hift_forward"}
        : std::vector<std::string>{stage_arg};

    for (const std::string& stage : stages) {
        if (stage == "campp") {
            const std::vector<float> fbank = read_bin("frontend_fbank80.f32.bin");
            std::vector<float> cpu_emb, gpu_emb;
            if (!campp_forward(m, fbank.data(), 346, cpu_emb, err) ||
                !campp_forward_cuda(m, fbank.data(), 346, gpu_emb, err)) {
                std::printf("FAIL campp: %s\n", err.c_str());
                ++failures;
                continue;
            }
            check_f32("cuda campp_embedding192", gpu_emb, cpu_emb, 0.999, 0.05);
        } else if (stage == "sanm") {
            const std::vector<float> mel = read_bin("tok_mel128.f32.bin");
            std::vector<int32_t> cpu_tokens, gpu_tokens;
            if (!sanm_forward(m, mel.data(), 348, cpu_tokens, err) ||
                !sanm_forward_cuda(m, mel.data(), 348, gpu_tokens, err)) {
                std::printf("FAIL sanm: %s\n", err.c_str());
                ++failures;
                continue;
            }
            check_tokens("cuda sanm tokens", gpu_tokens, cpu_tokens);
        } else if (stage == "flow") {
            const std::vector<float> spk = read_bin("mi_llm_embedding.f32.bin");
            const std::vector<int32_t> pspeech = read_json_ints("mi_tokens.json", "llm_prompt_speech_token");
            const std::vector<int32_t> gen = read_json_ints("golden.json", "gen_tokens");
            const std::vector<float> pfeat = read_bin("mi_prompt_speech_feat.f32.bin");
            const int M1 = (int) (pfeat.size() / 80);
            FlowResult cpu_res, gpu_res;
            if (!flow_forward(m, spk.data(), pspeech.data(), (int) pspeech.size(), gen.data(), (int) gen.size(),
                              pfeat.data(), M1, cpu_res, err) ||
                !flow_forward_cuda(m, spk.data(), pspeech.data(), (int) pspeech.size(), gen.data(), (int) gen.size(),
                                   pfeat.data(), M1, gpu_res, err)) {
                std::printf("FAIL flow: %s\n", err.c_str());
                ++failures;
                continue;
            }
            check_f32("cuda flow_spk80", gpu_res.spk80, cpu_res.spk80);
            check_f32("cuda flow_tok_emb", gpu_res.tok_emb, cpu_res.tok_emb);
            check_f32("cuda flow_enc_h", gpu_res.enc_h, cpu_res.enc_h);
            check_f32("cuda flow_mu", gpu_res.mu, cpu_res.mu);
            check_f32("cuda flow_cond", gpu_res.cond, cpu_res.cond);
            check_f32("cuda flow_x0", gpu_res.x0, cpu_res.x0);
            check_f32("cuda flow_tspan", gpu_res.tspan, cpu_res.tspan, 0.9999, 0.01);
            check_f32("cuda flow_steps", gpu_res.steps, cpu_res.steps);
            check_f32("cuda flow_mel", gpu_res.mel, cpu_res.mel);
        } else if (stage == "hift_decode") {
            const std::vector<float> mel = read_bin("mel.f32.bin");
            const std::vector<float> source = read_bin("hift_source.f32.bin");
            const int Tm = (int) (mel.size() / 80), L = (int) source.size();
            HiftResult cpu_res, gpu_res;
            if (!hift_decode(m, mel.data(), Tm, source.data(), L, cpu_res, err) ||
                !hift_decode_cuda(m, mel.data(), Tm, source.data(), L, gpu_res, err)) {
                std::printf("FAIL hift_decode: %s\n", err.c_str());
                ++failures;
                continue;
            }
            for (int i = 0; i < 3; ++i) {
                const std::string name = "cuda hift_ups" + std::to_string(i);
                check_f32(name.c_str(), gpu_res.ups[i], cpu_res.ups[i]);
            }
            check_f32("cuda hift_conv_post", gpu_res.conv_post, cpu_res.conv_post);
            check_f32("cuda hift_audio", gpu_res.audio, cpu_res.audio, 0.99, 0.1);
        } else if (stage == "hift_forward") {
            const std::vector<float> mel = read_bin("mel.f32.bin");
            const int Tm = (int) (mel.size() / 80);
            CudaRng cpu_rng, gpu_rng;
            cpu_rng.seed = gpu_rng.seed = 1986;
            cpu_rng.draw = gpu_rng.draw = 191;
            HiftResult cpu_res, gpu_res;
            if (!hift_forward(m, mel.data(), Tm, cpu_rng, cpu_res, err) ||
                !hift_forward_cuda(m, mel.data(), Tm, gpu_rng, gpu_res, err)) {
                std::printf("FAIL hift_forward: %s\n", err.c_str());
                ++failures;
                continue;
            }
            check_f32("cuda hift_f0", gpu_res.f0, cpu_res.f0);
            check_f32("cuda hift_rand_ini", gpu_res.rand_ini, cpu_res.rand_ini, 0.9999, 0.001);
            check_f32("cuda hift_sine_waves", gpu_res.sine_waves, cpu_res.sine_waves);
            check_f32("cuda hift_sine_uv", gpu_res.sine_uv, cpu_res.sine_uv, 0.9999, 0.001);
            check_f32("cuda hift_sine_noise", gpu_res.sine_noise, cpu_res.sine_noise);
            check_f32("cuda hift_source", gpu_res.source, cpu_res.source);
            check_f32("cuda hift_conv_pre", gpu_res.conv_pre, cpu_res.conv_pre);
            for (int i = 0; i < 3; ++i) {
                const std::string name = "cuda hift_ups" + std::to_string(i);
                check_f32(name.c_str(), gpu_res.ups[i], cpu_res.ups[i]);
            }
            check_f32("cuda hift_conv_post", gpu_res.conv_post, cpu_res.conv_post);
            check_f32("cuda hift_audio", gpu_res.audio, cpu_res.audio, 0.99, 0.1);
        } else {
            std::printf("unknown stage %s\n", stage.c_str());
            return 2;
        }
    }

    std::printf(failures ? "cosyvoice2_cuda_networks_test: %d FAILURES\n"
                         : "cosyvoice2_cuda_networks_test: CUDA networks match CPU\n",
                failures, stage_arg.c_str());
    return failures ? 1 : 0;
}
