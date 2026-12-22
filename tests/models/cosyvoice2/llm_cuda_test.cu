// tests/models/cosyvoice2/llm_cuda_test.cu - CosyVoice2 CUDA LLM vs the CPU reference LLM on the same inputs.
// Skips with 77 when no CUDA device or pack is available.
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

void check_f32(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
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
    std::printf("%s %s: n=%zu cos=%.9f maxabs=%.6g\n", (c >= 0.999 && m <= 0.5) ? "ok  " : "FAIL", what, a.size(), c, m);
    if (c < 0.999 || m > 0.5) ++failures;
}

}  // namespace

int main() {
    using namespace basalt::models::cosyvoice2;
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("cosyvoice2_llm_cuda_test: no CUDA device, skipping\n");
        return 77;
    }
    const char* pack = std::getenv("BASALT_COSYVOICE2_PACK");
    if (!pack) {
        std::printf("cosyvoice2_llm_cuda_test: BASALT_COSYVOICE2_PACK is not set, skipping\n");
        return 77;
    }
    Model m;
    std::string err;
    if (!m.load(pack, err)) {
        std::printf("cosyvoice2_llm_cuda_test: pack unavailable (%s), skipping\n", err.c_str());
        return 77;
    }
    const std::vector<int32_t> text = read_json_ints("mi_tokens.json", "text");
    const std::vector<int32_t> prompt = read_json_ints("mi_tokens.json", "prompt_text");
    const std::vector<int32_t> pspeech = read_json_ints("mi_tokens.json", "llm_prompt_speech_token");

    CudaRng cpu_rng, gpu_rng;
    cpu_rng.seed = gpu_rng.seed = 1986;
    cpu_rng.draw = gpu_rng.draw = 0;
    LlmResult cpu_res, gpu_res;
    if (!llm_decode(m, text, prompt, pspeech, 620, cpu_rng, cpu_res, err)) {
        std::printf("FAIL cpu llm: %s\n", err.c_str());
        return 1;
    }
    if (!llm_decode_cuda(m, text, prompt, pspeech, 620, gpu_rng, gpu_res, err)) {
        std::printf("FAIL cuda llm: %s\n", err.c_str());
        return 1;
    }

    if (cpu_res.tokens != gpu_res.tokens) {
        size_t d = 0;
        while (d < cpu_res.tokens.size() && d < gpu_res.tokens.size() && cpu_res.tokens[d] == gpu_res.tokens[d]) ++d;
        std::printf("FAIL cuda tokens: n=%zu vs %zu first diff at %zu (cpu %d gpu %d)\n", cpu_res.tokens.size(),
                    gpu_res.tokens.size(), d, d < cpu_res.tokens.size() ? cpu_res.tokens[d] : -1,
                    d < gpu_res.tokens.size() ? gpu_res.tokens[d] : -1);
        ++failures;
    } else {
        std::printf("ok   cuda tokens: %zu exact match with CPU\n", gpu_res.tokens.size());
    }
    check_f32("cuda llm_hidden", gpu_res.hidden, cpu_res.hidden);
    check_f32("cuda llm_logp0", gpu_res.logp0, cpu_res.logp0);

    std::printf(failures ? "cosyvoice2_llm_cuda_test: %d FAILURES\n" : "cosyvoice2_llm_cuda_test: CUDA matches CPU\n",
                failures);
    return failures ? 1 : 0;
}
