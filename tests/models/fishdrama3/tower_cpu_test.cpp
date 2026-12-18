// Host: one greedy decode_step on the real pack's audio tower (BASALT_FISHDRAMA3_PACK or argv[1]).
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/tower_cpu.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_FISHDRAMA3_PACK");
    const char* path = argc > 1 ? argv[1] : env;
    if (!path || !*path) {
        std::fprintf(stderr, "tower_cpu_test: skip (set BASALT_FISHDRAMA3_PACK or pass the .basalt path)\n");
        return 77;
    }

    basalt::models::fishdrama3::AudioPack pack;
    std::string err;
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    basalt::models::fishdrama3::TowerWeights tw;
    if (!tw.load(pack, err)) {
        std::fprintf(stderr, "weights: %s\n", err.c_str());
        return 1;
    }
    basalt::models::fishdrama3::TowerCpu tower;
    if (!tower.init(tw, /*max_seq_len=*/64, err)) {
        std::fprintf(stderr, "init: %s\n", err.c_str());
        return 1;
    }
    tower.set_seed(0);

    const auto& g = tower.geo();
    const int D = g.dim;
    const int64_t vocab = 252288;
    std::vector<float> hidden(D, 0.0f), logits((size_t) vocab, -1.0e9f);
    // Prefer a mid-band semantic token so the residual path runs; temperature 0 makes the draw deterministic argmax.
    const int64_t prefer = g.semantic_start_token + 123;
    logits[(size_t) prefer] = 10.0f;
    logits[(size_t) g.eos_token] = 0.0f;

    basalt::models::fishdrama3::Frame prev, out;
    prev.ids.assign((size_t) (1 + g.num_codebooks), 0);
    prev.ids[0] = prefer;   // previous row treated as semantic so unseen path is exercised lightly
    basalt::models::fishdrama3::SamplingParams sp;
    sp.temperature = 1e-5f;
    sp.top_k = 1;
    sp.top_p = 1.0f;
    const int64_t history[] = {prefer};
    if (!tower.decode_step(logits.data(), vocab, hidden.data(), /*position=*/0, prev, sp, history, 1, out, err)) {
        std::fprintf(stderr, "decode: %s\n", err.c_str());
        return 1;
    }
    if ((int) out.ids.size() != 1 + g.num_codebooks) return 1;
    if (out.ids[0] != prefer) {
        std::fprintf(stderr, "main=%lld want %lld\n", (long long) out.ids[0], (long long) prefer);
        return 1;
    }
    if (out.ids[1] != 123) {
        std::fprintf(stderr, "c0=%lld want 123\n", (long long) out.ids[1]);
        return 1;
    }
    for (int k = 2; k < 1 + g.num_codebooks; ++k) {
        if (out.ids[k] < 0 || out.ids[k] >= g.residual_codebook) {
            std::fprintf(stderr, "code[%d]=%lld out of residual range\n", k, (long long) out.ids[k]);
            return 1;
        }
    }
    std::printf("tower_cpu_test: ok — frame [");
    for (size_t i = 0; i < out.ids.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) out.ids[i]);
    std::printf("]\n");
    return 0;
}
