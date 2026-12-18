// GPU audio tower vs host TowerCpu: same teacher-forced cache and deterministic argmax frames.
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/tower_cpu.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace fishdrama3 = basalt::models::fishdrama3;

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_FISHDRAMA3_PACK");
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "tower_cuda_test: skip (BASALT_FISHDRAMA3_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "tower_cuda_test: skip (no GPU)\n");
        return 77;
    }

    fishdrama3::AudioPack pack;
    std::string err;
    if (!pack.open(pack_path, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    fishdrama3::TowerWeights tw;
    if (!tw.load(pack, err)) {
        std::fprintf(stderr, "weights: %s\n", err.c_str());
        return 1;
    }
    const auto& g = tw.geo;
    const int D = g.dim;
    const int capacity = 64;
    fishdrama3::TowerCpu cpu;
    if (!cpu.init(tw, capacity, err)) {
        std::fprintf(stderr, "cpu init: %s\n", err.c_str());
        return 1;
    }
    cpu.set_seed(7);
    fishdrama3::TowerCuda gpu;
    if (!gpu.load(tw, err) || !gpu.begin(capacity, err)) {
        std::fprintf(stderr, "gpu init: %s\n", err.c_str());
        return 1;
    }
    if (!gpu.ok()) {
        std::fprintf(stderr, "tower_cuda_test: GPU path not ready\n");
        return 1;
    }
    gpu.set_seed(7);

    // Teacher-force a mix of text rows and one semantic audio row, then compare a decode step.
    std::vector<float> hidden((size_t) 5 * D);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = (float) std::sin((double) i * 0.013) * 0.25f;
    const int width = 1 + g.num_codebooks;
    std::vector<fishdrama3::Frame> frames(5);
    for (auto& fr : frames) fr.ids.assign((size_t) width, 0);
    frames[0].ids[0] = 11;
    frames[1].ids[0] = g.semantic_start_token + 17;
    frames[1].ids[1] = 17;
    for (int c = 2; c < width; ++c) frames[1].ids[(size_t) c] = (c * 13) % 64;
    frames[2].ids[0] = 22;
    frames[3].ids[0] = g.semantic_start_token + 33;
    frames[3].ids[1] = 33;
    for (int c = 2; c < width; ++c) frames[3].ids[(size_t) c] = (c * 7) % 64;
    frames[4].ids[0] = 44;

    for (int p = 0; p < 4; ++p) {
        if (!cpu.prefill_row(&hidden[(size_t) p * D], p, frames[(size_t) p], frames[(size_t) (p + 1)], err)) {
            std::fprintf(stderr, "cpu prefill %d: %s\n", p, err.c_str());
            return 1;
        }
        if (!gpu.prefill_row(&hidden[(size_t) p * D], p, frames[(size_t) p], frames[(size_t) (p + 1)], err)) {
            std::fprintf(stderr, "gpu prefill %d: %s\n", p, err.c_str());
            return 1;
        }
    }

    const int64_t vocab = 252288;
    std::vector<float> logits((size_t) vocab, -1.0e9f);
    const int64_t prefer = g.semantic_start_token + 123;
    logits[(size_t) prefer] = 10.0f;
    logits[(size_t) g.eos_token] = 0.0f;
    std::vector<int64_t> history;
    for (const auto& fr : frames) history.push_back(fr.ids[0]);

    fishdrama3::SamplingParams sp;
    sp.temperature = 1e-5f;
    sp.top_k = 1;
    sp.top_p = 1.0f;
    fishdrama3::Frame out_cpu, out_gpu;
    const auto t0 = std::chrono::steady_clock::now();
    if (!cpu.decode_step(logits.data(), vocab, &hidden[4 * (size_t) D], 4, frames[4], sp, history.data(),
                         (int) history.size(), out_cpu, err)) {
        std::fprintf(stderr, "cpu decode: %s\n", err.c_str());
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const auto t2 = std::chrono::steady_clock::now();
    if (!gpu.decode_step(logits.data(), vocab, &hidden[4 * (size_t) D], 4, frames[4], sp, history.data(),
                         (int) history.size(), out_gpu, err)) {
        std::fprintf(stderr, "gpu decode: %s\n", err.c_str());
        return 1;
    }
    const auto t3 = std::chrono::steady_clock::now();
    if (!gpu.prefill_row(&hidden[0], 0, frames[0], frames[1], err)) {
        std::fprintf(stderr, "gpu prefill replay: %s\n", err.c_str());
        return 1;
    }
    const auto t4 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gpu_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    const double gpu_dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    bool same = out_cpu.ids.size() == out_gpu.ids.size();
    for (size_t i = 0; same && i < out_cpu.ids.size(); ++i) same = out_cpu.ids[i] == out_gpu.ids[i];
    std::printf("tower_cuda_test: frame gpu=[");
    for (size_t i = 0; i < out_gpu.ids.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) out_gpu.ids[i]);
    std::printf("] cpu_ms=%.1f gpu_row_ms=%.2f gpu_decode_ms=%.2f same=%d\n", cpu_ms, gpu_ms, gpu_dec_ms, same ? 1 : 0);
    if (!same) {
        std::fprintf(stderr, "tower_cuda_test: GPU/CPU frames differ\n");
        return 1;
    }
    for (int64_t id : out_gpu.ids)
        if (id < 0) {
            std::fprintf(stderr, "tower_cuda_test: negative id\n");
            return 1;
        }
    if (out_gpu.ids[0] != prefer) {
        std::fprintf(stderr, "tower_cuda_test: main=%lld want %lld\n", (long long) out_gpu.ids[0], (long long) prefer);
        return 1;
    }
    std::printf("tower_cuda_test: ok\n");
    return 0;
}
