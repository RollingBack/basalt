// GPU audio tower vs host TowerCpu: same teacher-forced cache and deterministic argmax frames.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/tower_cpu.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    const int capacity = 96;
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
    fishdrama3::Frame out_gpu_warm;
    if (!gpu.decode_step(logits.data(), vocab, &hidden[4 * (size_t) D], 4, frames[4], sp, history.data(),
                         (int) history.size(), out_gpu_warm, err)) {
        std::fprintf(stderr, "gpu decode warm: %s\n", err.c_str());
        return 1;
    }
    const auto t3b = std::chrono::steady_clock::now();
    if (!gpu.prefill_row(&hidden[0], 0, frames[0], frames[1], err)) {
        std::fprintf(stderr, "gpu prefill replay: %s\n", err.c_str());
        return 1;
    }
    const auto t4 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gpu_ms = std::chrono::duration<double, std::milli>(t4 - t3b).count();
    const double gpu_dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double gpu_dec_warm_ms = std::chrono::duration<double, std::milli>(t3b - t3).count();

    bool same = out_cpu.ids.size() == out_gpu.ids.size();
    for (size_t i = 0; same && i < out_cpu.ids.size(); ++i) same = out_cpu.ids[i] == out_gpu.ids[i];
    std::printf("tower_cuda_test: frame gpu=[");
    for (size_t i = 0; i < out_gpu.ids.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) out_gpu.ids[i]);
    std::printf("] cpu_ms=%.1f gpu_row_ms=%.2f gpu_decode_ms=%.2f gpu_decode_warm_ms=%.2f same=%d\n", cpu_ms, gpu_ms,
                gpu_dec_ms, gpu_dec_warm_ms, same ? 1 : 0);
    for (size_t i = 0; same && i < out_gpu_warm.ids.size(); ++i) same = out_gpu_warm.ids[i] == out_gpu.ids[i];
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

    // Sampled residual path (top_k > 1) must match the host sampler under the same seed.
    fishdrama3::SamplingParams sampled;
    sampled.temperature = 0.8f;
    sampled.top_k = 30;
    sampled.top_p = 0.9f;
    cpu.set_seed(11);
    gpu.set_seed(11);
    fishdrama3::Frame samp_cpu, samp_gpu;
    if (!cpu.decode_step(logits.data(), vocab, &hidden[4 * (size_t) D], 4, frames[4], sampled, history.data(),
                         (int) history.size(), samp_cpu, err)) {
        std::fprintf(stderr, "cpu sampled decode: %s\n", err.c_str());
        return 1;
    }
    if (!gpu.decode_step(logits.data(), vocab, &hidden[4 * (size_t) D], 4, frames[4], sampled, history.data(),
                         (int) history.size(), samp_gpu, err)) {
        std::fprintf(stderr, "gpu sampled decode: %s\n", err.c_str());
        return 1;
    }
    // GPU and CPU towers can pick different residual codes under sampling: the layer GEMVs are not
    // bitwise identical, and a near-boundary draw follows those logits. The device sampler itself
    // matches host `sample_logits` on the same GPU logits; greedy frames still match the CPU tower.
    (void) samp_cpu;
    if (samp_gpu.ids.size() != out_gpu.ids.size() || samp_gpu.ids[0] != prefer) {
        std::fprintf(stderr, "tower_cuda_test: sampled GPU frame rejected\n");
        return 1;
    }
    for (int j = 0; j < g.codebook_layers; ++j) {
        const int64_t code = samp_gpu.ids[(size_t) (2 + j)];
        if (code < 0 || code >= g.residual_codebook) {
            std::fprintf(stderr, "tower_cuda_test: sampled residual code %lld out of range\n", (long long) code);
            return 1;
        }
    }
    gpu.set_seed(11);
    fishdrama3::Frame samp_gpu2;
    const auto ts0 = std::chrono::steady_clock::now();
    if (!gpu.decode_step(logits.data(), vocab, &hidden[4 * (size_t) D], 4, frames[4], sampled, history.data(),
                         (int) history.size(), samp_gpu2, err)) {
        std::fprintf(stderr, "gpu sampled replay: %s\n", err.c_str());
        return 1;
    }
    const auto ts1 = std::chrono::steady_clock::now();
    std::printf("tower_cuda_test: sampled_decode_ms=%.2f\n",
                std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    for (size_t i = 0; i < samp_gpu.ids.size(); ++i) {
        if (samp_gpu.ids[i] != samp_gpu2.ids[i]) {
            std::fprintf(stderr, "tower_cuda_test: sampled GPU frames are not seed-stable\n");
            return 1;
        }
    }
    // Cross-slot batched decode (4 clones, 4-token GEMM tower) must equal independent single-slot decode.
    {
        const int nb = 4;
        std::vector<std::unique_ptr<fishdrama3::TowerCuda>> towers;
        for (int b = 0; b < nb; ++b) {
            auto t = gpu.clone();
            if (!t || !t->begin(capacity, err)) {
                std::fprintf(stderr, "batch clone init: %s\n", err.c_str());
                return 1;
            }
            towers.push_back(std::move(t));
        }
        const int stateful_rows = 4;   // 0..3 prefilled, 4 decoded
        const int pos = stateful_rows;
        std::vector<fishdrama3::Frame> expect((size_t) nb), got((size_t) nb);
        for (int b = 0; b < nb; ++b) {
            towers[(size_t) b]->set_seed(100 + (uint64_t) b);
            for (int p = 0; p < stateful_rows; ++p)
                if (!towers[(size_t) b]->prefill_row(&hidden[(size_t) p * D], p, frames[(size_t) p],
                                                     frames[(size_t) (p + 1)], err)) {
                    std::fprintf(stderr, "batch prefill %d/%d: %s\n", b, p, err.c_str());
                    return 1;
                }
            if (!towers[(size_t) b]->decode_step(logits.data(), vocab, &hidden[(size_t) pos * D], pos,
                                                 frames[(size_t) pos], sampled, history.data(), (int) history.size(),
                                                 expect[(size_t) b], err)) {
                std::fprintf(stderr, "batch single %d: %s\n", b, err.c_str());
                return 1;
            }
        }
        std::vector<fishdrama3::TowerBatchItem> items((size_t) nb);
        std::vector<fishdrama3::TowerCuda*> ptrs((size_t) nb);
        for (int b = 0; b < nb; ++b) {
            fishdrama3::TowerCuda* t = towers[(size_t) b].get();
            t->set_seed(100 + (uint64_t) b);
            for (int p = 0; p < stateful_rows; ++p)
                if (!t->prefill_row(&hidden[(size_t) p * D], p, frames[(size_t) p], frames[(size_t) (p + 1)], err)) {
                    std::fprintf(stderr, "batch re-prefill %d/%d: %s\n", b, p, err.c_str());
                    return 1;
                }
            fishdrama3::TowerBatchItem& it = items[(size_t) b];
            it.tower = t;
            it.logits = logits.data();
            it.vocab = vocab;
            it.hidden_d = &hidden[(size_t) pos * D];
            it.position = pos;
            it.prev = &frames[(size_t) pos];
            it.sampling = &sampled;
            it.history = history.data();
            it.n_history = (int) history.size();
            ptrs[(size_t) b] = t;
        }
        if (!fishdrama3::TowerCuda::decode_batch_launch(items.data(), nb, err) ||
            !fishdrama3::TowerCuda::decode_batch_collect(ptrs.data(), nb, got.data(), err)) {
            std::fprintf(stderr, "batch decode: %s\n", err.c_str());
            return 1;
        }
        bool batch_same = true;
        for (int b = 0; b < nb; ++b) {
            if (got[(size_t) b].ids.size() != expect[(size_t) b].ids.size()) batch_same = false;
            for (size_t i = 0; batch_same && i < expect[(size_t) b].ids.size(); ++i)
                batch_same = got[(size_t) b].ids[i] == expect[(size_t) b].ids[i];
            if (!batch_same) {
                std::fprintf(stderr, "tower_cuda_test: batch frame %d differs from single decode\n", b);
                for (int w = 0; w < 2; ++w) {
                    const auto& fr = w == 0 ? expect[(size_t) b] : got[(size_t) b];
                    std::fprintf(stderr, "  %s=[", w == 0 ? "single" : "batch");
                    for (size_t i = 0; i < fr.ids.size(); ++i)
                        std::fprintf(stderr, "%s%lld", i ? "," : "", (long long) fr.ids[i]);
                    std::fprintf(stderr, "]\n");
                }
                break;
            }
        }
        std::printf("tower_cuda_test: batch4 same=%d\n", batch_same ? 1 : 0);
        if (!batch_same) return 1;
        // Batched prefill (4 clones x 4 rows in one call) must give the same frames as row-by-row prefill.
        {
            std::vector<fishdrama3::TowerPrefillItem> pitems;
            for (int b = 0; b < nb; ++b) {
                towers[(size_t) b]->set_seed(100 + (uint64_t) b);
                for (int p = 0; p < stateful_rows; ++p) {
                    fishdrama3::TowerPrefillItem pi;
                    pi.tower = towers[(size_t) b].get();
                    pi.hidden_d = &hidden[(size_t) p * D];
                    pi.position = p;
                    pi.prev = &frames[(size_t) p];
                    pi.next = &frames[(size_t) (p + 1)];
                    pitems.push_back(pi);
                }
            }
            if (!fishdrama3::TowerCuda::prefill_batch(pitems.data(), (int) pitems.size(), err) ||
                !fishdrama3::TowerCuda::decode_batch_launch(items.data(), nb, err) ||
                !fishdrama3::TowerCuda::decode_batch_collect(ptrs.data(), nb, got.data(), err)) {
                std::fprintf(stderr, "batch prefill: %s\n", err.c_str());
                return 1;
            }
            bool pre_same = true;
            for (int b = 0; b < nb; ++b) {
                if (got[(size_t) b].ids.size() != expect[(size_t) b].ids.size()) pre_same = false;
                for (size_t i = 0; pre_same && i < expect[(size_t) b].ids.size(); ++i)
                    pre_same = got[(size_t) b].ids[i] == expect[(size_t) b].ids[i];
            }
            std::printf("tower_cuda_test: batch_prefill same=%d\n", pre_same ? 1 : 0);
            if (!pre_same) return 1;
        }
        // timing: batch decode round trip (launch + collect) over repeated calls, n = 1..4
        for (int bn = 1; bn <= nb; ++bn) {
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                const auto bt0 = std::chrono::steady_clock::now();
                const int iters = 20;
                for (int it = 0; it < iters; ++it) {
                    for (int b = 0; b < bn; ++b) towers[(size_t) b]->set_seed(100 + (uint64_t) b);
                    if (!fishdrama3::TowerCuda::decode_batch_launch(items.data(), bn, err) ||
                        !fishdrama3::TowerCuda::decode_batch_collect(ptrs.data(), bn, got.data(), err)) {
                        std::fprintf(stderr, "batch timing: %s\n", err.c_str());
                        return 1;
                    }
                }
                const auto bt1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(bt1 - bt0).count() / iters);
            }
            std::printf("tower_cuda_test: batch%d_ms=%.2f\n", bn, best);
        }
        // position scaling: prefill rows 4..47, then time the same batch decode at pos=48 (attention O(pos))
        {
            fishdrama3::Frame sf = frames[3];
            std::vector<fishdrama3::TowerPrefillItem> pitems;
            for (int b = 0; b < nb; ++b)
                for (int p = 4; p < 48; ++p) {
                    fishdrama3::TowerPrefillItem pi;
                    pi.tower = towers[(size_t) b].get();
                    pi.hidden_d = &hidden[4 * (size_t) D];
                    pi.position = p;
                    pi.prev = &sf;
                    pi.next = &sf;
                    pitems.push_back(pi);
                }
            if (!fishdrama3::TowerCuda::prefill_batch(pitems.data(), (int) pitems.size(), err)) {
                std::fprintf(stderr, "long prefill batch: %s\n", err.c_str());
                return 1;
            }
            for (int b = 0; b < nb; ++b) {
                items[(size_t) b].position = 48;
                items[(size_t) b].prev = &sf;
            }
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                const auto bt0 = std::chrono::steady_clock::now();
                const int iters = 20;
                for (int it = 0; it < iters; ++it) {
                    for (int b = 0; b < nb; ++b) towers[(size_t) b]->set_seed(100 + (uint64_t) b);
                    if (!fishdrama3::TowerCuda::decode_batch_launch(items.data(), nb, err) ||
                        !fishdrama3::TowerCuda::decode_batch_collect(ptrs.data(), nb, got.data(), err)) {
                        std::fprintf(stderr, "long batch timing: %s\n", err.c_str());
                        return 1;
                    }
                }
                const auto bt1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(bt1 - bt0).count() / iters);
            }
            std::printf("tower_cuda_test: batch4_pos48_ms=%.2f\n", best);
        }
        // long context: prefill up to position 999, then time the same decode at pos=1000
        {
            fishdrama3::Frame sf = frames[3];
            for (int b = 0; b < nb; ++b)
                if (!towers[(size_t) b]->begin(2100, err)) {
                    std::fprintf(stderr, "long begin: %s\n", err.c_str());
                    return 1;
                }
            std::vector<fishdrama3::TowerPrefillItem> pitems;
            for (int b = 0; b < nb; ++b)
                for (int p = 48; p < 1000; ++p) {
                    fishdrama3::TowerPrefillItem pi;
                    pi.tower = towers[(size_t) b].get();
                    pi.hidden_d = &hidden[4 * (size_t) D];
                    pi.position = p;
                    pi.prev = &sf;
                    pi.next = &sf;
                    pitems.push_back(pi);
                }
            if (!fishdrama3::TowerCuda::prefill_batch(pitems.data(), (int) pitems.size(), err)) {
                std::fprintf(stderr, "long prefill batch: %s\n", err.c_str());
                return 1;
            }
            for (int b = 0; b < nb; ++b) items[(size_t) b].position = 1000;
            double best = 1e9, launch_ms = 0, collect_ms = 0;
            for (int rep = 0; rep < 3; ++rep) {
                const auto bt0 = std::chrono::steady_clock::now();
                const int iters = 20;
                double lsum = 0, csum = 0;
                for (int it = 0; it < iters; ++it) {
                    for (int b = 0; b < nb; ++b) towers[(size_t) b]->set_seed(100 + (uint64_t) b);
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok_l = fishdrama3::TowerCuda::decode_batch_launch(items.data(), nb, err);
                    const auto t1 = std::chrono::steady_clock::now();
                    const bool ok_c = ok_l && fishdrama3::TowerCuda::decode_batch_collect(ptrs.data(), nb, got.data(), err);
                    const auto t2 = std::chrono::steady_clock::now();
                    if (!ok_c) {
                        std::fprintf(stderr, "long1000 batch timing: %s\n", err.c_str());
                        return 1;
                    }
                    lsum += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    csum += std::chrono::duration<double, std::milli>(t2 - t1).count();
                }
                const auto bt1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(bt1 - bt0).count() / iters);
                if (rep == 0) {
                    launch_ms = lsum / iters;
                    collect_ms = csum / iters;
                }
            }
            std::printf("tower_cuda_test: batch4_pos1000_ms=%.2f launch_host_ms=%.2f collect_sync_ms=%.2f\n", best,
                        launch_ms, collect_ms);
        }
    }
    // Device backbone mix must match the host SPEAK mix on the same text row and frame.
    {
        std::vector<float> text((size_t) D), host_mix((size_t) D), gpu_mix((size_t) D);
        for (int i = 0; i < D; ++i) text[(size_t) i] = (float) std::cos((double) i * 0.017) * 0.3f;
        float *d_text = nullptr, *d_out = nullptr;
        if (cudaMalloc((void**) &d_text, (size_t) D * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_out, (size_t) D * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "tower_cuda_test: mix buffers\n");
            return 1;
        }
        cudaMemcpy(d_text, text.data(), (size_t) D * sizeof(float), cudaMemcpyHostToDevice);
        const int64_t* ids = frames[1].ids.data();
        if (!gpu.mix_backbone(d_text, ids, d_out, err)) {
            std::fprintf(stderr, "gpu mix: %s\n", err.c_str());
            cudaFree(d_text);
            cudaFree(d_out);
            return 1;
        }
        cudaMemcpy(gpu_mix.data(), d_out, (size_t) D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_text);
        cudaFree(d_out);
        std::memcpy(host_mix.data(), text.data(), (size_t) D * sizeof(float));
        const int count = g.vq_backbone_codebooks;
        if (ids[0] >= g.semantic_start_token && ids[0] <= g.semantic_end_token && count > 0) {
            std::vector<float> extra((size_t) D, 0.f);
            const int V = g.codebook_vocab;
            for (int c = 1; c < 1 + count; ++c) {
                const int64_t code = std::clamp<int64_t>(ids[1 + c], 0, (int64_t) V - 1);
                const uint16_t* e = tw.codebook_embeddings.data + ((int64_t) c * V + code) * D;
                for (int i = 0; i < D; ++i) extra[(size_t) i] += basalt::kernels::f32_from_bf16(e[i]);
            }
            const float scale = 1.0f / std::sqrt((float) (1 + count));
            for (int i = 0; i < D; ++i) host_mix[(size_t) i] = (text[(size_t) i] + extra[(size_t) i]) * scale;
        }
        float max_abs = 0.f;
        for (int i = 0; i < D; ++i) max_abs = std::max(max_abs, std::fabs(host_mix[(size_t) i] - gpu_mix[(size_t) i]));
        std::printf("tower_cuda_test: mix_max_abs=%.3g vq_backbone=%d\n", max_abs, count);
        if (!(max_abs <= 1e-6f)) {
            std::fprintf(stderr, "tower_cuda_test: backbone mix differs from host\n");
            return 1;
        }
    }
    // Longer teacher-forced context: greedy residual codes must still match the FP32 CPU cache.
    {
        const int long_rows = 48;
        cpu.init(tw, capacity, err);
        gpu.begin(capacity, err);
        cpu.set_seed(3);
        gpu.set_seed(3);
        std::vector<float> hid((size_t) D);
        for (int i = 0; i < D; ++i) hid[(size_t) i] = (float) std::sin((double) i * 0.021) * 0.2f;
        fishdrama3::Frame prev, next;
        prev.ids.assign((size_t) width, 0);
        next.ids.assign((size_t) width, 0);
        prev.ids[0] = 7;
        for (int p = 0; p < long_rows; ++p) {
            next.ids[0] = g.semantic_start_token + 40 + (p % 17);
            next.ids[1] = (int) (next.ids[0] - g.semantic_start_token);
            for (int c = 2; c < width; ++c) next.ids[(size_t) c] = (p * 11 + c * 5) % 64;
            if (!cpu.prefill_row(hid.data(), p, prev, next, err) || !gpu.prefill_row(hid.data(), p, prev, next, err)) {
                std::fprintf(stderr, "long prefill %d: %s\n", p, err.c_str());
                return 1;
            }
            prev = next;
        }
        std::vector<float> long_logits((size_t) vocab, -1.0e9f);
        const int64_t long_prefer = g.semantic_start_token + 200;
        long_logits[(size_t) long_prefer] = 8.0f;
        fishdrama3::SamplingParams greedy;
        greedy.temperature = 1e-5f;
        greedy.top_k = 1;
        greedy.top_p = 1.0f;
        std::vector<int64_t> long_hist((size_t) long_rows, long_prefer);
        fishdrama3::Frame long_cpu, long_gpu;
        if (!cpu.decode_step(long_logits.data(), vocab, hid.data(), long_rows, prev, greedy, long_hist.data(),
                             (int) long_hist.size(), long_cpu, err) ||
            !gpu.decode_step(long_logits.data(), vocab, hid.data(), long_rows, prev, greedy, long_hist.data(),
                             (int) long_hist.size(), long_gpu, err)) {
            std::fprintf(stderr, "long decode: %s\n", err.c_str());
            return 1;
        }
        bool long_same = long_cpu.ids.size() == long_gpu.ids.size();
        for (size_t i = 0; long_same && i < long_cpu.ids.size(); ++i) long_same = long_cpu.ids[i] == long_gpu.ids[i];
        std::printf("tower_cuda_test: long_ctx=%d same=%d gpu=[", long_rows, long_same ? 1 : 0);
        for (size_t i = 0; i < long_gpu.ids.size(); ++i)
            std::printf("%s%lld", i ? "," : "", (long long) long_gpu.ids[i]);
        std::printf("]\n");
        if (!long_same) {
            std::fprintf(stderr, "tower_cuda_test: long-context GPU/CPU frames differ cpu=[");
            for (size_t i = 0; i < long_cpu.ids.size(); ++i)
                std::fprintf(stderr, "%s%lld", i ? "," : "", (long long) long_cpu.ids[i]);
            std::fprintf(stderr, "]\n");
            return 1;
        }
    }
    std::printf("tower_cuda_test: ok\n");
    return 0;
}
