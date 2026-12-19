// GPU DAC from_indices vs host DacCpu (and optional torch fixture).
#include "basalt/models/fishdrama3/dac_cpu.hpp"
#include "basalt/models/fishdrama3/dac_cuda.hpp"
#include "basalt/models/fishdrama3/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool load_npy_i32(const std::string& path, std::vector<int32_t>& out, int& rows, int& cols, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "open " + path;
        return false;
    }
    char magic[6];
    f.read(magic, 6);
    if (std::string(magic, 6) != "\x93NUMPY") {
        err = "not npy";
        return false;
    }
    uint8_t ver[2];
    f.read(reinterpret_cast<char*>(ver), 2);
    uint32_t header_len = 0;
    if (ver[0] == 1) {
        uint16_t hl = 0;
        f.read(reinterpret_cast<char*>(&hl), 2);
        header_len = hl;
    } else {
        f.read(reinterpret_cast<char*>(&header_len), 4);
    }
    std::string header(header_len, '\0');
    f.read(header.data(), header_len);
    const auto p = header.find("shape");
    if (p == std::string::npos || std::sscanf(header.c_str() + p, "shape': (%d, %d)", &rows, &cols) != 2) {
        err = "shape: " + header;
        return false;
    }
    out.resize((size_t) rows * cols);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) out.size() * 4);
    return (bool) f;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / (den + 1e-12));
}

}  // namespace

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_FISHDRAMA3_PACK");
    const char* fixture = argc > 2 ? argv[2] : std::getenv("BASALT_FISHDRAMA3_DAC_FIXTURE");
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "dac_cuda_test: skip (BASALT_FISHDRAMA3_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "dac_cuda_test: skip (no GPU)\n");
        return 77;
    }

    basalt::models::fishdrama3::AudioPack pack;
    std::string err;
    if (!pack.open(pack_path, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }

    basalt::models::fishdrama3::DacCpu cpu;
    if (!cpu.load(pack, err)) {
        std::fprintf(stderr, "cpu load: %s\n", err.c_str());
        return 1;
    }
    basalt::models::fishdrama3::DacCuda gpu;
    if (!gpu.load(pack, err)) {
        std::fprintf(stderr, "gpu load: %s\n", err.c_str());
        return 1;
    }
    if (!gpu.ok()) {
        std::fprintf(stderr, "dac_cuda_test: GPU path not ready\n");
        return 1;
    }

    std::vector<int32_t> codes;
    int rows = 0, cols = 0;
    const std::string fixture_dir = fixture && *fixture ? fixture : "D:/models/drama3-dac-fixture";
    if (!load_npy_i32(fixture_dir + "/codes.npy", codes, rows, cols, err)) {
        std::fprintf(stderr, "codes: %s\n", err.c_str());
        return 77;
    }

    // Warm up the GPU path (cuBLAS init + lazy CUDA module load) so the timed run is representative.
    std::vector<float> wav_warm;
    if (!gpu.from_indices(codes.data(), rows, cols, wav_warm, err)) {
        std::fprintf(stderr, "gpu warmup: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> wav_cpu, wav_gpu;
    const auto t0 = std::chrono::steady_clock::now();
    if (!cpu.from_indices(codes.data(), rows, cols, wav_cpu, err)) {
        std::fprintf(stderr, "cpu decode: %s\n", err.c_str());
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (!gpu.from_indices(codes.data(), rows, cols, wav_gpu, err)) {
        std::fprintf(stderr, "gpu decode: %s\n", err.c_str());
        return 1;
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gpu_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double rel = rel_l2(wav_gpu, wav_cpu);
    std::printf("dac_cuda_test: T=%d samples=%zu rel_l2=%.6f cpu_ms=%.1f gpu_ms=%.1f\n", cols, wav_gpu.size(), rel,
                cpu_ms, gpu_ms);
    if (wav_gpu.size() != wav_cpu.size()) {
        std::fprintf(stderr, "length mismatch gpu=%zu cpu=%zu\n", wav_gpu.size(), wav_cpu.size());
        return 1;
    }
    // Guard against a silent or NaN decode slipping past the relative check.
    double max_abs = 0.0;
    for (const float v : wav_gpu) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "dac_cuda_test: non-finite sample\n");
            return 1;
        }
        max_abs = std::max(max_abs, (double) std::fabs(v));
    }
    if (max_abs < 1e-6) {
        std::fprintf(stderr, "dac_cuda_test: silent output\n");
        return 1;
    }
    if (rel > 1e-3) {
        std::fprintf(stderr, "dac_cuda_test: rel_l2 too high (want < 1e-3)\n");
        return 1;
    }

    auto run_stream = [&](const char* name, const std::vector<int>& wins) -> int {
        if (!gpu.begin_stream(err)) {
            std::fprintf(stderr, "begin_stream: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> wav_stream;
        int done = 0;
        const auto ts0 = std::chrono::steady_clock::now();
        for (int w : wins) {
            if (done >= cols) break;
            const int n = std::min(w, cols - done);
            std::vector<int32_t> chunk((size_t) rows * (size_t) n);
            for (int c = 0; c < rows; ++c)
                std::memcpy(chunk.data() + (size_t) c * n, codes.data() + (size_t) c * cols + done, (size_t) n * 4);
            std::vector<float> pcm;
            if (!gpu.push_frames(chunk.data(), rows, n, pcm, err)) {
                std::fprintf(stderr, "push_frames (%s): %s\n", name, err.c_str());
                return 1;
            }
            wav_stream.insert(wav_stream.end(), pcm.begin(), pcm.end());
            done += n;
        }
        const auto ts1 = std::chrono::steady_clock::now();
        const double stream_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        const double rel_s = rel_l2(wav_stream, wav_gpu);
        std::printf("dac_cuda_test: stream[%s] samples=%zu rel_l2=%.6f stream_ms=%.1f\n", name, wav_stream.size(),
                    rel_s, stream_ms);
        if (wav_stream.size() != wav_gpu.size() || rel_s > 1e-3) {
            std::fprintf(stderr, "dac_cuda_test: stream[%s] mismatch\n", name);
            return 1;
        }
        return 0;
    };
    if (run_stream("1+2+rest", {1, 2, cols})) return 1;
    if (run_stream("all", {cols})) return 1;
    std::vector<int> ones(cols, 1);
    if (run_stream("1xN", ones)) return 1;
    if (run_stream("3+1+1", {3, 1, 1})) return 1;
    // SPEAK's steady emit is 8 frames; repeat the fixture codes so that chunk is covered.
    {
        const int n8 = 8;
        std::vector<int32_t> codes8((size_t) rows * (size_t) n8);
        for (int c = 0; c < rows; ++c)
            for (int t = 0; t < n8; ++t)
                codes8[(size_t) c * n8 + t] = codes[(size_t) c * cols + (t % cols)];
        if (!gpu.begin_stream(err)) {
            std::fprintf(stderr, "begin_stream 8: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> pcm8;
        if (!gpu.push_frames(codes8.data(), rows, n8, pcm8, err)) {
            std::fprintf(stderr, "push_frames 8: %s\n", err.c_str());
            return 1;
        }
        if ((int) pcm8.size() != n8 * gpu.frame_samples()) {
            std::fprintf(stderr, "dac_cuda_test: 8-frame chunk length %zu\n", pcm8.size());
            return 1;
        }
        std::printf("dac_cuda_test: stream[8] samples=%zu\n", pcm8.size());
    }
    std::printf("dac_cuda_test: ok\n");
    return 0;
}
