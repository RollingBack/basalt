// Host: DAC from_indices on the pack vs a torch fixture (codes.npy / recon.npy).
#include "basalt/models/fishdrama3/dac_cpu.hpp"
#include "basalt/models/fishdrama3/pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool load_npy_i32(const std::string& path, std::vector<int32_t>& out, int& rows, int& cols, std::string& err) {
    // Minimal NPY reader for C-order int32 2-D arrays written by numpy.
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
    // expect "'descr': '<i4'" and shape (10, T) or (T,) — Drama fixture is (10, T)
    const auto p = header.find("shape");
    if (p == std::string::npos) {
        err = "no shape";
        return false;
    }
    int a = 0, b = 0;
    if (std::sscanf(header.c_str() + p, "shape': (%d, %d)", &a, &b) != 2) {
        err = "shape parse: " + header;
        return false;
    }
    rows = a;
    cols = b;
    out.resize((size_t) rows * cols);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) out.size() * 4);
    if (!f) {
        err = "short read codes";
        return false;
    }
    return true;
}

bool load_npy_f32(const std::string& path, std::vector<float>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "open " + path;
        return false;
    }
    char magic[6];
    f.read(magic, 6);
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
    int n = 0;
    if (std::sscanf(header.c_str() + p, "shape': (%d,)", &n) != 1) {
        // also accept shape': (N,)
        err = "recon shape: " + header;
        return false;
    }
    out.resize((size_t) n);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) out.size() * 4);
    return (bool) f;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_FISHDRAMA3_PACK");
    const char* pack_path = argc > 1 ? argv[1] : env;
    const char* fixture = argc > 2 ? argv[2] : std::getenv("BASALT_FISHDRAMA3_DAC_FIXTURE");
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "dac_cpu_test: skip (set BASALT_FISHDRAMA3_PACK)\n");
        return 77;
    }

    basalt::models::fishdrama3::AudioPack pack;
    std::string err;
    if (!pack.open(pack_path, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    basalt::models::fishdrama3::DacCpu dac;
    if (!dac.load(pack, err)) {
        std::fprintf(stderr, "dac load: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> codes;
    int rows = 0, cols = 0;
    std::string fixture_dir = fixture && *fixture ? fixture : "D:/models/drama3-dac-fixture";
    if (!load_npy_i32(fixture_dir + "/codes.npy", codes, rows, cols, err)) {
        std::fprintf(stderr, "codes: %s\n", err.c_str());
        return 77;
    }
    std::vector<float> ref;
    if (!load_npy_f32(fixture_dir + "/recon.npy", ref, err)) {
        std::fprintf(stderr, "recon: %s\n", err.c_str());
        return 77;
    }

    std::vector<float> wav;
    if (!dac.from_indices(codes.data(), rows, cols, wav, err)) {
        std::fprintf(stderr, "from_indices: %s\n", err.c_str());
        return 1;
    }
    if (wav.size() != ref.size()) {
        std::fprintf(stderr, "len wav=%zu ref=%zu\n", wav.size(), ref.size());
        // still write wav for inspection
    }
    const size_t n = std::min(wav.size(), ref.size());
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) wav[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    const double rel = std::sqrt(num / (den + 1e-12));
    std::printf("dac_cpu_test: T=%d samples=%zu rel_l2=%.6f\n", cols, wav.size(), rel);

    if (!basalt::models::fishdrama3::write_wav_s16(fixture_dir + "/basalt_recon.wav", wav.data(), (int) wav.size(),
                                                    dac.sample_rate(), err)) {
        std::fprintf(stderr, "wav: %s\n", err.c_str());
        return 1;
    }
    // First bring-up gate: finite output and not all zeros; tighten once numerics match.
    bool any = false, bad = false;
    for (float v : wav) {
        if (!std::isfinite(v)) bad = true;
        if (std::fabs(v) > 1e-6f) any = true;
    }
    if (bad || !any) {
        std::fprintf(stderr, "dac_cpu_test: non-finite or silent output\n");
        return 1;
    }
    if (rel > 0.5) {
        std::fprintf(stderr, "dac_cpu_test: rel_l2 %.4f too high (expected tighter match)\n", rel);
        return 1;
    }

    // Encode round-trip on the decoded wav (encoder bind + nearest-code path).
    if (dac.has_encoder()) {
        std::vector<int32_t> enc;
        int Tenc = 0;
        if (!dac.encode_wav(wav.data(), (int) wav.size(), enc, Tenc, err)) {
            std::fprintf(stderr, "encode: %s\n", err.c_str());
            return 1;
        }
        if (Tenc < 1 || (int) enc.size() != (1 + 9) * Tenc) {
            std::fprintf(stderr, "encode: bad shape T=%d n=%zu\n", Tenc, enc.size());
            return 1;
        }
        // Compare overlapping frames against the fixture codes (decode length may pad).
        const int Tcmp = std::min(cols, Tenc);
        int match = 0, total = 0;
        for (int c = 0; c < rows && c < 10; ++c) {
            for (int t = 0; t < Tcmp; ++t) {
                ++total;
                if (enc[(size_t) c * Tenc + t] == codes[(size_t) c * cols + t]) ++match;
            }
        }
        const double acc = total ? (double) match / (double) total : 0.0;
        std::printf("dac_cpu_test: encode T=%d code_match=%.3f (%d/%d)\n", Tenc, acc, match, total);
        if (acc < 0.25) {   // re-encoding lossy decode output lands near the codebook boundaries
            std::fprintf(stderr, "dac_cpu_test: encode match too low\n");
            return 1;
        }
    }

    std::printf("dac_cpu_test: ok\n");
    return 0;
}
