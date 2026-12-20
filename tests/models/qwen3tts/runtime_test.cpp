// Qwen3-TTS runtime test: tokenizes a prompt from the pack, runs Talker + code predictor + codec decoder.
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/core/model_file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/qwen3tts/runtime.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using basalt::models::qwen3tts::Runtime;
using basalt::models::qwen3tts::SynthOutput;
using basalt::models::qwen3tts::SynthParams;
using basalt::models::qwen3tts::TextEncode;

static bool write_wav(const std::string& path, const std::vector<float>& pcm, int rate) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t data_bytes = (uint32_t) (pcm.size() * 2);
    const uint32_t riff = 36 + data_bytes, fmt = 16, sr = (uint32_t) rate, byte_rate = sr * 2;
    const uint16_t pcm_fmt = 1, ch = 1, align = 2, bits = 16;
    f.write("RIFF", 4); f.write((const char*) &riff, 4); f.write("WAVEfmt ", 8);
    f.write((const char*) &fmt, 4); f.write((const char*) &pcm_fmt, 2); f.write((const char*) &ch, 2);
    f.write((const char*) &sr, 4); f.write((const char*) &byte_rate, 4); f.write((const char*) &align, 2);
    f.write((const char*) &bits, 2); f.write("data", 4); f.write((const char*) &data_bytes, 4);
    for (float x : pcm) {
        x = x < -1.f ? -1.f : (x > 1.f ? 1.f : x);
        const int16_t s = (int16_t) std::lrint(x * 32767.f);
        f.write((const char*) &s, 2);
    }
    return true;
}

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_QWEN3TTS_PACK");
    const char* out_wav = argc > 2 ? argv[2] : nullptr;
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "qwen3tts_runtime_test: skip (BASALT_QWEN3TTS_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "qwen3tts_runtime_test: skip (no GPU)\n");
        return 77;
    }
    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(pack_path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> vj, tj, mer, tokj;
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(file.range("tokenizer/token_type.json"), tj, err) ||
        !basalt::core::read_range(file.range("tokenizer/merges.txt"), mer, err) ||
        !basalt::core::read_range(file.range("tokenizer/tokenizer.json"), tokj, err)) {
        std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
        return 1;
    }
    basalt::program::Tokenizer tok;
    // The pack's tokenizer.json carries the pre-tokenizer name for the adapter; qwen35 is the default rule here.
    tok.set_pretokenize(&basalt::program::tokenizer::pretok_qwen35);
    if (!tok.load(std::string_view((const char*) vj.data(), vj.size()),
                  std::string_view((const char*) mer.data(), mer.size()),
                  std::string_view((const char*) tj.data(), tj.size()), err)) {
        std::fprintf(stderr, "tok load: %s\n", err.c_str());
        return 1;
    }
    TextEncode encode = [&](const std::string& s, std::vector<int32_t>& ids, std::string& e) -> bool {
        std::vector<basalt::program::Tokenizer::Span> spans;
        std::vector<size_t> cuts;
        return tok.encode(s, true, spans, cuts, ids, e);
    };
    Runtime rt;
    if (!rt.load(pack_path, err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    SynthParams p;
    p.text = argc > 3 ? argv[3] : "\xe4\xbd\xa0\xe5\xa5\xbd\xe3\x80\x82";
    p.speaker = argc > 4 ? argv[4] : "Serena";
    p.language = argc > 5 ? argv[5] : "Chinese";
    p.max_new_frames = argc > 6 ? std::atoi(argv[6]) : 8;
    p.temperature = 0.f;       // greedy for the parity test
    p.top_k = 50;
    p.top_p = 1.f;
    p.repetition_penalty = 1.05f;
    SynthOutput out;
    if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
        std::fprintf(stderr, "synthesize: %s\n", err.c_str());
        return 1;
    }
    std::printf("qwen3tts_runtime_test: frames=%d codes=%zu pcm=%zu rate=%d\n", out.frames, out.codes.size(),
                out.pcm.size(), out.sample_rate);
    std::printf("first frame:");
    for (int c = 0; c < rt.num_groups() && c < (int) out.codes.size(); ++c) std::printf(" %d", out.codes[(size_t) c]);
    std::printf("\n");
    for (int f = 0; f < out.frames; ++f) {
        std::printf("frame %d:", f);
        for (int c = 0; c < rt.num_groups(); ++c)
            std::printf(" %d", out.codes[(size_t) f * (size_t) rt.num_groups() + (size_t) c]);
        std::printf("\n");
    }
    if (out.frames <= 0 || out.pcm.empty()) {
        std::fprintf(stderr, "empty output\n");
        return 1;
    }
    double peak = 0.0, energy = 0.0;
    for (float x : out.pcm) {
        if (!std::isfinite(x)) { std::fprintf(stderr, "non-finite pcm\n"); return 1; }
        peak = std::max(peak, (double) std::fabs(x));
        energy += (double) x * x;
    }
    std::printf("pcm peak=%.6f rms=%.6f\n", peak, std::sqrt(energy / std::max<size_t>(1, out.pcm.size())));
    // Golden greedy first frame from the reference PyTorch model (repetition_penalty 1.05, greedy subtalker).
    static const int kGolden0[16] = {1995, 1159, 355, 22, 1174, 1093, 625, 1814,
                                     1058, 905, 1846, 248, 1677, 889, 812, 803};
    static const int kGolden1[16] = {215, 1722, 355, 310, 1174, 1093, 625, 1814,
                                     930, 1144, 679, 1247, 896, 889, 812, 803};
    if (out.frames < 2 || out.codes.size() < 32) {
        std::fprintf(stderr, "need at least 2 frames\n");
        return 1;
    }
    for (int c = 0; c < 16; ++c) {
        if (out.codes[(size_t) c] != kGolden0[c]) {
            std::fprintf(stderr, "frame 0 code %d: got %d, expected %d\n", c, out.codes[(size_t) c], kGolden0[c]);
            return 1;
        }
        if (out.codes[16 + (size_t) c] != kGolden1[c]) {
            std::fprintf(stderr, "frame 1 code %d: got %d, expected %d\n", c, out.codes[16 + (size_t) c], kGolden1[c]);
            return 1;
        }
    }
#ifdef QWEN3TTS_GOLDEN_F32
    {
        std::ifstream g(QWEN3TTS_GOLDEN_F32, std::ios::binary);
        if (g) {
            g.seekg(0, std::ios::end);
            const size_t n = (size_t) g.tellg() / 4;
            g.seekg(0);
            std::vector<float> golden(n);
            g.read(reinterpret_cast<char*>(golden.data()), (std::streamsize) (n * 4));
            double maxdiff = 0.0;
            for (size_t i = 0; i < n && i < out.pcm.size(); ++i)
                maxdiff = std::max(maxdiff, (double) std::fabs(out.pcm[i] - golden[i]));
            std::printf("golden first %zu samples max|diff|=%.8f\n", n, maxdiff);
            if (maxdiff > 5e-4) {
                std::fprintf(stderr, "pcm differs from the golden decoder (max|diff|=%.8f)\n", maxdiff);
                return 1;
            }
        }
    }
#endif
    if (out.pcm.size() != (size_t) out.frames * 1920) {
        std::fprintf(stderr, "pcm length %zu, expected %zu\n", out.pcm.size(), (size_t) out.frames * 1920);
        return 1;
    }
    if (out_wav && *out_wav) {
        if (!write_wav(out_wav, out.pcm, out.sample_rate)) {
            std::fprintf(stderr, "cannot write %s\n", out_wav);
            return 1;
        }
    }
    return 0;
}
