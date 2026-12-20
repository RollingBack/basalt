// Qwen3-TTS runtime test: tokenizes a prompt from the pack, runs Talker + code predictor + codec decoder.
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/core/model_file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/qwen3tts/pack.hpp"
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
    bool is_base = false;
    {
        basalt::models::qwen3tts::Pack qp;
        std::string why;
        if (qp.open(pack_path, why)) is_base = qp.model_type == "base";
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
    const std::string default_text = is_base ? "Hello." : "\xe4\xbd\xa0\xe5\xa5\xbd\xe3\x80\x82";
    p.text = argc > 3 ? argv[3] : default_text;
    p.speaker = argc > 4 ? argv[4] : (is_base ? "" : "Serena");
    p.language = argc > 5 ? argv[5] : (is_base ? "English" : "Chinese");
    p.max_new_frames = argc > 6 ? std::atoi(argv[6]) : (is_base ? 24 : 25);
    p.temperature = 0.f;       // greedy for the parity test
    p.top_k = 50;
    p.top_p = 1.f;
    p.repetition_penalty = 1.05f;
    std::vector<float> ref_pcm;
    const char* ref_env = std::getenv("BASALT_QWEN3TTS_REF_F32");
    std::string ref_path_str = ref_env && *ref_env ? std::string(ref_env) : std::string();
#ifdef QWEN3TTS_BASE_REF_F32
    if (is_base && ref_path_str.empty()) ref_path_str = QWEN3TTS_BASE_REF_F32;
#endif
    if (const char* ref_path = ref_path_str.empty() ? nullptr : ref_path_str.c_str(); ref_path) {
        std::ifstream rf(ref_path, std::ios::binary);
        if (!rf) { std::fprintf(stderr, "cannot open reference audio %s\n", ref_path); return 1; }
        rf.seekg(0, std::ios::end);
        ref_pcm.resize((size_t) rf.tellg() / 4);
        rf.seekg(0);
        rf.read(reinterpret_cast<char*>(ref_pcm.data()), (std::streamsize) (ref_pcm.size() * 4));
        p.reference_pcm = ref_pcm.data();
        p.reference_samples = (int) ref_pcm.size();
        p.reference_rate = 24000;
        if (const char* rt = std::getenv("BASALT_QWEN3TTS_REF_TEXT")) p.reference_transcript = rt;
    }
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
    // Base goldens from float32 PyTorch x-vector / ICL voice clone of "Hello." with golden_full.f32.
    static const int kGoldenBaseXvec[8][16] = {
        {1342, 2017, 725, 1154, 358, 544, 1750, 316, 1673, 1320, 860, 1436, 878, 559, 846, 49},
        {1014, 14, 1728, 160, 1013, 731, 985, 38, 20, 1552, 694, 1483, 1776, 1046, 954, 223},
        {508, 1506, 17, 1746, 1100, 1391, 1551, 1743, 20, 919, 1977, 409, 1041, 1786, 69, 977},
        {62, 1532, 1728, 391, 778, 130, 1075, 1220, 355, 925, 772, 1848, 904, 938, 647, 2037},
        {1792, 15, 1994, 1252, 1100, 488, 26, 17, 215, 1306, 935, 1827, 1666, 1967, 88, 652},
        {167, 1421, 127, 1039, 1831, 1978, 982, 1732, 1607, 403, 1439, 1248, 886, 1980, 2041, 1151},
        {1948, 1994, 1114, 1385, 1502, 164, 550, 1269, 890, 211, 800, 985, 1147, 1459, 190, 1548},
        {808, 284, 1711, 241, 1176, 493, 1759, 145, 1857, 1221, 1337, 1047, 1555, 2027, 1213, 901},
    };

    static const int kGoldenBaseIcl[24][16] = {
        {1841, 1722, 355, 310, 1174, 1093, 625, 278, 930, 1144, 679, 1247, 1110, 889, 1213, 901},
        {1362, 1722, 355, 310, 1174, 1093, 1960, 278, 930, 1144, 1846, 1247, 896, 889, 1213, 901},
        {2, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 901},
        {2, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 901},
        {164, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 901},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 901},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 901},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 901},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
        {1657, 1722, 355, 310, 1174, 1093, 1960, 1814, 930, 1144, 1846, 1247, 896, 889, 586, 803},
    };

    // Golden from the PyTorch reference in float32 (do_sample=False, subtalker_dosample=False,
    // repetition_penalty 1.05, max_new_tokens=25): Talker samples EOS after these 14 frames.
    static const int kGoldenCodes[14][16] = {
        {1995, 1159, 355, 22, 1174, 1093, 625, 1814, 1058, 905, 1846, 248, 1677, 889, 812, 803},
        {215, 1722, 355, 310, 1174, 1093, 625, 1814, 930, 1144, 679, 1247, 896, 889, 812, 803},
        {1494, 756, 696, 1879, 27, 901, 676, 850, 1670, 1788, 64, 1680, 1672, 1384, 1476, 711},
        {1530, 600, 1883, 1435, 379, 674, 286, 1558, 106, 563, 380, 1438, 135, 1059, 1871, 1578},
        {2007, 237, 710, 74, 149, 239, 204, 574, 1487, 869, 31, 422, 248, 851, 1140, 283},
        {1863, 1375, 1940, 1415, 1147, 45, 61, 87, 613, 409, 899, 392, 1579, 455, 433, 1372},
        {1043, 371, 1102, 1300, 301, 1181, 26, 1356, 1608, 636, 129, 129, 1088, 592, 1834, 1238},
        {1600, 875, 1190, 1394, 1719, 1913, 1042, 679, 1885, 777, 1234, 411, 1088, 1623, 469, 486},
        {1418, 1884, 854, 143, 701, 769, 1062, 673, 1036, 1785, 624, 299, 1249, 1623, 1394, 734},
        {1052, 1338, 986, 1062, 1192, 750, 753, 617, 66, 841, 1985, 208, 682, 911, 1299, 594},
        {1585, 687, 1331, 1801, 1881, 984, 869, 486, 488, 160, 771, 746, 1185, 922, 1931, 1918},
        {1931, 1746, 1700, 2032, 909, 493, 506, 2014, 249, 1625, 255, 248, 1160, 1422, 1845, 1978},
        {1751, 1722, 355, 310, 1174, 1093, 625, 1814, 930, 1144, 679, 1247, 896, 889, 586, 901},
        {1841, 1722, 355, 310, 1174, 1093, 625, 1814, 930, 1144, 679, 1247, 1110, 889, 812, 901},
    };
    const bool golden_case = !is_base && argc <= 6 && p.text == "\xe4\xbd\xa0\xe5\xa5\xbd\xe3\x80\x82" &&
                             p.speaker == "Serena" && p.language == "Chinese" && p.max_new_frames == 25 &&
                             p.reference_pcm == nullptr;
    if (is_base && argc <= 6 && p.reference_pcm != nullptr) {
        const bool xvec = p.reference_transcript.empty();
        const int want_frames = xvec ? 8 : 24;
        if (out.frames != want_frames || out.codes.size() != (size_t) (want_frames * 16)) {
            std::fprintf(stderr, "base %s: got %d frames, expected %d\n", xvec ? "xvec" : "icl", out.frames,
                         want_frames);
            return 1;
        }
        const int (*gold)[16] = xvec ? kGoldenBaseXvec : kGoldenBaseIcl;
        for (int f = 0; f < want_frames; ++f)
            for (int c = 0; c < 16; ++c)
                if (out.codes[(size_t) (f * 16 + c)] != gold[f][c]) {
                    std::fprintf(stderr, "base %s frame %d code %d: got %d, expected %d\n", xvec ? "xvec" : "icl",
                                 f, c, out.codes[(size_t) (f * 16 + c)], gold[f][c]);
                    return 1;
                }
        if (xvec) {
#ifdef QWEN3TTS_BASE_GOLDEN_F32
            std::ifstream g(QWEN3TTS_BASE_GOLDEN_F32, std::ios::binary);
            if (!g) { std::fprintf(stderr, "cannot open base golden PCM\n"); return 1; }
            g.seekg(0, std::ios::end);
            const size_t n = (size_t) g.tellg() / 4;
            g.seekg(0);
            std::vector<float> golden(n);
            g.read(reinterpret_cast<char*>(golden.data()), (std::streamsize) (n * 4));
            if (out.pcm.size() != n) { std::fprintf(stderr, "base pcm length %zu, expected %zu\n", out.pcm.size(), n); return 1; }
            double maxdiff = 0.0;
            for (size_t i = 0; i < n; ++i) maxdiff = std::max(maxdiff, (double) std::fabs(out.pcm[i] - golden[i]));
            std::printf("base golden %zu samples max|diff|=%.8f\n", n, maxdiff);
            if (maxdiff > 1e-3) { std::fprintf(stderr, "base pcm differs from the golden decoder\n"); return 1; }
#endif
        }
    }
    if (golden_case) {
        if (out.frames != 14 || out.codes.size() != 14 * 16) {
            std::fprintf(stderr, "got %d frames, expected 14 ending at EOS\n", out.frames);
            return 1;
        }
        for (int f = 0; f < 14; ++f)
            for (int c = 0; c < 16; ++c)
                if (out.codes[(size_t) (f * 16 + c)] != kGoldenCodes[f][c]) {
                    std::fprintf(stderr, "frame %d code %d: got %d, expected %d\n", f, c,
                                 out.codes[(size_t) (f * 16 + c)], kGoldenCodes[f][c]);
                    return 1;
                }
    }
#ifdef QWEN3TTS_GOLDEN_F32
    if (golden_case) {
        std::ifstream g(QWEN3TTS_GOLDEN_F32, std::ios::binary);
        if (!g) {
            std::fprintf(stderr, "cannot open golden decoder PCM\n");
            return 1;
        }
        g.seekg(0, std::ios::end);
        const size_t n = (size_t) g.tellg() / 4;
        g.seekg(0);
        std::vector<float> golden(n);
        g.read(reinterpret_cast<char*>(golden.data()), (std::streamsize) (n * 4));
        if (out.pcm.size() != n) {
            std::fprintf(stderr, "pcm length %zu, golden %zu\n", out.pcm.size(), n);
            return 1;
        }
        double maxdiff = 0.0;
        for (size_t i = 0; i < n; ++i) maxdiff = std::max(maxdiff, (double) std::fabs(out.pcm[i] - golden[i]));
        std::printf("golden full %zu samples max|diff|=%.8f\n", n, maxdiff);
        if (maxdiff > 1e-3) {
            std::fprintf(stderr, "pcm differs from the golden decoder (max|diff|=%.8f)\n", maxdiff);
            return 1;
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
