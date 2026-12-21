// VoxCPM2 runtime test: runs the pack against the Python-reference goldens in this directory
// (dumped from the release with SEED 1986: prefill hiddens, the step-0 patch, the VAE encode/
// decode pair, and the zero-shot + continuation e2e waves; wave goldens are BF16).
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/core/model_file.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/voxcpm2/pack.hpp"
#include "models/voxcpm2/runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using basalt::models::voxcpm2::Runtime;
using basalt::models::voxcpm2::SynthOutput;
using basalt::models::voxcpm2::SynthParams;
using basalt::models::voxcpm2::TextEncode;

static const char* TEXT = "听力第一节：听对话，选择正确答案。每组对话读一遍，问题读一遍。";
static const char* TEXT2 = "第二节：听对话，选择正确答案。每组对话读一遍，问题读一遍。";
// text_tokens.json: m.text_tokenizer(TEXT)
static const int32_t GOLD_IDS[] = {
    59320, 60140, 59511, 59438, 59382, 59773, 70,    60140, 59443, 59827, 65,    59606, 59962, 59605, 59699, 59774,
    59533, 66,    59762, 59649, 59443, 59827, 59991, 59382, 60679, 65,    59603, 59525, 59991, 59382, 60679, 66,
};

static bool read_f32(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg() / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (out.size() * 4));
    return (bool) f;
}

// Wave goldens are stored BF16 to keep the committed fixtures small; expanding back is exact for
// the cosine bounds the checks use.
static bool read_bf16(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::vector<uint16_t> raw((size_t) f.tellg() / 2);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) (raw.size() * 2));
    if (!f) return false;
    out.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const uint32_t u = (uint32_t) raw[i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return true;
}

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

static double rms(const std::vector<float>& a) {
    double s = 0;
    for (float v : a) s += (double) v * (double) v;
    return a.empty() ? 0.0 : std::sqrt(s / (double) a.size());
}

static bool check_golden(const char* name, const std::vector<float>& got, const std::vector<float>& gold,
                         size_t expect, double min_cos, int& failures) {
    if (got.size() != expect || gold.size() != expect) {
        std::fprintf(stderr, "  %-18s bad size got=%zu gold=%zu expect=%zu\n", name, got.size(), gold.size(), expect);
        ++failures;
        return false;
    }
    const double cos = cosine(got, gold);
    if (cos < min_cos) {
        std::fprintf(stderr, "  %-18s cosine %.6f < %.6f\n", name, cos, min_cos);
        ++failures;
        return false;
    }
    size_t exact = 0;
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] == gold[i]) ++exact;
    std::printf("  %-18s n=%7zu cos=%.6f exact=%zu ok\n", name, got.size(), cos, exact);
    return true;
}

int main() {
    const char* pack = std::getenv("BASALT_VOXCPM2_PACK");
    if (!pack || !*pack) {
        std::fprintf(stderr, "voxcpm2_runtime_test: skip (BASALT_VOXCPM2_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "voxcpm2_runtime_test: skip (no GPU)\n");
        return 77;
    }
    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> vj, tj, mer;
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(file.range("tokenizer/token_type.json"), tj, err) ||
        !basalt::core::read_range(file.range("tokenizer/merges.txt"), mer, err)) {
        std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
        return 1;
    }
    basalt::program::Tokenizer tok;
    // The adapter's contract: whole-span pieces, SentencePiece-style BPE (no NFC, no ignore_merges).
    tok.set_pretokenize([](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size) ends.push_back(size);
    });
    tok.set_sentencepiece(true);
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
    if (!rt.load(pack, err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    const std::string dir = VOXCPM2_GOLDEN_DIR;
    int failures = 0;

    // ---- tokenizer (the runtime prepends the leading space and applies the pack's CJK split table; the
    // raw encode must show both here, mirroring synthesize.cuh's enc)
    {
        std::vector<int32_t> ids;
        if (!encode(std::string(" ") + TEXT, ids, err)) {
            std::fprintf(stderr, "  encode: %s\n", err.c_str());
            return 1;
        }
        std::unordered_map<int32_t, std::vector<int32_t>> remap;
        const basalt::core::Json* kv = file.meta().get("gguf_kv");
        const basalt::core::Json* tbls = kv ? kv->get("voxcpm2.cjk_split") : nullptr;
        std::vector<std::pair<int32_t, std::vector<int32_t>>> table;
        std::string jw;
        bool jok = true;
        if (tbls && tbls->is_string()) {
            jok = basalt::models::voxcpm2::parse_cjk_split(tbls->s, table, jw);
        } else {
            jok = false;
            jw = "voxcpm2.cjk_split not a string";
        }
        if (jok) {
            for (const auto& row : table) remap.emplace(row.first, row.second);
        } else {
            std::fprintf(stderr, "  cjk_split: %s\n", jw.c_str());
        }
        std::vector<int32_t> remapped;
        for (int32_t id : ids) {
            const auto it = remap.find(id);
            if (it == remap.end() || it->second.empty()) remapped.push_back(id);
            else remapped.insert(remapped.end(), it->second.begin(), it->second.end());
        }
        ids.swap(remapped);
        const bool same = ids.size() == std::size(GOLD_IDS) && std::equal(ids.begin(), ids.end(), GOLD_IDS);
        if (!same) {
            std::fprintf(stderr, "  %-18s ids differ (got %zu)\n", "text_tokens", ids.size());
            ++failures;
        } else {
            std::printf("  %-18s %zu ids exact\n", "text_tokens", ids.size());
        }
    }

    std::vector<float> prompt;
    if (!read_f32(dir + "/gold_vae_input.f32", prompt) || prompt.size() != 102400) {
        std::fprintf(stderr, "missing gold_vae_input.f32\n");
        return 1;
    }

    // ---- VAE encode/decode (left-padded prompt -> (160,64) latents -> 307200 samples)
    {
        std::vector<float> lat;
        int n = 0;
        if (!rt.encode_waveform(prompt.data(), (int) prompt.size(), 16000, lat, n, err)) {
            std::fprintf(stderr, "  encode_waveform: %s\n", err.c_str());
            return 1;
        }
        if (n != 160) {
            std::fprintf(stderr, "  encode_waveform n=%d, expected 160\n", n);
            ++failures;
        }
        std::vector<float> gold_lat, gold_mu;
        if (!read_f32(dir + "/gold_vae_latent.f32", gold_lat) || !read_f32(dir + "/gold_mu_ref.f32", gold_mu)) {
            std::fprintf(stderr, "missing vae goldens\n");
            return 1;
        }
        check_golden("vae_latent", lat, gold_lat, 160 * 64, 0.9999, failures);
        // gold_mu_ref is the same tensor channel-major (64,160): checks the transposition itself
        std::vector<float> as_chan((size_t) 64 * 160);
        for (int t = 0; t < 160; ++t)
            for (int c = 0; c < 64; ++c) as_chan[(size_t) c * 160 + t] = lat[(size_t) t * 64 + c];
        check_golden("vae_latent_chan", as_chan, gold_mu, 160 * 64, 0.9999, failures);

        std::vector<float> wave, gold_wave;
        if (!rt.decode_latents(lat.data(), n, wave, err)) {
            std::fprintf(stderr, "  decode_latents: %s\n", err.c_str());
            return 1;
        }
        if (!read_bf16(dir + "/gold_vae_wave.bf16", gold_wave)) {
            std::fprintf(stderr, "missing gold_vae_wave.bf16\n");
            return 1;
        }
        check_golden("vae_wave", wave, gold_wave, 307200, 0.9999, failures);
    }

    // ---- prefill hiddens + step-0 patch (zero-shot, SEED 1986)
    {
        SynthParams p;
        p.text = TEXT;
        p.max_gen_steps = 1;
        p.min_gen_steps = 1;
        p.debug_capture = true;
        SynthOutput out;
        if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
            std::fprintf(stderr, "  debug synth: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> lm, res, dit, gold_lm, gold_res, gold_dit, gold_patch;
        if (!rt.debug_hiddens(lm, res, dit)) {
            std::fprintf(stderr, "  debug_hiddens: nothing captured\n");
            ++failures;
        }
        if (!read_f32(dir + "/gold_lm_hidden.f32", gold_lm) ||
            !read_f32(dir + "/gold_residual_hidden.f32", gold_res) ||
            !read_f32(dir + "/gold_dit_hidden.f32", gold_dit) ||
            !read_f32(dir + "/gold_first_patch.f32", gold_patch)) {
            std::fprintf(stderr, "missing hidden goldens\n");
            return 1;
        }
        check_golden("lm_hidden", lm, gold_lm, 2048, 0.9999, failures);
        check_golden("residual_hidden", res, gold_res, 2048, 0.9999, failures);
        check_golden("dit_hidden", dit, gold_dit, 2048, 0.9999, failures);
        check_golden("first_patch", out.latents, gold_patch, 4 * 64, 0.99, failures);
    }

    // ---- e2e zero-shot and continuation
    struct E2e {
        const char* name;
        std::string text, ref_transcript;
        bool with_prompt;
        size_t samples;
        double want_rms;
    };
    const E2e runs[] = {
        {"e2e_zero", TEXT, "", false, 353280, 0.131732},
        {"e2e_cont", TEXT2, TEXT, true, 238080, 0.172090},
    };
    for (const E2e& r : runs) {
        SynthParams p;
        p.text = r.text;
        p.seed = 1986;
        if (r.with_prompt) {
            p.reference_pcm = prompt.data();
            p.reference_samples = (int) prompt.size();
            p.reference_rate = 16000;
            p.reference_transcript = r.ref_transcript;
        }
        SynthOutput out;
        if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
            std::fprintf(stderr, "  %s: %s\n", r.name, err.c_str());
            ++failures;
            continue;
        }
        std::vector<float> gold;
        if (!read_bf16(dir + (std::string("/gold_") + r.name + ".bf16").c_str(), gold)) {
            std::fprintf(stderr, "  missing gold_%s.bf16\n", r.name);
            return 1;
        }
        if (out.pcm.size() != r.samples) {
            std::fprintf(stderr, "  %-18s size %zu, expected %zu (frames=%d)\n", r.name, out.pcm.size(), r.samples,
                         out.frames);
            ++failures;
        }
        const double got_rms = rms(out.pcm), dr = std::fabs(got_rms - r.want_rms);
        if (dr > 0.03) {
            std::fprintf(stderr, "  %-18s rms %.6f, golden %.6f\n", r.name, got_rms, r.want_rms);
            ++failures;
        }
        check_golden(r.name, out.pcm, gold, r.samples, 0.99, failures);
    }

    {
        // Concurrency: two threads synthesize the same params at once; outputs must be bit-identical
        // to each other and to a serial run. The tokenizer behind encode is not thread-safe, so the
        // lock mirrors the adapter's encode mutex.
        SynthParams cp;
        cp.text = TEXT2;
        cp.seed = 1986;
        cp.reference_pcm = prompt.data();
        cp.reference_samples = (int) prompt.size();
        cp.reference_rate = 16000;
        cp.reference_transcript = TEXT;
        cp.max_gen_steps = 2;
        cp.min_gen_steps = 2;
        std::mutex emu;
        TextEncode mencode = [&](const std::string& s, std::vector<int32_t>& ids, std::string& e) -> bool {
            std::lock_guard<std::mutex> lk(emu);
            return encode(s, ids, e);
        };
        const auto noop = [] { return false; };
        SynthOutput ser, a, b;
        std::string ea, eb, ec;
        if (!rt.synthesize(cp, encode, ser, noop, ea)) {
            std::fprintf(stderr, "  concurrent serial ref: %s\n", ea.c_str());
            ++failures;
        } else {
            const auto run = [&](SynthOutput& o, std::string& e) { rt.synthesize(cp, mencode, o, noop, e); };
            std::thread t1(run, std::ref(a), std::ref(eb)), t2(run, std::ref(b), std::ref(ec));
            t1.join();
            t2.join();
            const auto same = [](const SynthOutput& x, const SynthOutput& y) {
                return x.frames == y.frames && x.codes == y.codes && x.latents == y.latents && x.pcm == y.pcm;
            };
            if (!a.frames && !b.frames) {
                std::fprintf(stderr, "  concurrent_2way synthesize failed: %s / %s\n", eb.c_str(), ec.c_str());
                ++failures;
            } else if (!same(ser, a) || !same(ser, b)) {
                std::fprintf(stderr, "  concurrent_2way outputs differ from serial\n");
                ++failures;
            } else {
                std::printf("  %-18s 2 threads == serial exact\n", "concurrent_2way");
            }
        }
    }
    return failures ? 1 : 0;
}
