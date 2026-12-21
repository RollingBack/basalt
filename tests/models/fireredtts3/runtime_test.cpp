// FireRedTTS3 runtime test: runs the Base and Instruct packs against Python-reference golden fixtures.
#define _CRT_SECURE_NO_WARNINGS
#include "basalt/core/model_file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/fireredtts3/runtime.hpp"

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
#include <vector>

using basalt::models::fireredtts3::Runtime;
using basalt::models::fireredtts3::SynthOutput;
using basalt::models::fireredtts3::SynthParams;
using basalt::models::fireredtts3::TextEncode;

static bool read_f32(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg() / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (out.size() * 4));
    return (bool) f;
}

static bool read_wav_f32_mono(const std::string& path, std::vector<float>& pcm, int& rate) {
    std::ifstream wf(path, std::ios::binary);
    std::string wb((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
    if (wb.size() < 44) return false;
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(wb.data());
    uint32_t fmt = 0, ch = 0, bits = 0, data_off = 0, data_size = 0;
    rate = 0;
    for (size_t at = 12; at + 8 <= wb.size();) {
        const uint32_t sz = (uint32_t) pb[at + 4] | ((uint32_t) pb[at + 5] << 8) |
                            ((uint32_t) pb[at + 6] << 16) | ((uint32_t) pb[at + 7] << 24);
        if (std::memcmp(pb + at, "fmt ", 4) == 0 && at + 24 <= wb.size()) {
            fmt = (uint32_t) pb[at + 8] | ((uint32_t) pb[at + 9] << 8);
            ch = (uint32_t) pb[at + 10] | ((uint32_t) pb[at + 11] << 8);
            rate = (int) ((uint32_t) pb[at + 12] | ((uint32_t) pb[at + 13] << 8) |
                          ((uint32_t) pb[at + 14] << 16) | ((uint32_t) pb[at + 15] << 24));
            bits = (uint32_t) pb[at + 22] | ((uint32_t) pb[at + 23] << 8);
        } else if (std::memcmp(pb + at, "data", 4) == 0) {
            data_off = (uint32_t) at + 8;
            data_size = sz;
        }
        at += 8u + sz + (sz & 1u);
    }
    if (fmt != 3 || ch != 1 || bits != 32 || !data_off || data_off + data_size > wb.size()) return false;
    pcm.resize(data_size / 4);
    std::memcpy(pcm.data(), pb + data_off, data_size);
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
    std::printf("  %-18s n=%6zu cos=%.6f ok\n", name, got.size(), cos);
    return true;
}

int main() {
    const char* pack = std::getenv("BASALT_FIREREDTTS3_PACK");
    if (!pack || !*pack) {
        std::fprintf(stderr, "fireredtts3_runtime_test: skip (BASALT_FIREREDTTS3_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "fireredtts3_runtime_test: skip (no GPU)\n");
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
    tok.set_pretokenize(&basalt::program::tokenizer::pretok_qwen2);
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
    const std::string dir = FIREREDTTS3_GOLDEN_DIR;
    std::vector<float> ref;
    int rate = 0;
    if (!read_wav_f32_mono(dir + "/spk_fixture.wav", ref, rate)) {
        std::fprintf(stderr, "cannot read spk_fixture.wav\n");
        return 1;
    }
    std::printf("fireredtts3_runtime_test: %s\n", rt.is_base() ? "base" : "instruct");
    int failures = 0;

    if (rt.is_base()) {
        std::vector<float> lat;
        int nlat = 0;
        if (!rt.encode_waveform(ref.data(), (int) ref.size(), rate, lat, nlat, err)) {
            std::fprintf(stderr, "  encode_waveform: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> gold_lat;
        if (!read_f32(dir + "/base_prompt_latents.f32", gold_lat)) {
            std::fprintf(stderr, "missing base_prompt_latents.f32\n");
            return 1;
        }
        if (nlat != 28) {
            std::fprintf(stderr, "  encode_waveform nlat=%d, expected 28\n", nlat);
            ++failures;
        }
        check_golden("base_prompt_lat", lat, gold_lat, 28 * 64, 0.999, failures);

        SynthParams p;
        p.text = "Hello world.";
        p.language = "English";
        p.reference_pcm = ref.data();
        p.reference_samples = (int) ref.size();
        p.reference_rate = rate;
        p.seed = 1234;
        p.max_gen_steps = 2;
        p.min_gen_steps = 1;
        p.n_timesteps = 2;
        p.inference_cfg = 2.0f;
        {
            SynthParams bad = p;
            bad.language = "<|Nope|>";
            SynthOutput sink;
            std::string berr;
            if (rt.synthesize(bad, encode, sink, [] { return false; }, berr))
                failures++;
            else
                std::printf("  %-18s rejected bad language\n", "base_language");
        }
        SynthOutput out;
        if (!rt.synthesize(p, encode, out, [] { return false; }, err)) {
            std::fprintf(stderr, "  base synth: %s\n", err.c_str());
            return 1;
        }
        if (out.frames != 2) {
            std::fprintf(stderr, "  base frames=%d, expected 2\n", out.frames);
            ++failures;
        }
        std::vector<float> gold_gen_lat, gold_gen_audio;
        if (!read_f32(dir + "/base_gen_latents.f32", gold_gen_lat) ||
            !read_f32(dir + "/base_gen_audio.f32", gold_gen_audio)) {
            std::fprintf(stderr, "missing base golden files\n");
            return 1;
        }
        check_golden("base_gen_latents", out.latents, gold_gen_lat, 2 * 4 * 64, 0.999, failures);
        check_golden("base_gen_audio", out.pcm, gold_gen_audio, 2 * 4 * 960, 0.999, failures);

        SynthParams pl = p;
        pl.max_gen_steps = 20;
        pl.min_gen_steps = 20;
        pl.n_timesteps = 10;
        SynthOutput outl;
        if (!rt.synthesize(pl, encode, outl, [] { return false; }, err)) {
            std::fprintf(stderr, "  base long synth: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> gold_long_lat, gold_long_audio;
        if (!read_f32(dir + "/base_long_gen_latents.f32", gold_long_lat) ||
            !read_f32(dir + "/base_long_gen_audio.f32", gold_long_audio)) {
            std::fprintf(stderr, "missing base long golden files\n");
            return 1;
        }
        if (outl.frames != 20) {
            std::fprintf(stderr, "  base_long frames=%d, expected 20\n", outl.frames);
            ++failures;
        }
        check_golden("base_long_latents", outl.latents, gold_long_lat, 20 * 4 * 64, 0.999, failures);
        check_golden("base_long_audio", outl.pcm, gold_long_audio, 20 * 4 * 960, 0.999, failures);
    } else {
        SynthParams base;
        base.reference_pcm = ref.data();
        base.reference_samples = (int) ref.size();
        base.reference_rate = rate;
        base.max_gen_steps = 2;
        base.min_gen_steps = 1;
        base.n_timesteps = 2;
        base.seed = 1234;

        struct Case {
            const char* name;
            SynthParams p;
            const char* lat_gold;
            const char* aud_gold;
            double min_lat_cos, min_aud_cos;
            const char* codes_gold;
        };
        SynthParams tts = base;
        tts.text = "Hi there.";
        tts.reference_transcript = "Hello.";
        tts.inference_cfg = 2.0f;
        SynthParams ac = base;
        ac.instruct = "Speak faster.";
        ac.inference_cfg = 1.2f;
        SynthParams sem = base;
        sem.instruct = "Identify the language of the speech.";
        sem.inference_cfg = 1.2f;
        SynthParams vd = base;
        vd.reference_pcm = nullptr;
        vd.reference_samples = 0;
        vd.instruct = "A cheerful young female voice.";
        vd.text = "Hello world.";
        vd.inference_cfg = 1.2f;
        vd.seed = 2;
        const Case cases[] = {
            {"tts_clone", tts, "tts_gen_only_latents.f32", "tts_gen_audio.f32", 0.999, 0.999, nullptr},
            {"acoustic", ac, "ac_gen_latents.f32", "ac_gen_audio.f32", 0.999, 0.999, nullptr},
            {"semantic", sem, "sem_gen_latents.f32", "sem_gen_audio.f32", 0.999, 0.999, "sem_text_ids.f32"},
        };
        for (const Case& c : cases) {
            SynthOutput out;
            if (!rt.synthesize(c.p, encode, out, [] { return false; }, err)) {
                std::fprintf(stderr, "  %-12s synth: %s\n", c.name, err.c_str());
                ++failures;
                continue;
            }
            if (out.frames != 2) {
                std::fprintf(stderr, "  %-12s frames=%d, expected 2\n", c.name, out.frames);
                ++failures;
            }
            std::vector<float> gl, ga;
            if (!read_f32(dir + "/" + c.lat_gold, gl) || !read_f32(dir + "/" + c.aud_gold, ga)) {
                std::fprintf(stderr, "  %-12s missing golden files\n", c.name);
                return 1;
            }
            check_golden((std::string(c.name) + "_lat").c_str(), out.latents, gl, 2 * 4 * 64, c.min_lat_cos,
                         failures);
            check_golden((std::string(c.name) + "_aud").c_str(), out.pcm, ga, 2 * 4 * 960, c.min_aud_cos, failures);
            if (c.codes_gold) {
                std::vector<float> gt;
                if (!read_f32(dir + "/" + c.codes_gold, gt)) {
                    std::fprintf(stderr, "  %-12s missing %s\n", c.name, c.codes_gold);
                    return 1;
                }
                bool same = out.codes.size() == gt.size();
                for (size_t i = 0; same && i < gt.size(); ++i) same = (float) out.codes[i] == gt[i];
                if (!same) {
                    std::fprintf(stderr, "  %-12s generated text tokens differ\n", c.name);
                    ++failures;
                } else {
                    std::printf("  %-18s %zu tokens exact\n", "semantic_codes", out.codes.size());
                }
            }
        }
        {
            SynthParams al = ac;
            al.max_gen_steps = 7;
            al.min_gen_steps = 7;
            al.n_timesteps = 10;
            SynthOutput out;
            if (!rt.synthesize(al, encode, out, [] { return false; }, err)) {
                std::fprintf(stderr, "  acoustic long synth: %s\n", err.c_str());
                ++failures;
            } else {
                if (out.frames != 7) {
                    std::fprintf(stderr, "  acoustic_long frames=%d, expected 7\n", out.frames);
                    ++failures;
                }
                std::vector<float> gl, ga;
                if (!read_f32(dir + "/ac_long_gen_latents.f32", gl) ||
                    !read_f32(dir + "/ac_long_gen_audio.f32", ga)) {
                    std::fprintf(stderr, "  acoustic long missing golden files\n");
                    return 1;
                }
                check_golden("acoustic_long_lat", out.latents, gl, 7 * 4 * 64, 0.999, failures);
                check_golden("acoustic_long_aud", out.pcm, ga, 7 * 4 * 960, 0.999, failures);
            }
        }
        {
            SynthOutput out;
            if (!rt.synthesize(vd, encode, out, [] { return false; }, err)) {
                std::fprintf(stderr, "  voice_design synth: %s\n", err.c_str());
                ++failures;
            } else {
                std::vector<float> gt;
                bool codes_ok = read_f32(dir + "/vd_text_ids.f32", gt) && out.codes.size() == gt.size();
                for (size_t i = 0; codes_ok && i < gt.size(); ++i) codes_ok = (float) out.codes[i] == gt[i];
                if (!codes_ok) {
                    std::fprintf(stderr, "  voice_design generated text tokens differ (got=%zu want=%zu)\n",
                                 out.codes.size(), gt.size());
                    ++failures;
                } else {
                    std::printf("  %-18s %zu tokens exact\n", "voice_design_codes", out.codes.size());
                }
                std::vector<float> gl, ga;
                if (!read_f32(dir + "/vd_gen_latents.f32", gl) || !read_f32(dir + "/vd_gen_audio.f32", ga)) {
                    std::fprintf(stderr, "  voice_design missing golden files\n");
                    return 1;
                }
                if (out.frames != 2) {
                    std::fprintf(stderr, "  voice_design frames=%d, expected 2\n", out.frames);
                    ++failures;
                }
                check_golden("voice_design_lat", out.latents, gl, 2 * 4 * 64, 0.999, failures);
                check_golden("voice_design_aud", out.pcm, ga, 2 * 4 * 960, 0.999, failures);

                SynthParams vdl = vd;
                vdl.max_gen_steps = 20;
                vdl.min_gen_steps = 20;
                vdl.n_timesteps = 10;
                SynthOutput outl;
                if (!rt.synthesize(vdl, encode, outl, [] { return false; }, err)) {
                    std::fprintf(stderr, "  voice_design long synth: %s\n", err.c_str());
                    ++failures;
                } else {
                    bool codes_ok_l = outl.codes.size() == gt.size();
                    for (size_t i = 0; codes_ok_l && i < gt.size(); ++i) codes_ok_l = (float) outl.codes[i] == gt[i];
                    if (!codes_ok_l) {
                        std::fprintf(stderr, "  voice_design long text tokens differ\n");
                        ++failures;
                    }
                    std::vector<float> gll, gla;
                    if (!read_f32(dir + "/vd_long_gen_latents.f32", gll) ||
                        !read_f32(dir + "/vd_long_gen_audio.f32", gla)) {
                        std::fprintf(stderr, "  voice_design long missing golden files\n");
                        return 1;
                    }
                    if (outl.frames != 20) {
                        std::fprintf(stderr, "  voice_design_long frames=%d, expected 20\n", outl.frames);
                        ++failures;
                    }
                    check_golden("voice_design_long_lat", outl.latents, gll, 20 * 4 * 64, 0.999, failures);
                    check_golden("voice_design_long_aud", outl.pcm, gla, 20 * 4 * 960, 0.999, failures);
                }
            }
        }
    }

    {
        // Concurrency: two threads synthesize the same params at once. Outputs
        // must be bit-identical to each other and to a serial run (catches
        // cross-stream DevicePool/scratch races). The tokenizer behind encode
        // is not thread-safe, so the lock mirrors the adapter's encode mutex.
        SynthParams cp;
        if (rt.is_base()) {
            cp.text = "Hello world.";
            cp.language = "English";
            cp.reference_pcm = ref.data();
            cp.reference_samples = (int) ref.size();
            cp.reference_rate = rate;
            cp.seed = 1234;
            cp.inference_cfg = 2.0f;
        } else {
            cp.instruct = "A cheerful young female voice.";
            cp.text = "Hello world.";
            cp.seed = 2;
            cp.inference_cfg = 1.2f;
        }
        cp.max_gen_steps = 2;
        cp.min_gen_steps = 1;
        cp.n_timesteps = 2;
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
