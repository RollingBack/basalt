// src/program/serve/session_speak.cpp - SPEAK command: Drama 3 TTS over the line protocol.
#include "session_runtime.hpp"

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <vector>

namespace basalt::program::serve {
namespace {

std::string b64_encode(const uint8_t* data, size_t n) {
    static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = ((uint32_t) data[i] << 16) | ((i + 1 < n ? data[i + 1] : 0u) << 8) | (i + 2 < n ? data[i + 2] : 0u);
        out.push_back(k[(v >> 18) & 63]);
        out.push_back(k[(v >> 12) & 63]);
        out.push_back(i + 1 < n ? k[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < n ? k[v & 63] : '=');
    }
    return out;
}

bool b64_decode(const std::string& in, std::vector<uint8_t>& out, std::string& err) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    out.clear();
    uint32_t buf = 0;
    int bits = 0;
    for (char c : in) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        const int v = val(c);
        if (v < 0) {
            err = "bad base64";
            return false;
        }
        buf = (buf << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) ((buf >> bits) & 0xff));
        }
    }
    if (bits >= 6) {
        err = "bad base64";
        return false;
    }
    return true;
}

bool wav_to_f32(const uint8_t* data, size_t n, std::vector<float>& pcm, int& rate, std::string& err) {
    if (!data || n < 44 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        err = "reference: not a wav";
        return false;
    }
    const auto u16 = [](const uint8_t* p) -> uint16_t {
        return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
    };
    const auto u32 = [](const uint8_t* p) -> uint32_t {
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };
    size_t off = 12;
    const uint8_t* audio = nullptr;
    size_t audio_n = 0;
    uint16_t fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    bool have_fmt = false;
    while (off + 8 <= n) {
        const uint8_t* id = data + off;
        const uint32_t sz = u32(data + off + 4);
        off += 8;
        if (off + sz > n) break;
        if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
            fmt = u16(data + off);
            ch = u16(data + off + 2);
            sr = u32(data + off + 4);
            bps = u16(data + off + 14);
            have_fmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            audio = data + off;
            audio_n = sz;
            break;
        }
        off += sz + (sz & 1);
    }
    if (!audio || !have_fmt || ch < 1 || ch > 32 || sr < 1 || sr > 384000 || (fmt != 1 && fmt != 3)) {
        err = "reference: unsupported wav";
        return false;
    }
    if (!((fmt == 1 && bps == 16) || (fmt == 3 && bps == 32))) {
        err = "reference: need pcm16 or float32 wav";
        return false;
    }
    const size_t frame_bytes = (size_t) ch * (bps / 8);
    const size_t frames = audio_n / frame_bytes;
    rate = (int) sr;
    pcm.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        double acc = 0;
        for (int c = 0; c < ch; ++c) {
            const uint8_t* p = audio + (i * ch + c) * frame_bytes;
            if (fmt == 1) {
                const uint16_t raw = u16(p);
                int16_t s;
                std::memcpy(&s, &raw, sizeof(s));
                acc += (double) s / 32768.0;
            } else {
                const uint32_t raw = u32(p);
                float f;
                std::memcpy(&f, &raw, sizeof(f));
                acc += (double) f;
            }
        }
        pcm[i] = (float) (acc / ch);
    }
    return true;
}

}  // namespace

void Runtime::speak_command(const std::string& /*cmd*/) {
    std::printf("ERR SPEAK: this model has no speech path\n");
    std::fflush(stdout);
}

void SessionRuntime::speak_command(const std::string& cmd) {
    if (!adapter_ || !adapter_->has_speech()) {
        std::printf("ERR SPEAK: this model has no speech path\n");
        std::fflush(stdout);
        return;
    }
    stop_req.store(false);
    // SPEAK <max_frames> [k=v ...] @<seq>
    std::istringstream is(cmd);
    std::string word;
    is >> word;   // SPEAK
    int max_frames = 256;
    uint64_t seq = 0;
    bool got_seq = false;
    while (is >> word) {
        if (!word.empty() && word[0] == '@') {
            char* end = nullptr;
            errno = 0;
            const unsigned long long v = std::strtoull(word.c_str() + 1, &end, 10);
            if (end != word.c_str() + 1 && *end == '\0' && errno == 0) {
                seq = (uint64_t) v;
                got_seq = true;
            }
        } else if (word.find('=') == std::string::npos) {
            char* end = nullptr;
            errno = 0;
            const long v = std::strtol(word.c_str(), &end, 10);
            if (end != word.c_str() && *end == '\0' && errno == 0 && v >= 1 &&
                v <= basalt::model::ModelAdapter::kMaxSpeakFrames)
                max_frames = (int) v;
            else {
                std::printf("ERR SPEAK: bad max_frames (1..%d)\n", basalt::model::ModelAdapter::kMaxSpeakFrames);
                std::fflush(stdout);
                return;
            }
        }
    }
    if (!got_seq) {
        std::printf("ERR SPEAK: missing body handle\n");
        std::fflush(stdout);
        return;
    }
    std::string body;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = speak_bodies.find(seq);
        if (it == speak_bodies.end()) {
            std::printf("ERR SPEAK: unknown body @%llu\n", (unsigned long long) seq);
            std::fflush(stdout);
            return;
        }
        body = std::move(it->second);
        speak_bodies.erase(it);
    }

    basalt::core::Json root;
    std::string jerr;
    if (!basalt::core::parse_json(body.c_str(), body.size(), root, jerr) || !root.is_object()) {
        std::printf("ERR SPEAK: bad json: %s\n", jerr.c_str());
        std::fflush(stdout);
        return;
    }
    const basalt::core::Json* text_j = root.get("text");
    if (!text_j || !text_j->is_string() || text_j->s.empty()) {
        std::printf("ERR SPEAK: missing text\n");
        std::fflush(stdout);
        return;
    }
    std::string ref_transcript;
    if (const basalt::core::Json* rt = root.get("reference_transcript"); rt && rt->is_string()) ref_transcript = rt->s;
    std::vector<float> ref_pcm;
    int ref_rate = 44100;
    bool have_ref = false;
    if (const basalt::core::Json* rb = root.get("reference_wav_b64"); rb && rb->is_string() && !rb->s.empty()) {
        std::vector<uint8_t> raw;
        std::string err;
        if (!b64_decode(rb->s, raw, err) || !wav_to_f32(raw.data(), raw.size(), ref_pcm, ref_rate, err)) {
            std::printf("ERR SPEAK: %s\n", err.c_str());
            std::fflush(stdout);
            return;
        }
        have_ref = true;
        if (ref_transcript.empty()) {
            std::printf("ERR SPEAK: reference_transcript is required with reference audio\n");
            std::fflush(stdout);
            return;
        }
        if (ref_pcm.size() > (size_t) INT32_MAX) {
            std::printf("ERR SPEAK: reference audio is too long\n");
            std::fflush(stdout);
            return;
        }
    }
    auto integral = [](const basalt::core::Json* j, double lo, double hi, double& out) -> bool {
        if (!j || !j->is_number()) return false;
        const double d = j->num();
        if (!std::isfinite(d) || d != std::floor(d) || d < lo || d > hi) return false;
        out = d;
        return true;
    };
    if (const basalt::core::Json* mf = root.get("max_frames"); mf) {
        double d = 0;
        if (!integral(mf, 1, basalt::model::ModelAdapter::kMaxSpeakFrames, d)) {
            std::printf("ERR SPEAK: max_frames must be an integer 1..%d\n",
                        basalt::model::ModelAdapter::kMaxSpeakFrames);
            std::fflush(stdout);
            return;
        }
        max_frames = (int) d;
    }
    float temperature = 0.7f, top_p = 0.7f;
    int top_k = 30;
    uint64_t seed = 0;
    auto read_float = [&](const char* name, float lo, float hi, float& dst) -> bool {
        const basalt::core::Json* v = root.get(name);
        if (!v) return true;
        if (!v->is_number() || !std::isfinite(v->num()) || v->num() < lo || v->num() > hi) return false;
        dst = (float) v->num();
        return true;
    };
    if (!read_float("temperature", 0.0f, 5.0f, temperature)) {
        std::printf("ERR SPEAK: temperature must be in [0, 5]\n");
        std::fflush(stdout);
        return;
    }
    if (!read_float("top_p", 1e-6f, 1.0f, top_p)) {
        std::printf("ERR SPEAK: top_p must be in (0, 1]\n");
        std::fflush(stdout);
        return;
    }
    if (const basalt::core::Json* tk = root.get("top_k"); tk) {
        double d = 0;
        if (!integral(tk, 1, 4096, d)) {
            std::printf("ERR SPEAK: top_k must be an integer 1..4096\n");
            std::fflush(stdout);
            return;
        }
        top_k = (int) d;
    }
    if (const basalt::core::Json* sd = root.get("seed"); sd) {
        double d = 0;
        if (!integral(sd, 0, 9007199254740991.0, d)) {
            std::printf("ERR SPEAK: seed must be a non-negative integer\n");
            std::fflush(stdout);
            return;
        }
        seed = (uint64_t) d;
    }

    std::string err;
    if (const auto r = adapter_->ensure_speech(o.model); !r.ok()) {
        std::printf("ERR SPEAK: %s\n", r.message.c_str());
        std::fflush(stdout);
        return;
    }

    // Clear solo conversation so voice KV starts clean.
    clear_solo_book();
    live.clear();
    if (const basalt::model::Result r = session().prepare(); !r.ok()) {
        std::printf("ERR SPEAK: prepare: %s\n", r.message.c_str());
        std::fflush(stdout);
        return;
    }

    basalt::model::ModelAdapter::SpeakRequest req;
    req.text = text_j->s;
    req.reference_transcript = ref_transcript;
    req.reference_pcm = ref_pcm.empty() ? nullptr : ref_pcm.data();
    req.reference_samples = (int) ref_pcm.size();
    req.reference_rate = ref_rate;
    bool streaming = false;
    if (const basalt::core::Json* st = root.get("stream"); st && st->type == basalt::core::Json::Type::Bool)
        streaming = st->b;
    req.max_new_frames = max_frames;
    // First chunk ASAP for TTFA; then steadier 8-frame emits (~93 ms @ 512 samples/frame).
    req.emit_every_frames = streaming ? 2 : 0;
    req.emit_steady_frames = streaming ? 8 : 0;
    req.n_vocab = (int) model_.desc().n_vocab;
    req.n_embd = (int) model_.desc().n_embd;
    req.max_context = (int) o.max_context;
    req.temperature = temperature;
    req.top_k = top_k;
    req.top_p = top_p;
    req.seed = seed;
    (void) have_ref;

    auto encode_text = [&](const std::string& segment, std::vector<int32_t>& ids, std::string& e) -> bool {
        if (!text_tokenizer_note.empty()) {
            e = text_tokenizer_note;
            return false;
        }
        std::vector<basalt::program::Tokenizer::Span> spans;
        std::vector<size_t> cuts;
        return text_tokenizer.encode(segment, /*parse_special=*/true, spans, cuts, ids, e);
    };

    const auto t0 = Clock::now();
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;
    int frames_out = 0;
    bool emit_ok = true;

    auto emit = [&](const float* pcm, int n) -> bool {
        if (stop_req.load()) return false;
        std::vector<int16_t> s16((size_t) n);
        for (int i = 0; i < n; ++i) {
            const float x = std::clamp(pcm[i], -1.0f, 1.0f);
            s16[(size_t) i] = (int16_t) std::lrintf(x * 32767.0f);
        }
        const std::string b64 = b64_encode(reinterpret_cast<const uint8_t*>(s16.data()), s16.size() * sizeof(int16_t));
        std::printf("A %d %s\n", n, b64.c_str());
        std::fflush(stdout);
        return true;
    };

    auto stop = [&]() -> bool { return stop_req.load(); };

    const auto r = adapter_->speak(session(), req, encode_text, emit, stop, finish, frames_out);
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    decode_ms = total_ms;
    (void) prompt_ms;
    (void) emit_ok;

    if (!r.ok()) {
        std::printf("ERR SPEAK: %s\n", r.message.c_str());
        std::fflush(stdout);
        return;
    }
    if (finish.empty()) finish = "length";
    // DONE compatible with ProcessEngine._parse_done (zeros for unused draft/cache fields).
    std::printf("DONE %d %d %.1f %.1f %s 0 0 0 0 0 0 0 0.0 0 0 0 0.0\n", frames_out, 0, 0.0, decode_ms, finish.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
