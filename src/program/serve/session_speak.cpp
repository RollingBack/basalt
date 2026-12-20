// src/program/serve/session_speak.cpp - SPEAK command: Drama 3 TTS over the line protocol (multi-slot).
#include "session_runtime.hpp"

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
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
        out.push_back(i + 1 < n ? (k[(v >> 6) & 63]) : '=');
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

struct SpeakJob {
    struct RefAudio {
        std::vector<float> pcm;
        int rate = 44100;
        std::string transcript;
    };
    uint64_t id = 0;
    std::string text;
    std::string speaker;
    std::string language;
    std::string instruct;
    std::string ref_transcript;
    std::vector<float> ref_pcm;
    int ref_rate = 44100;
    std::vector<RefAudio> refs;
    int max_frames = 600;
    bool streaming = false;
    float temperature = 0.7f;
    float top_p = 0.7f;
    int top_k = 30;
    uint64_t seed = 0;
};

void print_speak_err(uint64_t id, const std::string& msg) {
    std::printf("SERR %llu SPEAK: %s\n", (unsigned long long) id, msg.c_str());
    std::fflush(stdout);
}

}  // namespace

void Runtime::speak_command(const std::string& /*cmd*/) {
    std::printf("ERR SPEAK: this model has no speech path\n");
    std::fflush(stdout);
}

void SessionRuntime::speak_command(const std::string& initial_cmd) {
    if (!adapter_ || !adapter_->has_speech()) {
        std::printf("ERR SPEAK: this model has no speech path\n");
        std::fflush(stdout);
        return;
    }
    stop_req.store(false);
    clear_solo_book();
    live.clear();
    bool speech_ready = false;

    auto encode_text = [&](const std::string& segment, std::vector<int32_t>& ids, std::string& e) -> bool {
        if (!text_tokenizer_note.empty()) {
            e = text_tokenizer_note;
            return false;
        }
        std::vector<basalt::program::Tokenizer::Span> spans;
        std::vector<size_t> cuts;
        return text_tokenizer.encode(segment, /*parse_special=*/true, spans, cuts, ids, e);
    };

    const int nslots = std::max(1, (int) sessions_.size());
    struct Active {
        bool busy = false;
        SpeakJob job;
        Clock::time_point t0{};
    };
    std::vector<Active> active((size_t) nslots);
    std::deque<SpeakJob> pending;

    auto parse_line = [&](const std::string& cmd, SpeakJob& job, std::string& perr) -> bool {
        std::istringstream is(cmd);
        std::string word;
        is >> word;   // SPEAK
        int max_frames = 600;
        uint64_t seq = 0;
        bool got_seq = false, got_id = false;
        while (is >> word) {
            if (!word.empty() && word[0] == '@') {
                char* end = nullptr;
                errno = 0;
                const unsigned long long v = std::strtoull(word.c_str() + 1, &end, 10);
                if (end != word.c_str() + 1 && *end == '\0' && errno == 0) {
                    seq = (uint64_t) v;
                    got_seq = true;
                }
            } else if (word.rfind("id=", 0) == 0) {
                char* end = nullptr;
                errno = 0;
                const unsigned long long v = std::strtoull(word.c_str() + 3, &end, 10);
                if (end != word.c_str() + 3 && *end == '\0' && errno == 0) {
                    job.id = (uint64_t) v;
                    got_id = true;
                }
            } else if (word.find('=') == std::string::npos) {
                char* end = nullptr;
                errno = 0;
                const long v = std::strtol(word.c_str(), &end, 10);
                if (end != word.c_str() && *end == '\0' && errno == 0 && v >= 1 &&
                    v <= basalt::model::ModelAdapter::kMaxSpeakFrames)
                    max_frames = (int) v;
                else {
                    perr = "bad max_frames (1.." + std::to_string(basalt::model::ModelAdapter::kMaxSpeakFrames) + ")";
                    return false;
                }
            }
        }
        if (!got_seq) {
            perr = "missing body handle";
            return false;
        }
        if (!got_id) job.id = seq;
        std::string body;
        {
            std::lock_guard<std::mutex> lk(gent_mu);
            const auto it = speak_bodies.find(seq);
            if (it == speak_bodies.end()) {
                perr = "unknown body @" + std::to_string((unsigned long long) seq);
                return false;
            }
            body = std::move(it->second);
            speak_bodies.erase(it);
        }
        basalt::core::Json root;
        std::string jerr;
        if (!basalt::core::parse_json(body.c_str(), body.size(), root, jerr) || !root.is_object()) {
            perr = "bad json: " + jerr;
            return false;
        }
        const basalt::core::Json* text_j = root.get("text");
        if (!text_j || !text_j->is_string() || text_j->s.empty()) {
            perr = "missing text";
            return false;
        }
        job.text = text_j->s;
        job.max_frames = max_frames;
        job.streaming = false;
        job.speaker.clear();
        job.language.clear();
        job.instruct.clear();
        if (const basalt::core::Json* sp = root.get("speaker"); sp && sp->is_string()) job.speaker = sp->s;
        if (const basalt::core::Json* lg = root.get("language"); lg && lg->is_string()) job.language = lg->s;
        if (const basalt::core::Json* ins = root.get("instruct"); ins && ins->is_string()) job.instruct = ins->s;
        if (const basalt::core::Json* st = root.get("stream"); st && st->type == basalt::core::Json::Type::Bool)
            job.streaming = st->b;
        if (const basalt::core::Json* rt = root.get("reference_transcript"); rt && rt->is_string())
            job.ref_transcript = rt->s;
        job.ref_pcm.clear();
        job.ref_rate = 44100;
        job.refs.clear();
        if (const basalt::core::Json* rbs = root.get("reference_wav_b64"); rbs && rbs->is_string() && !rbs->s.empty()) {
            std::vector<uint8_t> raw;
            std::string werr;
            if (!b64_decode(rbs->s, raw, werr) || !wav_to_f32(raw.data(), raw.size(), job.ref_pcm, job.ref_rate, werr)) {
                perr = werr;
                return false;
            }
            if (job.ref_pcm.size() > (size_t) INT32_MAX) {
                perr = "reference audio is too long";
                return false;
            }
        }
        if (const basalt::core::Json* refs = root.get("references"); refs) {
            if (!job.ref_pcm.empty()) {
                perr = "reference_wav_b64 and references are mutually exclusive";
                return false;
            }
            if (!refs->is_array() || refs->count < 2 || refs->count != refs->items.size()) {
                perr = "references must be an array of at least two speaker references";
                return false;
            }
            for (const basalt::core::Json& item : refs->items) {
                if (!item.is_object()) {
                    perr = "references entries must be objects";
                    return false;
                }
                const basalt::core::Json* rb = item.get("reference_wav_b64");
                const basalt::core::Json* rt = item.get("reference_transcript");
                if (!rb || !rb->is_string() || rb->s.empty() || !rt || !rt->is_string()) {
                    perr = "each reference needs reference_wav_b64 and reference_transcript";
                    return false;
                }
                SpeakJob::RefAudio r;
                std::vector<uint8_t> raw;
                std::string werr;
                if (!b64_decode(rb->s, raw, werr) || !wav_to_f32(raw.data(), raw.size(), r.pcm, r.rate, werr)) {
                    perr = werr;
                    return false;
                }
                if (r.pcm.size() > (size_t) INT32_MAX) {
                    perr = "reference audio is too long";
                    return false;
                }
                r.transcript = rt->s;
                job.refs.push_back(std::move(r));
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
                perr = "max_frames must be an integer 1.." +
                       std::to_string(basalt::model::ModelAdapter::kMaxSpeakFrames);
                return false;
            }
            job.max_frames = (int) d;
        }
        job.temperature = 0.7f;
        job.top_p = 0.7f;
        job.top_k = 30;
        job.seed = 0;
        auto read_float = [&](const char* name, float lo, float hi, float& dst) -> bool {
            const basalt::core::Json* v = root.get(name);
            if (!v) return true;
            if (!v->is_number() || !std::isfinite(v->num()) || v->num() < lo || v->num() > hi) return false;
            dst = (float) v->num();
            return true;
        };
        if (!read_float("temperature", 0.0f, 5.0f, job.temperature)) {
            perr = "temperature must be in [0, 5]";
            return false;
        }
        if (!read_float("top_p", 1e-6f, 1.0f, job.top_p)) {
            perr = "top_p must be in (0, 1]";
            return false;
        }
        if (const basalt::core::Json* tk = root.get("top_k"); tk) {
            double d = 0;
            if (!integral(tk, 1, 4096, d)) {
                perr = "top_k must be an integer 1..4096";
                return false;
            }
            job.top_k = (int) d;
        }
        if (const basalt::core::Json* sd = root.get("seed"); sd) {
            double d = 0;
            if (!integral(sd, 0, 9007199254740991.0, d)) {
                perr = "seed must be a non-negative integer";
                return false;
            }
            job.seed = (uint64_t) d;
        }
        return true;
    };

    auto enqueue_line = [&](const std::string& line) {
        SpeakJob job;
        std::string perr;
        if (!parse_line(line, job, perr)) {
            print_speak_err(job.id, perr);
            return;
        }
        pending.push_back(std::move(job));
    };
    enqueue_line(initial_cmd);

    auto take_new_speak = [&]() {
        std::vector<std::string> lines;
        {
            std::lock_guard<std::mutex> lk(in_mu);
            for (auto it = in_lines.begin(); it != in_lines.end();) {
                if (it->rfind("SPEAK ", 0) == 0) {
                    lines.push_back(std::move(*it));
                    it = in_lines.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const std::string& l : lines) enqueue_line(l);
    };

    int round = 0;
    int slot_rr = 0;   // rotate the active slot order every round so no slot is always served first
    for (;;) {
        take_new_speak();
        // Admit pending requests into free slots.
        for (int slot = 0; slot < nslots && !pending.empty(); ++slot) {
            if (active[(size_t) slot].busy) continue;
            SpeakJob& job = pending.front();
            if (!speech_ready) {
                const auto er = adapter_->ensure_speech(o.model);
                if (!er.ok()) {
                    print_speak_err(job.id, er.message);
                    pending.pop_front();
                    --slot;
                    continue;
                }
                speech_ready = true;
            }
            if (const auto pr = sessions_[(size_t) slot]->prepare(); !pr.ok()) {
                print_speak_err(job.id, "prepare: " + pr.message);
                pending.pop_front();
                --slot;
                continue;
            }
            active[(size_t) slot].job = std::move(job);
            SpeakJob& held = active[(size_t) slot].job;
            basalt::model::ModelAdapter::SpeakRequest req;
            req.text = held.text;
            req.speaker = held.speaker;
            req.language = held.language.empty() ? "Auto" : held.language;
            req.instruct = held.instruct;
            req.reference_transcript = held.ref_transcript;
            req.reference_pcm = held.ref_pcm.empty() ? nullptr : held.ref_pcm.data();
            req.reference_samples = (int) held.ref_pcm.size();
            req.reference_rate = held.ref_rate;
            for (const SpeakJob::RefAudio& r : held.refs)
                req.references.push_back({r.pcm.data(), (int) r.pcm.size(), r.rate, r.transcript});
            req.max_new_frames = held.max_frames;
            req.emit_every_frames = held.streaming ? 2 : 0;
            req.emit_steady_frames = held.streaming ? 8 : 0;
            req.n_vocab = (int) model_.desc().n_vocab;
            req.n_embd = (int) model_.desc().n_embd;
            req.max_context = (int) o.max_context;
            req.temperature = held.temperature;
            req.top_k = held.top_k;
            req.top_p = held.top_p;
            req.seed = held.seed;
            const auto r = adapter_->speak_begin(slot, *sessions_[(size_t) slot], req, encode_text);
            if (!r.ok()) {
                print_speak_err(held.id, r.message);
                active[(size_t) slot].job = SpeakJob{};
                pending.pop_front();
                --slot;
                continue;
            }
            active[(size_t) slot].busy = true;
            active[(size_t) slot].t0 = Clock::now();
            pending.pop_front();
        }
        std::vector<int> ids;
        std::vector<basalt::model::ModelSession*> sess;
        for (int i = 0; i < nslots; ++i) {
            const int slot = (slot_rr + i) % nslots;
            if (!active[(size_t) slot].busy) continue;
            ids.push_back(slot);
            sess.push_back(sessions_[(size_t) slot].get());
        }
        slot_rr = (slot_rr + 1) % nslots;
        if (ids.empty()) {
            if (!pending.empty()) continue;   // should not happen unless every admission errored
            break;
        }
        auto emit_cb = [&](int slot, const float* pcm, int n) -> bool {
            if (stdin_lost.load()) return false;
            Active& a = active[(size_t) slot];
            if (a.job.id == 0) return true;
            std::vector<int16_t> s16((size_t) n);
            for (int i = 0; i < n; ++i) {
                const float x = std::clamp(pcm[i], -1.0f, 1.0f);
                s16[(size_t) i] = (int16_t) std::lrintf(x * 32767.0f);
            }
            const std::string b64 = b64_encode(reinterpret_cast<const uint8_t*>(s16.data()), s16.size() * sizeof(int16_t));
            // stdout is unbuffered: one fwrite of the whole line (a printf of this size blocks ~20 ms on the pipe).
            char head[64];
            const int hl = std::snprintf(head, sizeof head, "SA %llu %d ", (unsigned long long) a.job.id, n);
            std::string line;
            line.reserve((size_t) hl + b64.size() + 1);
            line.append(head, (size_t) hl);
            line.append(b64);
            line.push_back('\n');
            std::fwrite(line.data(), 1, line.size(), stdout);
            std::fflush(stdout);
            return true;
        };
        auto stop_cb = [&](int slot) -> bool {
            if (stop_req.load() || stdin_lost.load()) return true;
            const uint64_t id = active[(size_t) slot].job.id;
            std::lock_guard<std::mutex> lk(gent_mu);
            const auto it = speak_cancel.find(id);
            return it != speak_cancel.end() && it->second;
        };
        basalt::core::progress_at("speak", round++);
        basalt::core::progress_beat();
        std::vector<basalt::model::ModelAdapter::SpeakStepResult> out;
        const auto r = adapter_->speak_step(ids.data(), sess.data(), (int) ids.size(), emit_cb, stop_cb, out);
        if (!r.ok()) {
            for (size_t k = 0; k < ids.size(); ++k) {
                const int slot = ids[k];
                print_speak_err(active[(size_t) slot].job.id, r.message);
                adapter_->speak_close(slot);
                active[(size_t) slot].busy = false;
            }
            continue;
        }
        for (size_t k = 0; k < ids.size(); ++k) {
            if (!out[k].done) continue;
            const int slot = ids[k];
            Active& a = active[(size_t) slot];
            const uint64_t id = a.job.id;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - a.t0).count();
            if (!out[k].error.empty()) {
                print_speak_err(id, out[k].error);
            } else {
                std::string finish = out[k].finish.empty() ? "length" : out[k].finish;
                std::printf("SDONE %llu %d 0 0.0 %.1f %s 0 0 0 0 0 0 0 0.0 0 0 0 0.0\n",
                            (unsigned long long) id, out[k].frames, ms, finish.c_str());
                std::fflush(stdout);
            }
            adapter_->speak_close(slot);
            a.busy = false;
            {
                std::lock_guard<std::mutex> lk(gent_mu);
                speak_cancel.erase(id);
            }
        }
        if (stdin_lost.load()) {
            // Stop every remaining slot and leave.
            for (int slot = 0; slot < nslots; ++slot) {
                if (active[(size_t) slot].busy) {
                    adapter_->speak_close(slot);
                    active[(size_t) slot].busy = false;
                }
            }
            break;
        }
    }
}

}  // namespace basalt::program::serve
