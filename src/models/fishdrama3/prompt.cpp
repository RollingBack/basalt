// src/models/fishdrama3/prompt.cpp - port of fish_omni.build_drama3_prompt (text + optional refs).
#include "basalt/models/fishdrama3/prompt.hpp"

#include <cstdint>
#include <sstream>
#include <string_view>

namespace basalt::models::fishdrama3 {
namespace {

constexpr const char* kTtsInstruction = "convert the provided text to speech";
constexpr const char* kRefInstruction = "convert the provided text to speech reference to the following:";
constexpr const char* kMessageEnd = "<|im_end|>\n";
constexpr const char* kGenStart = "<|im_start|>assistant\n<|voice|>";
constexpr int kMaxPromptRows = 8192;
constexpr int kMaxSpeaker = 15;

const char* kStructural[] = {"<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:"};

bool decode_utf8(const std::string& s, size_t i, uint32_t& cp, size_t& len) {
    const unsigned char c = (unsigned char) s[i];
    if (c < 0x80) {
        cp = c;
        len = 1;
        return true;
    }
    int n = 0;
    uint32_t v = 0;
    if ((c & 0xE0) == 0xC0) {
        n = 1;
        v = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
        n = 2;
        v = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
        n = 3;
        v = c & 0x07;
    } else {
        return false;
    }
    for (int k = 1; k <= n; ++k) {
        if (i + (size_t) k >= s.size()) return false;
        const unsigned char cc = (unsigned char) s[i + (size_t) k];
        if ((cc & 0xC0) != 0x80) return false;
        v = (v << 6) | (cc & 0x3F);
    }
    cp = v;
    len = (size_t) n + 1;
    return true;
}

bool is_unicode_ws_cp(uint32_t cp) {
    if (cp >= 0x9 && cp <= 0xD) return true;
    if (cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_ws_at(const std::string& s, size_t i, size_t& len) {
    uint32_t cp = 0;
    if (!decode_utf8(s, i, cp, len)) {
        len = 1;
        return false;
    }
    return is_unicode_ws_cp(cp);
}

std::string lstrip_ws(std::string s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 0;
        if (!is_ws_at(s, i, len)) break;
        i += len;
    }
    return s.substr(i);
}

bool match_speaker_tag(const std::string& s, size_t at, int& id, size_t& end) {
    static constexpr std::string_view kPrefix = "<|speaker:";
    if (at > s.size() || s.compare(at, kPrefix.size(), kPrefix) != 0) return false;
    const size_t dig0 = at + kPrefix.size();
    size_t p = dig0;
    int v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        if (p != dig0 && s[dig0] == '0') return false;   // no leading zeros
        if (p - dig0 >= 2) return false;                  // Drama 3 speaker ids are 0..15
        v = v * 10 + (s[p] - '0');
        if (v > kMaxSpeaker) return false;
        ++p;
    }
    if (p == dig0 || p + 2 > s.size() || s[p] != '|' || s[p + 1] != '>') return false;
    id = v;
    end = p + 2;
    return true;
}

bool append_text_rows(const std::vector<int32_t>& ids, int width, std::vector<int64_t>& frames) {
    for (int32_t id : ids) {
        frames.push_back((int64_t) id);
        for (int c = 1; c < width; ++c) frames.push_back(0);
    }
    return true;
}

bool append_code_rows(const AudioGeometry& geo, const int32_t* codes, int T, int width, std::vector<int64_t>& frames,
                      std::string& err) {
    if (!codes || T < 1) {
        err = "reference: empty codes";
        return false;
    }
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < geo.num_codebooks; ++c) {
            const int32_t v = codes[(size_t) c * T + t];
            if (v < 0 || v >= geo.codebook_vocab) {
                err = "reference: code out of range";
                return false;
            }
        }
        const int32_t c0 = codes[(size_t) t];
        frames.push_back((int64_t) c0 + geo.semantic_start_token);
        for (int c = 0; c < geo.num_codebooks; ++c) frames.push_back((int64_t) codes[(size_t) c * T + t]);
        (void) width;
    }
    return true;
}

}  // namespace

std::string with_speaker_tag(std::string text) {
    const std::string body = lstrip_ws(text);
    int id = 0;
    size_t end = 0;
    if (match_speaker_tag(body, 0, id, end)) return text;
    return "<|speaker:0|> " + text;
}

bool validate_drama3_text(const std::string& text, const char* location, std::string& err) {
    bool any = false;
    for (size_t i = 0; i < text.size();) {
        size_t len = 0;
        if (is_ws_at(text, i, len)) {
            i += len;
            continue;
        }
        any = true;
        break;
    }
    if (!any) {
        err = std::string(location) + ": text must not be empty";
        return false;
    }
    for (const char* tok : kStructural) {
        if (text.find(tok) != std::string::npos) {
            err = std::string(location) + ": " + tok + " is written by the prompt builder";
            return false;
        }
    }
    for (size_t i = 0; i < text.size();) {
        const auto p = text.find("<|speaker", i);
        if (p == std::string::npos) break;
        int id = 0;
        size_t end = 0;
        if (!match_speaker_tag(text, p, id, end) || id > kMaxSpeaker) {
            err = std::string(location) + ": speaker tags must be <|speaker:0|> to <|speaker:15|>";
            return false;
        }
        i = end;
    }
    return true;
}

bool build_voice_frames(const AudioGeometry& geo, const PromptRequest& req, const EncodeSegment& encode,
                        std::vector<int64_t>& frames, int& rows, int& cols, std::string& err) {
    frames.clear();
    rows = 0;
    cols = 1 + geo.num_codebooks;
    if (!validate_drama3_text(req.text, "text", err)) return false;
    for (int i = 0; i < req.n_refs; ++i) {
        const std::string loc = "reference " + std::to_string(i + 1);
        if (!validate_drama3_text(req.refs[i].transcript, loc.c_str(), err)) return false;
        if (!req.refs[i].codes || req.refs[i].T < 1) {
            err = loc + ": codes must be [num_codebooks, frames >= 1]";
            return false;
        }
    }

    auto enc_append = [&](const std::string& segment) -> bool {
        std::vector<int32_t> ids;
        if (!encode(segment, ids, err)) return false;
        if (ids.empty()) return true;
        return append_text_rows(ids, cols, frames);
    };

    if (!enc_append("<|im_start|>system\n")) return false;
    if (!enc_append(req.n_refs > 0 ? kRefInstruction : kTtsInstruction)) return false;

    for (int i = 0; i < req.n_refs; ++i) {
        std::string tagged = with_speaker_tag(req.refs[i].transcript);
        const std::string body = lstrip_ws(tagged);
        const std::string leading = tagged.substr(0, tagged.size() - body.size());
        int id = 0;
        size_t end = 0;
        if (!match_speaker_tag(body, 0, id, end)) {
            err = "reference: missing speaker tag after with_speaker_tag";
            return false;
        }
        const std::string tag = body.substr(0, end - 0);
        const std::string rest = body.substr(end - 0);
        // tag + leading whitespace + rest (Fish Drama moves leading ws behind the tag)
        const std::string transcript = tag + leading + rest;
        std::ostringstream head;
        head << "\n\n[Reference " << (i + 1) << "]\nText: " << transcript << "\nSpeech: ";
        if (!enc_append(head.str())) return false;
        if (!append_code_rows(geo, req.refs[i].codes, req.refs[i].T, cols, frames, err)) return false;
    }
    if (!enc_append(kMessageEnd)) return false;

    if (!enc_append("<|im_start|>user\n")) return false;
    if (!enc_append(with_speaker_tag(req.text))) return false;
    if (!enc_append(kMessageEnd)) return false;
    if (!enc_append(kGenStart)) return false;

    rows = (int) (frames.size() / (size_t) cols);
    if (rows > kMaxPromptRows) {
        err = "prompt has " + std::to_string(rows) + " rows; at most " + std::to_string(kMaxPromptRows);
        return false;
    }
    if (rows < 1) {
        err = "empty prompt frames";
        return false;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
