// src/models/fishdrama3/prompt.cpp - port of fish_omni.build_drama3_prompt (text + optional refs).
#include "basalt/models/fishdrama3/prompt.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string_view>
#include <utility>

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

bool is_ws_only(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        size_t len = 0;
        if (!is_ws_at(s, i, len)) return false;
        i += len;
    }
    return true;
}

std::string strip_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size()) {
        size_t len = 0;
        if (!is_ws_at(s, b, len)) break;
        b += len;
    }
    size_t e = s.size();
    while (e > b) {
        size_t start = e - 1;
        while (start > b && ((unsigned char) s[start] & 0xC0) == 0x80) --start;
        size_t len = 0;
        if (!is_ws_at(s, start, len) || start + len != e) break;
        e = start;
    }
    return s.substr(b, e - b);
}

// ---- long-text chunking (port of fish_omni.chunking)

struct Piece {
    std::string text;
    bool protected_ = false;
};

bool sentence_mark(uint32_t cp) {
    switch (cp) {
        case '.': case '!': case '?': case ';': case '\n':
        case 0x3002: case 0xFF01: case 0xFF1F: case 0xFF1B: case 0x2026: return true;
        default: return false;
    }
}
bool clause_mark(uint32_t cp) {
    return cp == ',' || cp == ':' || cp == 0xFF0C || cp == 0xFF1A || cp == 0x3001;
}
bool space_mark(uint32_t cp) { return cp == ' '; }

bool is_digit_cp(uint32_t cp) { return cp >= '0' && cp <= '9'; }

std::vector<Piece> protect_split(const std::string& text) {
    std::vector<Piece> out;
    size_t last = 0;
    size_t i = 0;
    auto flush = [&](size_t end) {
        if (end > last) out.push_back({text.substr(last, end - last), false});
    };
    while (i < text.size()) {
        size_t end = 0;
        if (text.compare(i, 2, "<|") == 0) {
            size_t j = i + 2;
            while (j < text.size() && text[j] != '|' && text[j] != '>') ++j;
            if (j + 1 < text.size() && text[j] == '|' && text[j + 1] == '>') end = j + 2;
        } else if (text[i] == '[') {
            size_t j = i + 1;
            while (j < text.size() && text[j] != '[' && text[j] != ']') ++j;
            if (j < text.size() && text[j] == ']') end = j + 1;
        } else if (text[i] == '<') {
            size_t j = i + 1;
            if (j < text.size() &&
                ((text[j] >= 'A' && text[j] <= 'Z') || (text[j] >= 'a' && text[j] <= 'z'))) {
                ++j;
                while (j < text.size() && (std::isalnum((unsigned char) text[j]) || text[j] == '_' || text[j] == '-'))
                    ++j;
                // regex: <([A-Za-z][\w-]*)\b[^>]*>.*?</\1>
                const std::string tag = text.substr(i + 1, j - (i + 1));
                while (j < text.size() && text[j] != '>') ++j;
                if (j < text.size() && text[j] == '>') {
                    const std::string close = "</" + tag + ">";
                    const size_t c = text.find(close, j + 1);
                    if (c != std::string::npos) end = c + close.size();
                }
            }
        }
        if (end > i) {
            flush(i);
            out.push_back({text.substr(i, end - i), true});
            last = end;
            i = end;
            continue;
        }
        size_t len = 1;
        uint32_t cp = 0;
        if (!decode_utf8(text, i, cp, len)) len = 1;
        i += len;
    }
    flush(text.size());
    return out;
}

template <class F>
std::vector<Piece> break_at_marks(const std::vector<Piece>& pieces, int length, F&& is_mark) {
    std::vector<Piece> out;
    for (const Piece& pc : pieces) {
        if (pc.protected_ || (int) pc.text.size() <= length) {
            out.push_back(pc);
            continue;
        }
        const std::string& t = pc.text;
        size_t start = 0;
        size_t i = 0;
        size_t prev_start = 0, prev_len = 0;
        while (i < t.size()) {
            size_t len = 1;
            uint32_t cp = 0;
            if (!decode_utf8(t, i, cp, len)) len = 1;
            bool brk = is_mark(cp);
            if (brk && cp == '.') {
                // Keep decimals such as 3.14 in one piece.
                bool prev_digit = prev_len > 0 && i + len < t.size();
                if (prev_digit) {
                    size_t pl = 1;
                    uint32_t pcp = 0;
                    if (!decode_utf8(t, prev_start, pcp, pl)) prev_digit = false;
                    if (prev_digit && !is_digit_cp(pcp)) prev_digit = false;
                }
                if (prev_digit && i + len < t.size()) {
                    size_t nl = 1;
                    uint32_t ncp = 0;
                    if (decode_utf8(t, i + len, ncp, nl) && is_digit_cp(ncp)) brk = false;
                }
            }
            if (brk) {
                out.push_back({t.substr(start, i + len - start), false});
                start = i + len;
            }
            prev_start = i;
            prev_len = len;
            i += len;
        }
        if (start < t.size()) out.push_back({t.substr(start), false});
    }
    return out;
}

std::vector<Piece> break_by_length(const std::vector<Piece>& pieces, int length) {
    std::vector<Piece> out;
    for (const Piece& pc : pieces) {
        if (pc.protected_ || (int) pc.text.size() <= length) {
            out.push_back(pc);
            continue;
        }
        const std::string& t = pc.text;
        std::string current;
        size_t i = 0;
        while (i < t.size()) {
            size_t len = 1;
            uint32_t cp = 0;
            if (!decode_utf8(t, i, cp, len)) len = 1;
            if (!current.empty() && (int) (current.size() + len) > length) {
                out.push_back({current, false});
                current.clear();
            }
            current.append(t, i, len);
            i += len;
        }
        if (!current.empty()) out.push_back({current, false});
    }
    return out;
}

bool speaker_tag_at(const std::string& s, size_t at, std::string& digits, size_t& end) {
    static constexpr std::string_view kPrefix = "<|speaker:";
    if (s.compare(at, kPrefix.size(), kPrefix) != 0) return false;
    size_t p = at + kPrefix.size();
    const size_t d0 = p;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    if (p == d0 || p + 2 > s.size() || s[p] != '|' || s[p + 1] != '>') return false;
    digits = s.substr(d0, p - d0);
    end = p + 2;
    return true;
}

bool has_speaker_tag(const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '<' || s.compare(i, 2, "<|") != 0) continue;
        std::string digits;
        size_t end = 0;
        if (speaker_tag_at(s, i, digits, end)) return true;
    }
    return false;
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

std::vector<std::string> split_by_length(const std::string& text, int max_bytes) {
    if (is_ws_only(text)) return {};
    if ((int) text.size() <= max_bytes) return {text};
    std::vector<Piece> pieces = break_at_marks(protect_split(text), 0, sentence_mark);
    pieces = break_at_marks(pieces, max_bytes, clause_mark);
    pieces = break_at_marks(pieces, max_bytes, space_mark);
    pieces = break_by_length(pieces, max_bytes);
    std::vector<std::string> chunks;
    std::string current;
    for (const Piece& pc : pieces) {
        if (!current.empty() && (int) (current.size() + pc.text.size()) > max_bytes) {
            chunks.push_back(current);
            current.clear();
        }
        current += pc.text;
    }
    chunks.push_back(current);
    std::vector<std::string> out;
    for (const std::string& c : chunks) {
        std::string s = strip_ws(c);
        if (!s.empty()) out.push_back(std::move(s));
    }
    return out;
}

std::vector<std::string> split_drama3_text(const std::string& text, int max_bytes, int max_speakers) {
    if (!has_speaker_tag(text)) return split_by_length(text, max_bytes);
    // parse_speaker_segments
    struct Tag {
        size_t start, end;
        std::string digits;
    };
    std::vector<Tag> tags;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '<' || text.compare(i, 2, "<|") != 0) continue;
        std::string digits;
        size_t end = 0;
        if (speaker_tag_at(text, i, digits, end)) {
            tags.push_back({i, end, digits});
            i = end - 1;
        }
    }
    std::vector<std::pair<std::string, std::string>> segments;
    if (!tags.empty()) {
        const std::string lead = text.substr(0, tags[0].start);
        if (!is_ws_only(lead)) segments.emplace_back("0", lead);
        for (size_t k = 0; k < tags.size(); ++k) {
            const size_t body_end = k + 1 < tags.size() ? tags[k + 1].start : text.size();
            const std::string body = text.substr(tags[k].end, body_end - tags[k].end);
            if (!is_ws_only(body)) segments.emplace_back(tags[k].digits, body);
        }
    }
    std::vector<std::string> out;
    std::vector<std::string> batch, speakers;
    int size = 0;
    for (const auto& [speaker, body] : segments) {
        for (const std::string& piece : split_by_length(body, max_bytes)) {
            const std::string segment = "<|speaker:" + speaker + "|> " + piece;
            bool new_speaker = std::find(speakers.begin(), speakers.end(), speaker) == speakers.end();
            const bool too_many_speakers = new_speaker && (int) speakers.size() >= max_speakers;
            const bool too_long = !batch.empty() && size + (int) segment.size() > max_bytes;
            if (too_many_speakers || too_long) {
                std::string joined;
                for (size_t k = 0; k < batch.size(); ++k) joined += (k ? "\n" : "") + batch[k];
                out.push_back(std::move(joined));
                batch.clear();
                speakers.clear();
                size = 0;
                new_speaker = true;
            }
            batch.push_back(segment);
            if (new_speaker) speakers.push_back(speaker);
            size += (int) segment.size();
        }
    }
    if (!batch.empty()) {
        std::string joined;
        for (size_t k = 0; k < batch.size(); ++k) joined += (k ? "\n" : "") + batch[k];
        out.push_back(std::move(joined));
    }
    return out;
}

void Drama3History::push(std::string text, std::vector<int32_t> codes, int T) {
    Drama3HistoryTurn t{std::move(text), std::move(codes), T};
    if (!has_pinned_) {
        pinned_ = std::move(t);
        has_pinned_ = true;
        return;
    }
    if (recent_max_ <= 0) return;
    recent_.push_back(std::move(t));
    while ((int) recent_.size() > recent_max_) recent_.pop_front();
}

std::vector<std::vector<PromptHistoryTurn>> Drama3History::candidates() const {
    std::vector<const Drama3HistoryTurn*> base;
    if (has_pinned_) base.push_back(&pinned_);
    std::vector<const Drama3HistoryTurn*> rec;
    for (const auto& r : recent_) rec.push_back(&r);
    auto make = [](std::vector<const Drama3HistoryTurn*> turns) {
        std::vector<PromptHistoryTurn> out;
        out.reserve(turns.size());
        for (const Drama3HistoryTurn* t : turns)
            out.push_back({t->text, t->codes.empty() ? nullptr : t->codes.data(), t->T});
        return out;
    };
    std::vector<std::vector<PromptHistoryTurn>> out;
    for (size_t start = 0; start <= rec.size(); ++start) {
        auto turns = base;
        turns.insert(turns.end(), rec.begin() + (std::ptrdiff_t) start, rec.end());
        out.push_back(make(std::move(turns)));
    }
    if (has_pinned_) out.push_back({});
    return out;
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

    for (int i = 0; i < req.n_history; ++i) {
        const PromptHistoryTurn& h = req.history[i];
        const std::string loc = "history " + std::to_string(i + 1);
        if (!validate_drama3_text(h.text, loc.c_str(), err)) return false;
        if (!enc_append("<|im_start|>user\n")) return false;
        if (!enc_append(with_speaker_tag(h.text))) return false;
        if (!enc_append(kMessageEnd)) return false;
        if (!enc_append(kGenStart)) return false;
        if (!append_code_rows(geo, h.codes, h.T, cols, frames, err)) return false;
        if (!enc_append(kMessageEnd)) return false;
    }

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
