// src/models/ming/frontend.cpp - Ming text frontend: semantic length, chunk budget and punctuation split.
// Port of the reference frontend (frontend.rs / frontend/text_segment_cut.py).
#include "frontend.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace basalt::models::ming {
namespace {

using U = std::u32string;

U decode_utf8(const std::string& s) {
    U out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char) s[i];
        uint32_t cp = 0xFFFD;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((uint32_t) (c & 0x1F) << 6) | ((unsigned char) s[i + 1] & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((uint32_t) (c & 0x0F) << 12) | (((unsigned char) s[i + 1] & 0x3F) << 6) |
                 ((unsigned char) s[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((uint32_t) (c & 0x07) << 18) | (((unsigned char) s[i + 1] & 0x3F) << 12) |
                 (((unsigned char) s[i + 2] & 0x3F) << 6) | ((unsigned char) s[i + 3] & 0x3F);
            len = 4;
        }
        out.push_back((char32_t) cp);
        i += len;
    }
    return out;
}

std::string encode_utf8(const U& s) {
    std::string out;
    out.reserve(s.size() * 2);
    for (char32_t c : s) {
        const uint32_t cp = (uint32_t) c;
        if (cp < 0x80) {
            out.push_back((char) cp);
        } else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

bool is_cjk(uint32_t u) {
    return (u >= 0x4E00 && u <= 0x9FFF) || (u >= 0x3041 && u <= 0x3096) || (u >= 0x309D && u <= 0x309F) ||
           (u >= 0x30A1 && u <= 0x30FA) || (u >= 0x30FC && u <= 0x30FF) || (u >= 0xAC00 && u <= 0xD7A3);
}

bool is_combining(uint32_t u) {
    return (u >= 0x0300 && u <= 0x036F) || (u >= 0x1AB0 && u <= 0x1AFF) || (u >= 0x1DC0 && u <= 0x1DFF) ||
           (u >= 0x20D0 && u <= 0x20FF) || (u >= 0xFE20 && u <= 0xFE2F);
}

bool is_latin_letter(uint32_t u) {
    return (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || (u >= 0x00C0 && u <= 0x00D6) ||
           (u >= 0x00D8 && u <= 0x00F6) || (u >= 0x00F8 && u <= 0x024F) || (u >= 0x1E00 && u <= 0x1EFF);
}

bool is_ascii_letter(uint32_t u) { return (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z'); }
bool is_ascii_digit(uint32_t u) { return u >= '0' && u <= '9'; }
bool is_ascii_alnum(uint32_t u) { return is_ascii_letter(u) || is_ascii_digit(u); }

bool is_py_ws(uint32_t u) {
    return u == ' ' || u == '\t' || u == '\n' || u == '\r' || u == 0x0B || u == 0x0C;
}

bool is_rust_ws(uint32_t u) {
    return is_py_ws(u) || u == 0x85 || u == 0xA0 || u == 0x1680 || (u >= 0x2000 && u <= 0x200A) ||
           u == 0x2028 || u == 0x2029 || u == 0x202F || u == 0x205F || u == 0x3000;
}

bool is_ascii_punct(uint32_t u) {
    return (u >= 0x21 && u <= 0x2F) || (u >= 0x3A && u <= 0x40) || (u >= 0x5B && u <= 0x60) ||
           (u >= 0x7B && u <= 0x7E);
}

bool is_alnum_any(uint32_t u) {
    return is_ascii_alnum(u) || is_latin_letter(u) || is_cjk(u);
}

size_t semantic_length_u32(const U& text) {
    size_t count = 0;
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        const uint32_t c = (uint32_t) text[i];
        if (is_cjk(c)) {
            ++count;
            ++i;
            continue;
        }
        if (is_latin_letter(c)) {
            ++i;
            while (i < n && (is_latin_letter((uint32_t) text[i]) || is_combining((uint32_t) text[i]))) ++i;
            while (i < n && (text[i] == U'\'' || (uint32_t) text[i] == 0x2019)) {
                size_t j = i + 1;
                if (j < n && is_latin_letter((uint32_t) text[j])) {
                    ++j;
                    while (j < n && (is_latin_letter((uint32_t) text[j]) || is_combining((uint32_t) text[j]))) ++j;
                    i = j;
                } else {
                    break;
                }
            }
            ++count;
            continue;
        }
        ++i;
    }
    return count;
}

bool has_valid_content(const U& text) {
    for (char32_t c : text) {
        const uint32_t u = (uint32_t) c;
        if (!is_ascii_punct(u) && !is_py_ws(u)) return true;
    }
    return false;
}

U trim_u32(const U& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_rust_ws((uint32_t) s[a])) ++a;
    while (b > a && is_rust_ws((uint32_t) s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::array<std::pair<uint32_t, uint32_t>, 9> build_shields(const U& text) {
    static const uint32_t punct[9] = {'.', ',', ';', '!', '?', 0xFF0C, 0x3002, 0xFF01, 0xFF1F};
    std::array<std::pair<uint32_t, uint32_t>, 9> map{};
    uint32_t avail = 0xE000;
    for (size_t i = 0; i < 9; ++i) {
        bool used = false;
        while (avail < 0xF900) {
            used = text.find((char32_t) avail) != U::npos;
            if (!used) break;
            ++avail;
        }
        if (avail < 0xF900) {
            map[i] = {punct[i], avail++};
        } else {
            map[i] = {punct[i], punct[i]};
        }
    }
    return map;
}

uint32_t shield_char(uint32_t c, const std::array<std::pair<uint32_t, uint32_t>, 9>& map) {
    for (const auto& [p, s] : map)
        if (p == c) return s;
    return c;
}

uint32_t restore_char(uint32_t c, const std::array<std::pair<uint32_t, uint32_t>, 9>& map) {
    for (const auto& [p, s] : map)
        if (s == c) return p;
    return c;
}

bool starts_with_ci(const U& s, size_t i, const char* lit) {
    size_t j = 0;
    for (; lit[j]; ++j) {
        if (i + j >= s.size()) return false;
        uint32_t c = (uint32_t) s[i + j];
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != (unsigned char) lit[j]) return false;
    }
    return true;
}

bool is_url_space_stop(uint32_t u) {
    return is_rust_ws(u) || u == 0xFF0C || u == 0x3002 || u == 0xFF01 || u == 0xFF1F;
}

bool is_word_char(uint32_t u) {
    return is_ascii_alnum(u) || u == '_' || is_latin_letter(u) || is_cjk(u) ||
           (u >= 0x80 && !is_rust_ws(u) && !is_ascii_punct(u));
}

// structures: URL, email, decimal, initials, honorific abbreviations.
size_t match_structure(const U& s, size_t i) {
    const size_t n = s.size();
    // URL
    size_t prefix = 0;
    if (starts_with_ci(s, i, "http://")) prefix = 7;
    else if (starts_with_ci(s, i, "https://")) prefix = 8;
    else if (starts_with_ci(s, i, "www.")) prefix = 4;
    if (prefix) {
        size_t j = i + prefix;
        while (j < n && !is_url_space_stop((uint32_t) s[j])) ++j;
        if (j > i + prefix) return j;
    }
    // email
    {
        size_t j = i;
        while (j < n && (is_word_char((uint32_t) s[j]) || s[j] == '.' || s[j] == '+' || s[j] == '-')) ++j;
        if (j > i && j < n && s[j] == '@') {
            const size_t k0 = j + 1;
            size_t k = k0;
            while (k < n && (is_word_char((uint32_t) s[k]) || s[k] == '.' || s[k] == '-')) ++k;
            for (size_t d = k; d > k0; --d) {
                const size_t dot = d - 1;
                if (s[dot] != '.' || dot <= k0) continue;
                size_t e = dot + 1;
                while (e < k && is_ascii_letter((uint32_t) s[e])) ++e;
                if (e == k && e - dot - 1 >= 2) return k;
            }
        }
    }
    // decimal
    if (is_ascii_digit((uint32_t) s[i])) {
        size_t j = i;
        while (j < n && is_ascii_digit((uint32_t) s[j])) ++j;
        int groups = 0;
        while (j + 1 < n && (s[j] == '.' || s[j] == ',') && is_ascii_digit((uint32_t) s[j + 1])) {
            ++j;
            while (j < n && is_ascii_digit((uint32_t) s[j])) ++j;
            ++groups;
        }
        if (groups > 0) return j;
    }
    // initials A.B.
    if (is_ascii_letter((uint32_t) s[i]) && i + 1 < n && s[i + 1] == '.') {
        size_t j = i;
        int count = 0;
        while (j + 1 < n && is_ascii_letter((uint32_t) s[j]) && s[j + 1] == '.') {
            j += 2;
            ++count;
        }
        if (count >= 2) return j;
    }
    // honorific abbreviations
    if (i == 0 || !is_ascii_letter((uint32_t) s[i - 1])) {
        static const char* names[] = {"mrs", "mr", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc"};
        for (const char* name : names) {
            size_t len = 0;
            while (name[len]) ++len;
            if (i + len >= n) continue;
            bool ok = true;
            for (size_t k = 0; k < len; ++k) {
                uint32_t c = (uint32_t) s[i + k];
                if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
                if (c != (unsigned char) name[k]) { ok = false; break; }
            }
            if (ok && s[i + len] == '.') return i + len + 1;
        }
    }
    return 0;
}

U shield_structures(const U& text, const std::array<std::pair<uint32_t, uint32_t>, 9>& shields) {
    U out;
    out.reserve(text.size());
    size_t last = 0;
    for (size_t i = 0; i < text.size();) {
        const size_t end = match_structure(text, i);
        if (end <= i) {
            ++i;
            continue;
        }
        out.append(text, last, i - last);
        U token = text.substr(i, end - i);
        U tail;
        if (starts_with_ci(token, 0, "http://") || starts_with_ci(token, 0, "https://") || starts_with_ci(token, 0, "www.")) {
            while (!token.empty()) {
                const char32_t c = token.back();
                if (c == '.' || c == ',' || c == ';' || c == '!' || c == '?') {
                    tail.insert(tail.begin(), c);
                    token.pop_back();
                } else {
                    break;
                }
            }
        }
        for (char32_t c : token) out.push_back((char32_t) shield_char((uint32_t) c, shields));
        out.append(tail);
        last = end;
        i = end;
    }
    out.append(text, last, text.size() - last);
    return out;
}

U restore_shields(const U& fragment, const std::array<std::pair<uint32_t, uint32_t>, 9>& shields) {
    U out;
    out.reserve(fragment.size());
    for (char32_t c : fragment) out.push_back((char32_t) restore_char((uint32_t) c, shields));
    return out;
}

bool is_clause_delim(const U& s) {
    if (s.empty()) return false;
    if (s.size() == 1 && ((uint32_t) s[0] == 0xFF0C || (uint32_t) s[0] == 0x3001 || (uint32_t) s[0] == 0xFF1B ||
                          (uint32_t) s[0] == 0x3002 || (uint32_t) s[0] == 0xFF01 || (uint32_t) s[0] == 0xFF1F ||
                          s[0] == ',' || s[0] == ';' || s[0] == '.' || s[0] == '!' || s[0] == '?'))
        return true;
    size_t i = 0;
    while (i + 1 < s.size() && is_rust_ws((uint32_t) s[i])) ++i;
    if (i == 0 || i + 1 != s.size()) return false;
    const uint32_t last = (uint32_t) s[i];
    return last == '-' || last == 0x2022 || last == 0x00B7;
}

// clause_re split with captures kept: ([，、；。！？,;.!?]|\s+[-•·])
std::vector<U> split_clauses(const U& s) {
    std::vector<U> parts;
    size_t last = 0;
    size_t i = 0;
    auto is_single = [](uint32_t c) {
        return c == 0xFF0C || c == 0x3001 || c == 0xFF1B || c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == ',' ||
               c == ';' || c == '.' || c == '!' || c == '?';
    };
    while (i < s.size()) {
        size_t end = 0;
        const uint32_t c = (uint32_t) s[i];
        if (is_single(c)) {
            end = i + 1;
        } else if (is_rust_ws(c)) {
            size_t j = i;
            while (j < s.size() && is_rust_ws((uint32_t) s[j])) ++j;
            if (j < s.size() && ((uint32_t) s[j] == '-' || (uint32_t) s[j] == 0x2022 || (uint32_t) s[j] == 0x00B7))
                end = j + 1;
        }
        if (end) {
            if (i > last) parts.push_back(s.substr(last, i - last));
            parts.push_back(s.substr(i, end - i));
            last = end;
            i = end;
        } else {
            ++i;
        }
    }
    if (last < s.size()) parts.push_back(s.substr(last));
    return parts;
}

std::vector<U> split_long_fragment(const U& fragment, size_t max_len) {
    if (semantic_length_u32(fragment) <= max_len) return {fragment};
    std::vector<U> merged;
    for (const U& part : split_clauses(fragment)) {
        if (part.empty()) continue;
        if (!merged.empty() && is_clause_delim(part)) merged.back() += part;
        else merged.push_back(part);
    }
    std::vector<U> fragments;
    U current;
    for (const U& clause : merged) {
        const size_t clause_sem = semantic_length_u32(clause);
        if (clause_sem > max_len) {
            if (!current.empty()) {
                fragments.push_back(current);
                current.clear();
            }
            fragments.push_back(clause);
            continue;
        }
        if (semantic_length_u32(current) + clause_sem <= max_len) {
            current += clause;
        } else {
            if (!current.empty()) fragments.push_back(current);
            current = clause;
        }
    }
    if (!current.empty()) fragments.push_back(current);
    return fragments;
}

void append_text_fragment(std::vector<U>& fragments, U next, size_t max_len, size_t min_tail_length) {
    size_t start = 0;
    while (start < next.size()) {
        const uint32_t c = (uint32_t) next[start];
        if (c == 0xFF0C || c == ',' || c == ':' || c == ';' || is_py_ws(c)) ++start;
        else break;
    }
    next.erase(0, start);
    if (!has_valid_content(next)) return;
    if (fragments.empty()) {
        fragments.push_back(std::move(next));
        return;
    }
    U& last = fragments.back();
    const size_t last_sem = semantic_length_u32(last);
    const size_t new_sem = semantic_length_u32(next);
    if (last_sem + new_sem <= max_len) {
        const char32_t tail = last.back();
        if ((tail == (char32_t) 0x3002 || tail == (char32_t) 0xFF01 || tail == (char32_t) 0xFF1F) &&
            new_sem < min_tail_length) {
            fragments.push_back(std::move(next));
        } else {
            const bool starts_alnum = !next.empty() && is_ascii_alnum((uint32_t) next[0]);
            if (!last.empty() && last.back() != ' ' && starts_alnum) last.push_back(' ');
            last += next;
        }
    } else {
        fragments.push_back(std::move(next));
    }
}

std::vector<U> cut_text(const U& text, size_t max_len, size_t min_tail_length) {
    if (!has_valid_content(text)) return {};
    const auto shields = build_shields(text);
    const U processed = shield_structures(text, shields);
    if (semantic_length_u32(processed) <= max_len) return {text};

    std::vector<U> sentences;
    U sentence;
    for (char32_t ch : processed) {
        sentence.push_back(ch);
        const uint32_t u = (uint32_t) ch;
        if (u == 0x3002 || u == 0xFF01 || u == 0xFF1F || u == '.' || u == '!' || u == '?') {
            U trimmed = trim_u32(sentence);
            if (!trimmed.empty()) sentences.push_back(std::move(trimmed));
            sentence.clear();
        }
    }
    if (!sentence.empty()) {
        U trimmed = trim_u32(sentence);
        if (!trimmed.empty()) sentences.push_back(std::move(trimmed));
    }

    std::vector<U> fragments;
    for (const U& sent : sentences) {
        std::vector<U> clauses;
        U clause;
        auto flush = [&]() {
            U trimmed = trim_u32(clause);
            if (!trimmed.empty() && has_valid_content(trimmed)) clauses.push_back(std::move(trimmed));
            else if (!trimmed.empty() && !clauses.empty()) clauses.back() += trimmed;
            clause.clear();
        };
        for (char32_t ch : sent) {
            clause.push_back(ch);
            const uint32_t u = (uint32_t) ch;
            if (u == 0xFF0C || u == ',' || u == ';' || u == 0xFF1B) flush();
        }
        if (!clause.empty()) flush();

        size_t i = 0;
        while (i < clauses.size()) {
            const U& c = clauses[i];
            const size_t clause_sem = semantic_length_u32(c);
            if (clause_sem < min_tail_length && i + 1 < clauses.size()) {
                const U combined = c + clauses[i + 1];
                if (semantic_length_u32(combined) <= max_len) {
                    append_text_fragment(fragments, combined, max_len, min_tail_length);
                    i += 2;
                    continue;
                }
            }
            if (clause_sem > max_len) {
                for (const U& frag : split_long_fragment(c, max_len))
                    append_text_fragment(fragments, frag, max_len, min_tail_length);
            } else {
                append_text_fragment(fragments, c, max_len, min_tail_length);
            }
            ++i;
        }
    }
    std::vector<U> restored;
    restored.reserve(fragments.size());
    for (const U& f : fragments) restored.push_back(restore_shields(f, shields));
    return restored;
}

}  // namespace

int text_chunk_budget(const std::string& text) {
    size_t cjk = 0, other = 0;
    for (char32_t ch : decode_utf8(text)) {
        const uint32_t u = (uint32_t) ch;
        if ((u >= 0x3040 && u <= 0x30FF) || (u >= 0x3400 && u <= 0x4DBF) || (u >= 0x4E00 && u <= 0x9FFF) ||
            (u >= 0xAC00 && u <= 0xD7AF))
            ++cjk;
        else if (is_ascii_alnum(u) || (u >= 0x80 && u <= 0x7FF))
            ++other;
    }
    return cjk > other ? 50 : 300;
}

size_t semantic_length(const std::string& text) { return semantic_length_u32(decode_utf8(text)); }

bool split_text(const std::string& text, size_t max_semantic_length, std::vector<std::string>& fragments,
                std::string& err) {
    fragments.clear();
    if (max_semantic_length == 0) max_semantic_length = 1;
    const std::vector<U> raw = cut_text(decode_utf8(text), max_semantic_length, 5);
    for (const U& f : raw) {
        const std::string s = encode_utf8(f);
        if (!trim_u32(decode_utf8(s)).empty()) fragments.push_back(s);
    }
    bool synthesizable = false;
    for (const std::string& s : fragments) {
        for (char32_t ch : decode_utf8(s)) {
            if (is_alnum_any((uint32_t) ch)) {
                synthesizable = true;
                break;
            }
        }
        if (synthesizable) break;
    }
    if (fragments.empty() || !synthesizable) {
        err = "ming: text produced no synthesizable fragments: \"" + text + "\"";
        fragments.clear();
        return false;
    }
    return true;
}

}  // namespace basalt::models::ming
