// src/program/tokenizer/nfc.cpp - Unicode NFC (canonical decomposition, canonical ordering, composition).
#include "basalt/program/nfc.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program {
namespace {

#include "nfc_data.inc"

constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kNCount = 588, kSCount = 11172;

uint8_t combining_class(uint32_t cp) {
    const uint32_t key = cp << 8;
    const uint32_t* it = std::lower_bound(kNfcCcc, kNfcCcc + kNfcCccCount, key);
    if (it == kNfcCcc + kNfcCccCount || (*it >> 8) != cp) return 0;
    return (uint8_t) (*it & 0xFFu);
}

uint32_t compose_pair(uint32_t a, uint32_t b) {
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount)
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    if (a >= kSBase && a < kSBase + kSCount && ((a - kSBase) % kTCount) == 0 && b > kTBase &&
        b < kTBase + kTCount)
        return a + (b - kTBase);
    const uint64_t key = ((uint64_t) a << 32) | b;
    const uint64_t* it = std::lower_bound(kNfcCompKey, kNfcCompKey + kNfcCompCount, key);
    if (it == kNfcCompKey + kNfcCompCount || *it != key) return 0;
    return kNfcCompVal[(size_t) (it - kNfcCompKey)];
}

bool decode_utf8(std::string_view text, std::vector<uint32_t>& out) {
    out.clear();
    out.reserve(text.size());
    const unsigned char* s = reinterpret_cast<const unsigned char*>(text.data());
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = s[i];
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0) {
            if (i + 1 >= n || (s[i + 1] & 0xC0) != 0x80) return false;
            cp = ((uint32_t) (c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            if (cp < 0x80) return false;
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return false;
            cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) (s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 ||
                (s[i + 3] & 0xC0) != 0x80)
                return false;
            cp = ((uint32_t) (c & 0x07) << 18) | ((uint32_t) (s[i + 1] & 0x3F) << 12) |
                 ((uint32_t) (s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) return false;
            len = 4;
        } else {
            return false;
        }
        out.push_back(cp);
        i += len;
    }
    return true;
}

void append_utf8(std::string& out, uint32_t cp) {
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

}  // namespace

std::string normalize_nfc(std::string_view text) {
    std::vector<uint32_t> cps;
    if (!decode_utf8(text, cps)) return std::string(text);
    // Canonical decomposition (Hangul syllables are algorithmic; others use the full recursive table).
    std::vector<uint32_t> dec;
    dec.reserve(cps.size() + cps.size() / 4);
    for (uint32_t cp : cps) {
        if (cp >= kSBase && cp < kSBase + kSCount) {
            const uint32_t s = cp - kSBase;
            dec.push_back(kLBase + s / kNCount);
            dec.push_back(kVBase + (s % kNCount) / kTCount);
            if (s % kTCount) dec.push_back(kTBase + s % kTCount);
            continue;
        }
        const uint64_t key = (uint64_t) cp << 32;
        const uint64_t* it = std::lower_bound(kNfcDecompIndex, kNfcDecompIndex + kNfcDecompCount, key);
        if (it != kNfcDecompIndex + kNfcDecompCount && (*it >> 32) == cp) {
            const uint32_t off = (uint32_t) (*it & 0xFFFFFFFFu);
            const uint32_t len = kNfcDecompLen[(size_t) (it - kNfcDecompIndex)];
            for (uint32_t i = 0; i < len; ++i) dec.push_back(kNfcDecompSeq[off + i]);
        } else {
            dec.push_back(cp);
        }
    }
    // Canonical ordering of combining marks.
    for (size_t i = 1; i < dec.size(); ++i) {
        const uint8_t cc = combining_class(dec[i]);
        if (cc == 0) continue;
        size_t j = i;
        while (j > 0) {
            const uint8_t prev = combining_class(dec[j - 1]);
            if (prev <= cc) break;
            std::swap(dec[j - 1], dec[j]);
            --j;
        }
    }
    // Canonical composition.
    std::vector<uint32_t> out;
    out.reserve(dec.size());
    if (!dec.empty()) {
        out.push_back(dec[0]);
        size_t starter = 0;
        bool have_starter = combining_class(dec[0]) == 0;
        uint8_t last_cc = combining_class(dec[0]);
        for (size_t i = 1; i < dec.size(); ++i) {
            const uint32_t cp = dec[i];
            const uint8_t cc = combining_class(cp);
            bool composed = false;
            if (have_starter && (last_cc < cc || last_cc == 0)) {
                const uint32_t comp = compose_pair(out[starter], cp);
                if (comp != 0) {
                    out[starter] = comp;
                    composed = true;
                }
            }
            if (!composed) {
                out.push_back(cp);
                if (cc == 0) {
                    starter = out.size() - 1;
                    have_starter = true;
                    last_cc = 0;
                } else {
                    last_cc = cc;
                }
            }
        }
    }
    std::string result;
    result.reserve(text.size());
    for (uint32_t cp : out) append_utf8(result, cp);
    return result;
}

}  // namespace basalt::program
