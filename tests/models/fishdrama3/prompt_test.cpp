// tests/models/fishdrama3/prompt_test.cpp - Drama 3 text validation and speaker-tag rules.
#include "basalt/models/fishdrama3/prompt.hpp"

#include <cstdio>
#include <string>

int main() {
    std::string err;
    using basalt::models::fishdrama3::validate_drama3_text;
    using basalt::models::fishdrama3::with_speaker_tag;

    if (!validate_drama3_text("<|speaker:0|> hello", "text", err)) {
        std::fprintf(stderr, "valid text rejected: %s\n", err.c_str());
        return 1;
    }
    err.clear();
    if (validate_drama3_text("<|speaker:999999999999999999999999|> x", "text", err)) {
        std::fprintf(stderr, "huge speaker id accepted\n");
        return 1;
    }
    err.clear();
    if (validate_drama3_text("<|speaker:07|> x", "text", err)) {
        std::fprintf(stderr, "leading-zero speaker id accepted\n");
        return 1;
    }
    err.clear();
    if (validate_drama3_text("\xE3\x80\x80", "text", err)) {
        std::fprintf(stderr, "U+3000-only text accepted\n");
        return 1;
    }
    err.clear();
    if (validate_drama3_text(" \t\n", "text", err)) {
        std::fprintf(stderr, "ASCII whitespace-only text accepted\n");
        return 1;
    }
    const std::string fullwidth = "\xE3\x80\x80<|speaker:1|> hi";
    const std::string keep = with_speaker_tag(fullwidth);
    if (keep != fullwidth) {
        std::fprintf(stderr, "fullwidth-space speaker tag was not recognized: [%s]\n", keep.c_str());
        return 1;
    }
    if (with_speaker_tag("hi") != "<|speaker:0|> hi") {
        std::fprintf(stderr, "plain text not tagged speaker 0\n");
        return 1;
    }
    using basalt::models::fishdrama3::split_by_length;
    using basalt::models::fishdrama3::split_drama3_text;
    using basalt::models::fishdrama3::Drama3History;
    using basalt::models::fishdrama3::kDrama3ChunkBytes;
    {
        const std::string s = "  Hello there.  ";
        const auto chunks = split_by_length(s, 300);
        if (chunks.size() != 1 || chunks[0] != s) {
            std::fprintf(stderr, "short text changed\n");
            return 1;
        }
        if (!split_by_length(" \n ", 300).empty()) {
            std::fprintf(stderr, "whitespace-only text not empty\n");
            return 1;
        }
        std::string sent;
        for (int i = 0; i < 40; ++i) sent += "Sentence number " + std::to_string(i) + " is here.";
        const auto sc = split_by_length(sent, 100);
        if (sc.size() < 2) {
            std::fprintf(stderr, "sentence split produced %zu chunks\n", sc.size());
            return 1;
        }
        std::string joined;
        for (const auto& c : sc) {
            if (c.size() > 100 || c.back() != '.') {
                std::fprintf(stderr, "bad sentence chunk [%s]\n", c.c_str());
                return 1;
            }
            joined += c;
        }
        if (joined != sent) {
            std::fprintf(stderr, "sentence chunks did not rejoin\n");
            return 1;
        }
        std::string zh;
        for (int i = 0; i < 20; ++i) zh += "今天天气很好，我们去公园散步。";
        const auto zc = split_by_length(zh, 100);
        std::string zjoined;
        for (const auto& c : zc) {
            if (c.size() > 100) {
                std::fprintf(stderr, "zh chunk too long\n");
                return 1;
            }
            zjoined += c;
        }
        if (zjoined != zh) {
            std::fprintf(stderr, "zh chunks did not rejoin\n");
            return 1;
        }
        std::string clauses;
        for (int i = 0; i < 20; ++i) clauses += (i ? "，" : "") + std::string("这是一个很长的分句");
        const auto cc = split_by_length(clauses, 60);
        for (size_t i = 0; i + 1 < cc.size(); ++i) {
            const std::string mark = "，";
            if (cc[i].size() < mark.size() || cc[i].compare(cc[i].size() - mark.size(), mark.size(), mark) != 0) {
                std::fprintf(stderr, "clause chunk not ending in mark\n");
                return 1;
            }
        }
        std::string whisper = "<whisper>";
        for (int i = 0; i < 10; ++i) whisper += "secret words. ";
        whisper += "</whisper>";
        std::string prot;
        for (int i = 0; i < 10; ++i) prot += "Pi is 3.14159 roughly. ";
        prot += whisper + " [laughing] done.";
        const auto pc = split_by_length(prot, 60);
        bool has_whisper = false, has_bracket = false, bad_decimal = false;
        for (const auto& c : pc) {
            if (c == whisper) has_whisper = true;
            if (c.find("[laughing]") != std::string::npos) has_bracket = true;
            if (c.size() >= 2 && c.compare(c.size() - 2, 2, "3.") == 0) bad_decimal = true;
        }
        if (!has_whisper || !has_bracket || bad_decimal) {
            std::fprintf(stderr, "protected span test failed: %d %d %d\n", (int) has_whisper, (int) has_bracket,
                         (int) bad_decimal);
            return 1;
        }
    }
    {
        const std::string text = "<|speaker:0|>A1<|speaker:1|>B1<|speaker:0|>A2<|speaker:2|>C1<|speaker:3|>D1";
        const auto chunks = split_drama3_text(text, 300, 3);
        const std::vector<std::string> want = {"<|speaker:0|> A1\n<|speaker:1|> B1\n<|speaker:0|> A2\n<|speaker:2|> C1",
                                               "<|speaker:3|> D1"};
        if (chunks != want) {
            std::fprintf(stderr, "speaker regrouping differs (%zu chunks)\n", chunks.size());
            return 1;
        }
        const auto one = split_drama3_text("Hello.", kDrama3ChunkBytes, 3);
        if (one.size() != 1 || one[0] != "Hello.") {
            std::fprintf(stderr, "untagged text split failed\n");
            return 1;
        }
        std::string longseg;
        for (int i = 0; i < 10; ++i) longseg += "This sentence is long enough. ";
        const auto lc = split_drama3_text("<|speaker:0|>" + longseg + "<|speaker:0|>Short.", 100);
        if (lc.size() < 3 || lc.back().compare(lc.back().size() - 6, 6, "Short.") != 0) {
            std::fprintf(stderr, "long speaker segments split failed (%zu)\n", lc.size());
            return 1;
        }
        for (const auto& c : lc) {
            size_t p = 0;
            while (p < c.size()) {
                size_t e = c.find('\n', p);
                if (e == std::string::npos) e = c.size();
                if (c.compare(p, 14, "<|speaker:0|> ") != 0) {
                    std::fprintf(stderr, "segment lost speaker tag: [%s]\n", c.substr(p, e - p).c_str());
                    return 1;
                }
                p = e + 1;
            }
        }
    }
    {
        Drama3History h(1);
        if (h.candidates().size() != 1 || h.candidates()[0].size() != 0) {
            std::fprintf(stderr, "empty history candidates wrong\n");
            return 1;
        }
        for (int i = 0; i < 3; ++i) h.push("chunk " + std::to_string(i), std::vector<int32_t>{(int32_t) i}, 1);
        const auto cands = h.candidates();
        if (cands.size() != 3 || cands[0].size() != 2 || cands[0][0].text != "chunk 0" ||
            cands[0][1].text != "chunk 2" || cands[1].size() != 1 || cands[1][0].text != "chunk 0" ||
            !cands[2].empty()) {
            std::fprintf(stderr, "history candidates wrong\n");
            return 1;
        }
    }
    std::printf("fishdrama3_prompt_test: ok\n");
    return 0;
}
