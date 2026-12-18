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
    std::printf("fishdrama3_prompt_test: ok\n");
    return 0;
}
