// include/basalt/models/fishdrama3/prompt.hpp - Drama 3 text (+ optional ref codes) → prompt frames.
#pragma once

#include "basalt/models/fishdrama3/audio_meta.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::fishdrama3 {

/// Tokenize one UTF-8 segment with special tokens enabled. False + err on failure.
using EncodeSegment = std::function<bool(const std::string& segment, std::vector<int32_t>& ids, std::string& err)>;

struct PromptRef {
    std::string transcript;                 // tagged or plain; builder applies <|speaker:0|> if needed
    const int32_t* codes = nullptr;         // [num_codebooks * T] row-major codebook-major
    int T = 0;
};

struct PromptRequest {
    std::string text;
    const PromptRef* refs = nullptr;
    int n_refs = 0;
};

/// Build [rows × (1 + num_codebooks)] int64 frames ending on the open assistant <|voice|> turn.
bool build_voice_frames(const AudioGeometry& geo, const PromptRequest& req, const EncodeSegment& encode,
                        std::vector<int64_t>& frames, int& rows, int& cols, std::string& err);

/// Prefix <|speaker:0|> unless a canonical tag already leads the text.
std::string with_speaker_tag(std::string text);

/// Validate user/reference text (non-empty, no structural tokens, speaker tags 0..15).
bool validate_drama3_text(const std::string& text, const char* location, std::string& err);

}  // namespace basalt::models::fishdrama3
