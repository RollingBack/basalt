// include/basalt/models/fishdrama3/prompt.hpp - Drama 3 text (+ optional ref codes) → prompt frames.
#pragma once

#include "basalt/models/fishdrama3/audio_meta.hpp"

#include <cstdint>
#include <deque>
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

struct PromptHistoryTurn {
    std::string text;
    const int32_t* codes = nullptr;         // [num_codebooks * T] row-major codebook-major
    int T = 0;
};

struct PromptRequest {
    std::string text;
    const PromptRef* refs = nullptr;
    int n_refs = 0;
    const PromptHistoryTurn* history = nullptr;
    int n_history = 0;
};

/// Build [rows × (1 + num_codebooks)] int64 frames ending on the open assistant <|voice|> turn.
bool build_voice_frames(const AudioGeometry& geo, const PromptRequest& req, const EncodeSegment& encode,
                        std::vector<int64_t>& frames, int& rows, int& cols, std::string& err);

/// Prefix <|speaker:0|> unless a canonical tag already leads the text.
std::string with_speaker_tag(std::string text);

/// Validate user/reference text (non-empty, no structural tokens, speaker tags 0..15).
bool validate_drama3_text(const std::string& text, const char* location, std::string& err);

/// Long-text chunking ported from fish_omni.chunking: split at sentence ends, then clause marks, then spaces, then raw
/// UTF-8 bytes, packing adjacent pieces up to `max_bytes` (a protected span may exceed it). Protected spans:
/// <|...|>, <tag>...</tag> and [...]. Tagged text is split per speaker segment (long ones cut further, each piece keeping
/// its tag) and regrouped with at most `max_speakers` distinct speakers per chunk.
constexpr int kDrama3ChunkBytes = 300;
constexpr int kDrama3ChunkMaxSpeakers = 3;
std::vector<std::string> split_by_length(const std::string& text, int max_bytes = kDrama3ChunkBytes);
std::vector<std::string> split_drama3_text(const std::string& text, int max_bytes = kDrama3ChunkBytes,
                                           int max_speakers = kDrama3ChunkMaxSpeakers);

/// Chunk history for long-text synthesis: the first chunk stays pinned and the latest `recent_turns` join it. Each
/// candidate() is a history list to try (longest first: drop the oldest recent turn, then the pinned one, then none).
struct Drama3HistoryTurn {
    std::string text;
    std::vector<int32_t> codes;             // [num_codebooks * T], row-major codebook-major
    int T = 0;
};
class Drama3History {
public:
    explicit Drama3History(int recent_turns = 1) : recent_max_(recent_turns < 0 ? 0 : recent_turns) {}
    void push(std::string text, std::vector<int32_t> codes, int T);
    /// History candidates as PromptHistoryTurn vectors, longest first.
    std::vector<std::vector<PromptHistoryTurn>> candidates() const;

private:
    bool has_pinned_ = false;
    Drama3HistoryTurn pinned_;
    std::deque<Drama3HistoryTurn> recent_;
    int recent_max_ = 1;
};

}  // namespace basalt::models::fishdrama3
