// src/models/ming/frontend.hpp - Ming text frontend: semantic length, chunk budget and punctuation split.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::models::ming {

/// CJK/kana/Hangul-dominant text chunks at 50 semantic units, else 300 (audio.cpp default_text_chunk_size).
int text_chunk_budget(const std::string& text);

/// One CJK char/kana/hangul syllable or one Latin word counts as 1.
size_t semantic_length(const std::string& text);

/// Cut text into fragments of at most max_semantic_length semantic units (min tail 5, trailing fragment trimming).
bool split_text(const std::string& text, size_t max_semantic_length, std::vector<std::string>& fragments,
                std::string& err);

}  // namespace basalt::models::ming
