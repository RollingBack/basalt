// include/basalt/models/fishdrama3/raw_index.hpp - pack `audio_tower.index` / `codec.index` (raw tensor TOC).
//
// Must not go through core::parse_json: Json::kJsonArrayKeep truncates every array at 64, and these indexes
// hold 192 / 541 tensors. Scan the JSON forward instead.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::models::fishdrama3 {

struct RawTensor {
    std::string name;
    std::string dtype;   // BF16 | F32 | F16 | BOOL | U8 | ...
    std::vector<int64_t> shape;
    uint64_t offset = 0;   // byte offset inside the sibling data section
    uint64_t bytes = 0;
};

/// Parse `{"format":"raw","tensors":[{name,dtype,shape,offset,bytes}, ...]}`. False with `err` on syntax or
/// bounds failures against `section_bytes` (pass 0 to skip the size check).
bool parse_raw_index(std::string_view text, std::vector<RawTensor>& out, std::string& err,
                     uint64_t section_bytes = 0);

}  // namespace basalt::models::fishdrama3
