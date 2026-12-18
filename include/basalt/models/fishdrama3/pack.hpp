// include/basalt/models/fishdrama3/pack.hpp - open a fishdrama3 .basalt and map audio_tower / codec sections.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/fishdrama3/audio_meta.hpp"
#include "basalt/models/fishdrama3/raw_index.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::fishdrama3 {

struct AudioSection {
    core::FileRange range;
    std::vector<RawTensor> index;
    /// name -> index into `index` (empty until open()).
    std::unordered_map<std::string, size_t> by_name;
};

/// Pack-side voice assets: indexes always, payload optional (host blob for tests / CPU paths).
struct AudioPack {
    core::ModelFile file;
    AudioGeometry geo;
    AudioSection tower;
    AudioSection codec;

    /// Open `path`, load meta + both indexes. Does not read the multi-GB payloads.
    bool open(const std::string& path, std::string& err);

    /// Read one tensor's bytes from `sec` into `out` (host).
    bool read_tensor(const AudioSection& sec, const RawTensor& t, std::vector<uint8_t>& out, std::string& err) const;

    /// Validate tower index against Drama 3's expected 192-tensor layout (names + shapes).
    bool check_tower_layout(std::string& err) const;
};

}  // namespace basalt::models::fishdrama3
