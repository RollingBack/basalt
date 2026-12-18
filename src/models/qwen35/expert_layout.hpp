// src/models/qwen35/expert_layout.hpp - pack `experts.layout` (v5/v6/v7 lines) parsed into per-layer geometry.
#pragma once

#include "basalt/kernels/moe_ffn.hpp"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::qwen35 {

struct ExpertLayout {
    int n_layers = 0;
    std::vector<int> type;        // gu_type per layer, in `expected_layers` order
    std::vector<uint64_t> offset; // bytes from the section start
    std::vector<uint64_t> blob;   // bytes of one expert
    uint64_t total = 0;
};

inline bool parse_experts_layout(const std::string& text, const std::vector<int>& expected_layers, int n_expert,
                                 int hidden, int ff, ExpertLayout& out, std::string& err) {
    out = {};
    const size_t n = expected_layers.size();
    out.n_layers = (int) n;
    out.type.assign(n, 0);
    out.offset.assign(n, 0);
    out.blob.assign(n, 0);
    std::vector<bool> seen(n, false);
    std::istringstream is(text);
    std::string line;
    int line_no = 0;
    while (std::getline(is, line)) {
        ++line_no;
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        line.erase(0, first);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int64_t layer = 0, gu = 0, dn = 0;
        uint64_t off = 0, blob = 0;
        if (!(ls >> layer >> gu >> dn >> off >> blob)) {
            err = "experts.layout line " + std::to_string(line_no) + ": expected layer gu_type d_type offset blob_bytes";
            return false;
        }
        int up = gu;
        if (ls >> up) {
            if (up != gu) {
                err = "experts.layout layer " + std::to_string(layer) + ": mixed up_type is not supported";
                return false;
            }
        }
        if (gu != dn) {
            err = "experts.layout layer " + std::to_string(layer) + ": mixed gu/down types are not supported";
            return false;
        }
        const auto it = std::find(expected_layers.begin(), expected_layers.end(), (int) layer);
        if (layer < 0 || it == expected_layers.end()) {
            err = "experts.layout: unexpected layer " + std::to_string(layer);
            return false;
        }
        const size_t slot = (size_t) (it - expected_layers.begin());
        if (seen[slot]) {
            err = "experts.layout: duplicate layer " + std::to_string(layer);
            return false;
        }
        const uint64_t want_blob = kernels::moe::expert_blob_bytes((int) gu, hidden, ff);
        if (want_blob == 0) {
            err = "experts.layout layer " + std::to_string(layer) + ": expert type " + std::to_string(gu) +
                  " is not supported";
            return false;
        }
        if (blob != want_blob) {
            err = "experts.layout layer " + std::to_string(layer) + ": blob_bytes " + std::to_string(blob) +
                  " != " + std::to_string(want_blob) + " for type " + std::to_string(gu);
            return false;
        }
        seen[slot] = true;
        out.type[slot] = (int) gu;
        out.offset[slot] = off;
        out.blob[slot] = blob;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!seen[i]) {
            err = "experts.layout: missing layer " + std::to_string(expected_layers[i]);
            return false;
        }
    }
    uint64_t run = 0;
    for (size_t i = 0; i < n; ++i) {
        if (out.offset[i] != run) {
            err = "experts.layout layer " + std::to_string(expected_layers[i]) + ": offset " +
                  std::to_string(out.offset[i]) + " != " + std::to_string(run);
            return false;
        }
        run += out.blob[i] * (uint64_t) n_expert;
    }
    out.total = run;
    return true;
}

}  // namespace basalt::models::qwen35
