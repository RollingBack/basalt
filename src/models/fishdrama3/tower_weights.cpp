// src/models/fishdrama3/tower_weights.cpp
#include "basalt/models/fishdrama3/tower_weights.hpp"

namespace basalt::models::fishdrama3 {
namespace {

bool bind_mat(const AudioSection& sec, const uint8_t* base, size_t base_bytes, const std::string& name, Bf16Mat& m,
              std::string& err) {
    const auto it = sec.by_name.find(name);
    if (it == sec.by_name.end()) {
        err = "tower: missing " + name;
        return false;
    }
    const RawTensor& t = sec.index[it->second];
    if (t.dtype != "BF16") {
        err = name + ": expected BF16";
        return false;
    }
    if (t.shape.size() == 1) {
        m.rows = t.shape[0];
        m.cols = 1;
    } else if (t.shape.size() == 2) {
        m.rows = t.shape[0];
        m.cols = t.shape[1];
    } else {
        err = name + ": unexpected rank";
        return false;
    }
    if (m.rows <= 0 || m.cols <= 0 || t.offset > base_bytes || t.offset + t.bytes > base_bytes) {
        err = name + ": invalid shape/offset";
        return false;
    }
    const uint64_t numel = (uint64_t) m.rows * (uint64_t) m.cols;
    if (numel > UINT64_MAX / 2 || t.bytes != numel * 2) {
        err = name + ": byte length does not match shape";
        return false;
    }
    m.data = reinterpret_cast<const uint16_t*>(base + t.offset);
    return true;
}

bool bind_layer(const AudioSection& sec, const uint8_t* base, size_t base_bytes, const std::string& prefix,
                bool shared, TowerLayerWeights& L, std::string& err) {
    const char* emb = shared ? "semantic_embedding.weight" : "codebook_embedding.weight";
    return bind_mat(sec, base, base_bytes, prefix + emb, L.embed, err) &&
           bind_mat(sec, base, base_bytes, prefix + "enorm.weight", L.enorm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "hnorm.weight", L.hnorm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "eh_proj.weight", L.eh_proj, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.attention_norm.weight", L.attn_norm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.ffn_norm.weight", L.ffn_norm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "final_layernorm.weight", L.final_norm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.attention.wqkv.weight", L.wqkv, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.attention.wo.weight", L.wo, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.attention.q_norm.weight", L.q_norm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.attention.k_norm.weight", L.k_norm, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.feed_forward.w1.weight", L.w1, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.feed_forward.w3.weight", L.w3, err) &&
           bind_mat(sec, base, base_bytes, prefix + "transformer_layer.feed_forward.w2.weight", L.w2, err);
}

}  // namespace

bool TowerWeights::load(const AudioPack& pack, std::string& err) {
    geo = pack.geo;
    if (!core::read_range(pack.tower.range, blob, err)) return false;
    const uint8_t* base = blob.data();
    const size_t base_bytes = blob.size();
    if (!bind_mat(pack.tower, base, base_bytes, "audio_decoder.codebook_embeddings.weight", codebook_embeddings, err))
        return false;
    shared.resize((size_t) geo.shared_layers);
    residual.resize((size_t) geo.codebook_layers);
    heads.resize((size_t) geo.codebook_layers);
    for (int i = 0; i < geo.shared_layers; ++i) {
        const std::string p = "audio_decoder_mtp_shared.layers." + std::to_string(i) + ".";
        if (!bind_layer(pack.tower, base, base_bytes, p, true, shared[(size_t) i], err)) return false;
    }
    for (int j = 0; j < geo.codebook_layers; ++j) {
        const std::string p = "audio_decoder_mtp.layers." + std::to_string(j) + ".";
        if (!bind_layer(pack.tower, base, base_bytes, p, false, residual[(size_t) j], err)) return false;
        if (!bind_mat(pack.tower, base, base_bytes, "audio_decoder_mtp.heads." + std::to_string(j) + ".weight",
                      heads[(size_t) j], err))
            return false;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
