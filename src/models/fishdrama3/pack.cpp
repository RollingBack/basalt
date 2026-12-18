// src/models/fishdrama3/pack.cpp
#include "basalt/models/fishdrama3/pack.hpp"

#include <string_view>

namespace basalt::models::fishdrama3 {
namespace {

bool load_section(core::ModelFile& file, const char* data_name, const char* index_name, AudioSection& sec,
                  std::string& err) {
    sec = {};
    sec.range = file.range(data_name);
    if (sec.range.empty()) {
        err = std::string(data_name) + ": missing section";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!file.read(index_name, raw, err)) return false;
    const std::string_view text(reinterpret_cast<const char*>(raw.data()), raw.size());
    if (!parse_raw_index(text, sec.index, err, sec.range.bytes)) return false;
    sec.by_name.reserve(sec.index.size());
    for (size_t i = 0; i < sec.index.size(); ++i) {
        if (!sec.by_name.emplace(sec.index[i].name, i).second) {
            err = std::string(index_name) + ": duplicate " + sec.index[i].name;
            return false;
        }
    }
    return true;
}

bool expect(const AudioSection& sec, const std::string& name, const char* dtype, std::initializer_list<int64_t> shape,
            std::string& err) {
    const auto it = sec.by_name.find(name);
    if (it == sec.by_name.end()) {
        err = "audio_tower: missing " + name;
        return false;
    }
    const RawTensor& t = sec.index[it->second];
    if (t.dtype != dtype) {
        err = name + ": dtype " + t.dtype + ", expected " + dtype;
        return false;
    }
    if (t.shape.size() != shape.size()) {
        err = name + ": rank mismatch";
        return false;
    }
    size_t i = 0;
    for (int64_t d : shape) {
        if (t.shape[i++] != d) {
            err = name + ": shape mismatch";
            return false;
        }
    }
    return true;
}

}  // namespace

bool AudioPack::open(const std::string& path, std::string& err) {
    if (!file.open(path, err, /*allow_parts=*/true)) return false;
    if (!file.load_meta(err)) return false;
    const core::Json* arch = file.meta().get("arch");
    if (!arch || !arch->is_string() || arch->s != "fishdrama3") {
        // also accept general.architecture inside gguf_kv
        const core::Json* kv = file.meta().get("gguf_kv");
        const core::Json* ga = kv && kv->is_object() ? kv->get("general.architecture") : nullptr;
        if (!ga || !ga->is_string() || ga->s != "fishdrama3") {
            err = path + ": not a fishdrama3 pack";
            return false;
        }
    }
    const core::Json* kv = file.meta().get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = path + ": meta has no gguf_kv";
        return false;
    }
    geo = audio_geometry(*kv);
    const bool bad = geo.sample_rate <= 0 || geo.frame_samples <= 0 || geo.num_codebooks <= 0 ||
                     geo.shared_layers <= 0 || geo.codebook_layers != geo.num_codebooks - 1 || geo.dim <= 0 ||
                     geo.intermediate_size <= 0 || geo.n_head <= 0 || geo.n_local_heads <= 0 || geo.head_dim <= 0 ||
                     geo.n_head % geo.n_local_heads != 0 || geo.codebook_vocab <= 0 || geo.residual_codebook <= 0 ||
                     geo.residual_codebook > geo.codebook_vocab || geo.vq_backbone_codebooks < 0 ||
                     geo.vq_backbone_codebooks >= geo.num_codebooks || geo.rotary_percent <= 0.f ||
                     geo.rotary_percent > 1.f || geo.norm_eps <= 0.f || geo.rope_base <= 0.f || geo.eos_token < 0 ||
                     geo.semantic_start_token < 0 || geo.semantic_end_token < geo.semantic_start_token ||
                     geo.semantic_end_token - geo.semantic_start_token + 1 != geo.codebook_vocab;
    if (bad) {
        err = path + ": invalid fishdrama3 audio geometry";
        return false;
    }
    if (!load_section(file, "audio_tower", "audio_tower.index", tower, err)) return false;
    if (!load_section(file, "codec", "codec.index", codec, err)) return false;
    return true;
}

bool AudioPack::read_tensor(const AudioSection& sec, const RawTensor& t, std::vector<uint8_t>& out,
                            std::string& err) const {
    out.resize(t.bytes);
    return core::read_range_at(sec.range, t.offset, out.data(), t.bytes, err);
}

bool AudioPack::check_tower_layout(std::string& err) const {
    if (tower.index.size() != 192) {
        err = "audio_tower: " + std::to_string(tower.index.size()) + " tensors, expected 192";
        return false;
    }
    if (geo.num_codebooks != 10 || geo.shared_layers != 4 || geo.codebook_layers != 9) {
        err = "audio meta geometry does not match Drama 3 (10/4/9)";
        return false;
    }
    const int V = geo.codebook_vocab, D = geo.dim, I = geo.intermediate_size, H = geo.head_dim;
    const int q_w = geo.n_head * H, kv_w = geo.n_local_heads * H;
    if (!expect(tower, "audio_decoder.codebook_embeddings.weight", "BF16", {V * geo.num_codebooks, D}, err))
        return false;
    for (int i = 0; i < geo.shared_layers; ++i) {
        const std::string p = "audio_decoder_mtp_shared.layers." + std::to_string(i) + ".";
        if (!expect(tower, p + "semantic_embedding.weight", "BF16", {V, D}, err)) return false;
        if (!expect(tower, p + "enorm.weight", "BF16", {D}, err)) return false;
        if (!expect(tower, p + "hnorm.weight", "BF16", {D}, err)) return false;
        if (!expect(tower, p + "eh_proj.weight", "BF16", {D, 2 * D}, err)) return false;
        if (!expect(tower, p + "transformer_layer.attention.wqkv.weight", "BF16", {2 * q_w + 2 * kv_w, D}, err))
            return false;
        if (!expect(tower, p + "transformer_layer.attention.wo.weight", "BF16", {D, q_w}, err)) return false;
        if (!expect(tower, p + "transformer_layer.attention.q_norm.weight", "BF16", {H}, err)) return false;
        if (!expect(tower, p + "transformer_layer.attention.k_norm.weight", "BF16", {H}, err)) return false;
        if (!expect(tower, p + "transformer_layer.feed_forward.w1.weight", "BF16", {I, D}, err)) return false;
        if (!expect(tower, p + "transformer_layer.feed_forward.w3.weight", "BF16", {I, D}, err)) return false;
        if (!expect(tower, p + "transformer_layer.feed_forward.w2.weight", "BF16", {D, I}, err)) return false;
        if (!expect(tower, p + "transformer_layer.attention_norm.weight", "BF16", {D}, err)) return false;
        if (!expect(tower, p + "transformer_layer.ffn_norm.weight", "BF16", {D}, err)) return false;
        if (!expect(tower, p + "final_layernorm.weight", "BF16", {D}, err)) return false;
    }
    for (int j = 0; j < geo.codebook_layers; ++j) {
        const std::string p = "audio_decoder_mtp.layers." + std::to_string(j) + ".";
        if (!expect(tower, p + "codebook_embedding.weight", "BF16", {V, D}, err)) return false;
        if (!expect(tower, p + "transformer_layer.attention.wqkv.weight", "BF16", {2 * q_w + 2 * kv_w, D}, err))
            return false;
        if (!expect(tower, "audio_decoder_mtp.heads." + std::to_string(j) + ".weight", "BF16", {V, D}, err))
            return false;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
