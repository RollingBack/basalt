// src/models/fishdrama3/audio_meta.cpp
#include "basalt/models/fishdrama3/audio_meta.hpp"

#include "basalt/model/pack_json.hpp"

#include <cstdio>

namespace basalt::models::fishdrama3 {
namespace {

const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string("fishdrama3.") + suffix);
}

int64_t key_i(const GgufFile& g, const char* suffix, int64_t fallback) {
    const MetaValue* v = key(g, suffix);
    return v && v->is_num() ? (int64_t) v->num() : fallback;
}

float key_f(const GgufFile& g, const char* suffix, float fallback) {
    const MetaValue* v = key(g, suffix);
    return v && v->is_num() ? (float) v->num() : fallback;
}

}  // namespace

AudioGeometry audio_geometry(const GgufFile& g) {
    AudioGeometry a;
    a.sample_rate = (int) key_i(g, "audio.sample_rate", a.sample_rate);
    a.frame_samples = (int) key_i(g, "audio.frame_samples", a.frame_samples);
    a.num_codebooks = (int) key_i(g, "audio.num_codebooks", a.num_codebooks);
    a.shared_layers = (int) key_i(g, "audio.shared_layers", a.shared_layers);
    a.codebook_layers = (int) key_i(g, "audio.codebook_layers", a.codebook_layers);
    a.dim = (int) key_i(g, "audio.dim", a.dim);
    a.text_dim = (int) key_i(g, "audio.text_dim", a.text_dim);
    a.hidden_dim = (int) key_i(g, "audio.hidden_dim", a.hidden_dim);
    a.intermediate_size = (int) key_i(g, "audio.intermediate_size", a.intermediate_size);
    a.n_head = (int) key_i(g, "audio.n_head", a.n_head);
    a.n_local_heads = (int) key_i(g, "audio.n_local_heads", a.n_local_heads);
    a.head_dim = (int) key_i(g, "audio.head_dim", a.head_dim);
    a.rope_base = key_f(g, "audio.rope_base", a.rope_base);
    a.rotary_percent = key_f(g, "audio.rotary_percent", a.rotary_percent);
    a.norm_eps = key_f(g, "audio.norm_eps", a.norm_eps);
    a.codebook_vocab = (int) key_i(g, "audio.codebook_vocab", a.codebook_vocab);
    a.residual_codebook = (int) key_i(g, "audio.residual_codebook", a.residual_codebook);
    a.vq_backbone_codebooks = (int) key_i(g, "audio.vq_backbone_codebooks", a.vq_backbone_codebooks);
    a.semantic_start_token = key_i(g, "audio.semantic_start_token", a.semantic_start_token);
    a.semantic_end_token = key_i(g, "audio.semantic_end_token", a.semantic_end_token);
    a.pad_token = key_i(g, "audio.pad_token", a.pad_token);
    a.eos_token = key_i(g, "audio.eos_token", a.eos_token);
    return a;
}

AudioGeometry audio_geometry(const core::Json& gguf_kv) {
    using basalt::model::pack_json::num_or;
    auto k = [&](const char* suffix) { return gguf_kv.get(std::string("fishdrama3.") + suffix); };
    AudioGeometry a;
    a.sample_rate = (int) num_or(k("audio.sample_rate"), a.sample_rate);
    a.frame_samples = (int) num_or(k("audio.frame_samples"), a.frame_samples);
    a.num_codebooks = (int) num_or(k("audio.num_codebooks"), a.num_codebooks);
    a.shared_layers = (int) num_or(k("audio.shared_layers"), a.shared_layers);
    a.codebook_layers = (int) num_or(k("audio.codebook_layers"), a.codebook_layers);
    a.dim = (int) num_or(k("audio.dim"), a.dim);
    a.text_dim = (int) num_or(k("audio.text_dim"), a.text_dim);
    a.hidden_dim = (int) num_or(k("audio.hidden_dim"), a.hidden_dim);
    a.intermediate_size = (int) num_or(k("audio.intermediate_size"), a.intermediate_size);
    a.n_head = (int) num_or(k("audio.n_head"), a.n_head);
    a.n_local_heads = (int) num_or(k("audio.n_local_heads"), a.n_local_heads);
    a.head_dim = (int) num_or(k("audio.head_dim"), a.head_dim);
    a.rope_base = (float) num_or(k("audio.rope_base"), a.rope_base);
    a.rotary_percent = (float) num_or(k("audio.rotary_percent"), a.rotary_percent);
    a.norm_eps = (float) num_or(k("audio.norm_eps"), a.norm_eps);
    a.codebook_vocab = (int) num_or(k("audio.codebook_vocab"), a.codebook_vocab);
    a.residual_codebook = (int) num_or(k("audio.residual_codebook"), a.residual_codebook);
    a.vq_backbone_codebooks = (int) num_or(k("audio.vq_backbone_codebooks"), a.vq_backbone_codebooks);
    a.semantic_start_token = (int64_t) num_or(k("audio.semantic_start_token"), (double) a.semantic_start_token);
    a.semantic_end_token = (int64_t) num_or(k("audio.semantic_end_token"), (double) a.semantic_end_token);
    a.pad_token = (int64_t) num_or(k("audio.pad_token"), (double) a.pad_token);
    a.eos_token = (int64_t) num_or(k("audio.eos_token"), (double) a.eos_token);
    return a;
}

std::string describe_audio(const AudioGeometry& a) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%d codebooks, shared %d + residual %d, dim %d/%d, semantic [%lld,%lld], %d Hz",
                  a.num_codebooks, a.shared_layers, a.codebook_layers, a.dim, a.intermediate_size,
                  (long long) a.semantic_start_token, (long long) a.semantic_end_token, a.sample_rate);
    return buf;
}

}  // namespace basalt::models::fishdrama3
