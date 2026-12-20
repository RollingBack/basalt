// src/models/fireredtts3/pack.cpp
#include "pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <algorithm>

namespace basalt::models::fireredtts3 {
namespace {

const core::Json* key(const core::Json& kv, const char* suffix) {
    return kv.get(std::string("fireredtts3.") + suffix);
}

int64_t ki(const core::Json& kv, const char* suffix, int64_t fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? v->i64() : fallback;
}

bool parse_json_string(const core::Json& kv, const char* suffix, core::Json& out, std::string& err) {
    const core::Json* v = key(kv, suffix);
    if (!v || !v->is_string()) {
        err = std::string("missing fireredtts3.") + suffix;
        return false;
    }
    std::string why;
    if (!core::parse_json(v->s.c_str(), v->s.size(), out, why)) {
        err = std::string("fireredtts3.") + suffix + ": " + why;
        return false;
    }
    return true;
}

}  // namespace

bool Pack::open(const std::string& p, std::string& err) {
    path = p;
    if (!file.open(p, err, true) || !file.load_meta(err)) return false;
    const core::Json& meta = file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "fireredtts3") {
        err = p + ": not a fireredtts3 pack";
        return false;
    }
    const core::Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = p + ": meta has no gguf_kv";
        return false;
    }
    if (!parse_json_string(*kv, "config", config, err)) return false;
    if (!parse_json_string(*kv, "redae_config", redae_config, err)) return false;
    const core::Json* var = key(*kv, "variant");
    variant = var && var->is_string() ? var->s : "base";
    if (variant != "base" && variant != "instruct") {
        err = p + ": fireredtts3.variant must be base or instruct";
        return false;
    }
    n_layers = (int) ki(*kv, "block_count", n_layers);
    hidden = (int) ki(*kv, "embedding_length", hidden);
    ff = (int) ki(*kv, "feed_forward_length", ff);
    n_heads = (int) ki(*kv, "attention.head_count", n_heads);
    n_kv = (int) ki(*kv, "attention.head_count_kv", n_kv);
    head_dim = (int) ki(*kv, "attention.key_length", head_dim);
    const core::Json* epsv = key(*kv, "attention.layer_norm_rms_epsilon");
    if (epsv && epsv->is_number()) eps = (float) epsv->num();
    const core::Json* ropev = key(*kv, "rope.freq_base");
    if (ropev && ropev->is_number()) rope_theta = (float) ropev->num();
    vocab = (int) ki(*kv, "vocab_size", vocab);
    sample_rate = (int) ki(*kv, "speech.output_sample_rate", sample_rate);
    redae_dim = (int) ki(*kv, "speech.latent_dim", redae_dim);
    patch_size = (int) ki(*kv, "speech.patch_size", patch_size);
    downsample_rate = (int) ki(*kv, "speech.downsample_rate", downsample_rate);
    speaker_dim = (int) ki(*kv, "speech.speaker_dim", base() ? 512 : 0);
    text_eot_id = (int) ki(*kv, "token.text_eot_id", text_eot_id);
    audio_sos_id = (int) ki(*kv, "token.audio_sos_id", audio_sos_id);
    image_pad_id = (int) ki(*kv, "token.image_pad_id", image_pad_id);
    video_pad_id = (int) ki(*kv, "token.video_pad_id", video_pad_id);
    sosp_id = (int) ki(*kv, "token.sosp_id", sosp_id);
    eosp_id = (int) ki(*kv, "token.eosp_id", eosp_id);
    const core::Json* sr = meta.get("fireredtts3");
    if (sr && sr->is_object()) {
        const core::Json* has = sr->get("speaker_encoder");
        if (has && has->type == core::Json::Type::Bool) has_campplus = has->b;
    }
    if (n_layers != 28 || hidden != 2048 || ff != 6144 || n_heads != 16 || n_kv != 8 || head_dim != 128 ||
        redae_dim != 64 || patch_size != 4 || downsample_rate != 960 || vocab != 151936) {
        err = p + ": not the FireRedTTS3 geometry";
        return false;
    }
    redae_layers = 18;
    redae_down_layers = 4;
    redae_hidden = 896;
    redae_ff = 3584;
    redae_heads = 14;
    redae_kv = 2;
    redae_head_dim = 128;
    redae_window = 64;
    hop = 480;
    audio_patch = 480;
    n_fft = 1920;
    spec_dim = 1922;
    dit_depth = 11;
    dit_hidden = 1024;
    dit_heads = 16;
    patch_depth = 8;
    patch_hidden = 1024;
    patch_heads = 16;
    history_patches = 2;
    if (base() && speaker_dim != 512) {
        err = p + ": base pack speaker_dim must be 512";
        return false;
    }
    if (!base()) {
        speaker_dim = 0;
        has_campplus = false;
    }
    const core::Json* cfg = config.get("redae_dim");
    if (cfg && cfg->is_number() && (int) cfg->i64() != redae_dim) {
        err = p + ": config redae_dim does not match speech.latent_dim";
        return false;
    }
    gguf = file.range("gguf");
    if (gguf.empty()) {
        err = p + ": missing gguf section";
        return false;
    }
    const core::Json* tens = meta.get("tensors");
    if (!tens || !tens->is_object()) {
        err = p + ": meta has no tensors";
        return false;
    }
    for (const auto& [name, t] : tens->members) {
        TensorInfo info;
        info.name = name;
        const core::Json* type = t.get("type");
        const core::Json* off = t.get("offset");
        const core::Json* bytes = t.get("bytes");
        const core::Json* shape = t.get("shape");
        if (!type || !type->is_string() || !off || !off->is_number() || !bytes || !bytes->is_number() ||
            !shape || !shape->is_array()) {
            err = p + ": malformed tensor " + name;
            return false;
        }
        info.type = type->s;
        info.offset = off->u64();
        info.bytes = bytes->u64();
        if (info.type != "F32" && info.type != "BF16") {
            err = p + ": tensor " + name + " has unsupported type " + info.type;
            return false;
        }
        if (info.offset > gguf.bytes || info.bytes > gguf.bytes - info.offset) {
            err = p + ": tensor " + name + " runs past gguf";
            return false;
        }
        for (auto it = shape->items.rbegin(); it != shape->items.rend(); ++it) info.shape.push_back((int64_t) it->u64());
        by_name.emplace(name, tensors.size());
        tensors.push_back(std::move(info));
    }
    if (has_campplus && find("campplus.head.conv1.weight") == nullptr) has_campplus = false;
    return true;
}

const TensorInfo* Pack::find(const std::string& name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

}  // namespace basalt::models::fireredtts3
