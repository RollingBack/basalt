// src/models/voxcpm2/pack.cpp
#include "pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <algorithm>

namespace basalt::models::voxcpm2 {
namespace {

const core::Json* key(const core::Json& kv, const char* suffix) {
    return kv.get(std::string("voxcpm2.") + suffix);
}

int64_t ki(const core::Json& kv, const char* suffix, int64_t fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? v->i64() : fallback;
}

}  // namespace

// The CJK split table: [[piece id, [character ids]], ...]. Must not go through core::parse_json —
// Json::n keeps only the first 64 items of any array and this table has ~19700 rows.
bool parse_cjk_split(std::string_view t, std::vector<std::pair<int32_t, std::vector<int32_t>>>& out,
                     std::string& err) {
    size_t i = 0;
    const auto ws = [&] { while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i; };
    const auto lit = [&](char c) {
        ws();
        if (i >= t.size() || t[i] != c) { err = std::string("cjk_split: expected '") + c + "'"; return false; }
        ++i;
        return true;
    };
    const auto num = [&](int32_t& v) {
        ws();
        size_t s = i;
        if (i < t.size() && (t[i] == '-' || t[i] == '+')) ++i;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9') ++i;
        if (i == s) { err = "cjk_split: expected a number"; return false; }
        v = (int32_t) std::stol(std::string(t.substr(s, i - s)));
        return true;
    };
    if (!lit('[')) return false;
    ws();
    if (i < t.size() && t[i] == ']') return true;
    for (;;) {
        int32_t id = 0;
        std::vector<int32_t> chars;
        if (!lit('[') || !num(id) || !lit(',')) return false;
        if (lit('[')) {
            ws();
            if (i < t.size() && t[i] == ']') ++i;
            else
                for (;;) {
                    int32_t c = 0;
                    if (!num(c)) return false;
                    chars.push_back(c);
                    ws();
                    if (i < t.size() && t[i] == ',') { ++i; continue; }
                    if (!lit(']')) return false;
                    break;
                }
        } else if (!err.empty()) {
            return false;
        }
        out.emplace_back(id, std::move(chars));
        if (!lit(']')) return false;  // the row's own closing bracket
        ws();
        if (i < t.size() && t[i] == ',') { ++i; continue; }
        return lit(']');
    }
}

bool Pack::open(const std::string& p, std::string& err) {
    path = p;
    if (!file.open(p, err, true) || !file.load_meta(err)) return false;
    const core::Json& meta = file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "voxcpm2") {
        err = p + ": not a voxcpm2 pack";
        return false;
    }
    const core::Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = p + ": meta has no gguf_kv";
        return false;
    }
    const core::Json* cfgv = key(*kv, "config");
    if (!cfgv || !cfgv->is_string()) {
        err = p + ": missing voxcpm2.config";
        return false;
    }
    std::string why;
    if (!core::parse_json(cfgv->s.c_str(), cfgv->s.size(), config, why)) {
        err = p + ": voxcpm2.config: " + why;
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
    residual_layers = (int) ki(*kv, "residual_block_count", residual_layers);
    enc_layers = (int) ki(*kv, "encoder_block_count", enc_layers);
    enc_hidden = (int) ki(*kv, "encoder_embedding_length", enc_hidden);
    enc_ff = (int) ki(*kv, "encoder_feed_forward_length", enc_ff);
    enc_heads = (int) ki(*kv, "encoder_head_count", enc_heads);
    dit_layers = (int) ki(*kv, "dit_block_count", dit_layers);
    dit_hidden = (int) ki(*kv, "dit_embedding_length", dit_hidden);
    dit_ff = (int) ki(*kv, "dit_feed_forward_length", dit_ff);
    dit_heads = (int) ki(*kv, "dit_head_count", dit_heads);
    fsq_latent = (int) ki(*kv, "fsq_latent_dim", fsq_latent);
    fsq_scale = (int) ki(*kv, "fsq_scale", fsq_scale);
    latent_dim = (int) ki(*kv, "latent_dim", latent_dim);
    patch_size = (int) ki(*kv, "patch_size", patch_size);
    max_length = (int) ki(*kv, "max_length", max_length);
    sample_rate = (int) ki(*kv, "speech.output_sample_rate", sample_rate);
    encode_rate = (int) ki(*kv, "speech.encode_sample_rate", encode_rate);
    encode_hop = (int) ki(*kv, "speech.encode_hop", encode_hop);
    decode_hop = (int) ki(*kv, "speech.decode_hop", decode_hop);
    audio_start_id = (int) ki(*kv, "token.audio_start", audio_start_id);
    audio_end_id = (int) ki(*kv, "token.audio_end", audio_end_id);
    ref_audio_start_id = (int) ki(*kv, "token.ref_audio_start", ref_audio_start_id);
    ref_audio_end_id = (int) ki(*kv, "token.ref_audio_end", ref_audio_end_id);

    const core::Json* lm = config.get("lm_config");
    const core::Json* rs = lm ? lm->get("rope_scaling") : nullptr;
    const core::Json* sf = rs ? rs->get("short_factor") : nullptr;
    const core::Json* mup = lm ? lm->get("use_mup") : nullptr;
    if (!lm || !lm->is_object() || !sf || !sf->is_array() || (int) sf->items.size() != head_dim / 2 ||
        (mup && mup->type == core::Json::Type::Bool && mup->b)) {
        err = p + ": config lacks the RoPE factor table the engine requires";
        return false;
    }
    const core::Json* cfg_rr = key(*kv, "cjk_split");
    if (cfg_rr && cfg_rr->is_string() && !parse_cjk_split(cfg_rr->s, cjk_split, err)) {
        err = p + ": voxcpm2.cjk_split: " + err;
        return false;
    }

    if (n_layers != 28 || hidden != 2048 || ff != 6144 || n_heads != 16 || n_kv != 2 || head_dim != 128 ||
        vocab != 73448 || residual_layers != 8 || enc_layers != 12 || enc_hidden != 1024 || enc_ff != 4096 ||
        enc_heads != 16 || dit_layers != 12 || dit_hidden != 1024 || dit_ff != 4096 || dit_heads != 16 ||
        fsq_latent != 512 || fsq_scale != 9 || latent_dim != 64 || patch_size != 4 || max_length != 8192 ||
        sample_rate != 48000 || encode_rate != 16000 || encode_hop != 640 || decode_hop != 1920) {
        err = p + ": not the VoxCPM2 geometry";
        return false;
    }
    const core::Json* rnr = config.get("residual_lm_no_rope");
    residual_no_rope = rnr && rnr->type == core::Json::Type::Bool ? rnr->b : true;
    if (!residual_no_rope) {
        err = p + ": the engine's residual LM runs without RoPE";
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
    if (find("base_lm.embed_tokens.weight") == nullptr || find("audiovae.encoder.block.0.weight") == nullptr) {
        err = p + ": pack is missing the LM or the AudioVAE tensors";
        return false;
    }
    return true;
}

const TensorInfo* Pack::find(const std::string& name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

}  // namespace basalt::models::voxcpm2
