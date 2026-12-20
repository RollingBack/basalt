// src/models/qwen3tts/pack.cpp
#include "pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::qwen3tts {
namespace {

const core::Json* key(const core::Json& kv, const char* suffix) {
    return kv.get(std::string("qwen3tts.") + suffix);
}

int64_t ki(const core::Json& kv, const char* suffix, int64_t fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? v->i64() : fallback;
}

double kf(const core::Json& kv, const char* suffix, double fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? v->num() : fallback;
}

bool parse_json_string(const core::Json& kv, const char* suffix, core::Json& out, std::string& err) {
    const core::Json* v = key(kv, suffix);
    if (!v || !v->is_string()) {
        err = std::string("missing qwen3tts.") + suffix;
        return false;
    }
    std::string why;
    if (!core::parse_json(v->s.c_str(), v->s.size(), out, why)) {
        err = std::string("qwen3tts.") + suffix + ": " + why;
        return false;
    }
    return true;
}

bool jint(const core::Json& o, const char* k, int& out, std::string& err) {
    const core::Json* v = o.get(k);
    if (!v || !v->is_number()) {
        err = std::string("config: missing ") + k;
        return false;
    }
    out = (int) v->i64();
    return true;
}

bool jfloat(const core::Json& o, const char* k, float& out, std::string& err) {
    const core::Json* v = o.get(k);
    if (!v || !v->is_number()) {
        err = std::string("config: missing ") + k;
        return false;
    }
    out = (float) v->num();
    return true;
}

}  // namespace

bool Pack::open(const std::string& p, std::string& err) {
    path = p;
    if (!file.open(p, err, true) || !file.load_meta(err)) return false;
    const core::Json& meta = file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "qwen3tts") {
        err = p + ": not a qwen3tts pack";
        return false;
    }
    const core::Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = p + ": meta has no gguf_kv";
        return false;
    }
    if (!parse_json_string(*kv, "config", config, err)) return false;
    if (!parse_json_string(*kv, "speech_tokenizer_config", speech_config, err)) return false;
    const core::Json* tc = config.get("talker_config");
    if (!tc || !tc->is_object()) {
        err = "qwen3tts.config: no talker_config";
        return false;
    }
    const core::Json* cp = tc->get("code_predictor_config");
    if (!cp || !cp->is_object()) {
        err = "qwen3tts.config: no code_predictor_config";
        return false;
    }
    auto need = [&](const core::Json& o, const char* name, int& out) { return jint(o, name, out, err); };
    if (!need(*tc, "num_hidden_layers", n_layers) || !need(*tc, "hidden_size", hidden) ||
        !need(*tc, "intermediate_size", ff) || !need(*tc, "num_attention_heads", n_heads) ||
        !need(*tc, "num_key_value_heads", n_kv) || !need(*tc, "head_dim", head_dim) ||
        !need(*tc, "text_hidden_size", text_hidden) || !need(*tc, "text_vocab_size", text_vocab) ||
        !need(*tc, "vocab_size", codec_vocab) || !need(*tc, "num_code_groups", num_groups) ||
        !need(*cp, "num_hidden_layers", cp_layers) || !need(*cp, "hidden_size", cp_hidden) ||
        !need(*cp, "intermediate_size", cp_ff) || !need(*cp, "num_attention_heads", cp_heads) ||
        !need(*cp, "num_key_value_heads", cp_kv) || !need(*cp, "head_dim", cp_head_dim) ||
        !need(*cp, "vocab_size", cp_vocab) || !jfloat(*tc, "rms_norm_eps", eps, err) ||
        !jfloat(*tc, "rope_theta", rope_theta, err)) {
        return false;
    }
    const core::Json* mp = tc->get("max_position_embeddings");
    max_pos = mp && mp->is_number() ? (int) mp->i64() : 32768;
    model_type = config.get("tts_model_type") && config.get("tts_model_type")->is_string()
                     ? config.get("tts_model_type")->s : "custom_voice";
    auto topid = [&](const char* name, int& out) {
        const core::Json* v = config.get(name);
        out = v && v->is_number() ? (int) v->i64() : 0;
    };
    topid("tts_bos_token_id", tts_bos_id);
    topid("tts_eos_token_id", tts_eos_id);
    topid("tts_pad_token_id", tts_pad_id);
    auto tcid = [&](const char* name, int& out) {
        const core::Json* v = tc->get(name);
        out = v && v->is_number() ? (int) v->i64() : 0;
    };
    tcid("codec_bos_id", codec_bos_id);
    tcid("codec_eos_token_id", codec_eos_id);
    tcid("codec_pad_id", codec_pad_id);
    tcid("codec_think_id", codec_think_id);
    tcid("codec_nothink_id", codec_nothink_id);
    tcid("codec_think_bos_id", codec_think_bos_id);
    tcid("codec_think_eos_id", codec_think_eos_id);
    sample_rate = (int) ki(*kv, "speech.output_sample_rate", 24000);
    decode_upsample_rate = (int) ki(*kv, "speech.decode_upsample_rate", 1920);
    speaker_enc_dim = (int) ki(*kv, "speech.speaker_enc_dim", 0);
    const core::Json* dec = speech_config.get("decoder_config");
    if (!dec || !dec->is_object()) {
        err = "qwen3tts.speech_tokenizer_config: no decoder_config";
        return false;
    }

    gguf = file.range("gguf");
    if (gguf.empty()) {
        err = p + ": missing gguf section";
        return false;
    }
    const core::Json* tens_json = meta.get("tensors");
    if (!tens_json || !tens_json->is_object()) {
        err = p + ": meta has no tensors";
        return false;
    }
    for (const auto& [name, t] : tens_json->members) {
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
        if (info.offset > gguf.bytes || info.bytes > gguf.bytes - info.offset) {
            err = p + ": tensor " + name + " runs past gguf";
            return false;
        }
        for (auto it = shape->items.rbegin(); it != shape->items.rend(); ++it) info.shape.push_back((int64_t) it->u64());
        by_name.emplace(name, tensors.size());
        tensors.push_back(std::move(info));
    }
    return true;
}

const TensorInfo* Pack::find(const std::string& name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

}  // namespace basalt::models::qwen3tts
