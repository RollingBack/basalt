// src/models/ming/pack.cpp
#include "pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::ming {
namespace {

const core::Json* key(const core::Json& kv, const char* suffix) {
    return kv.get(std::string("ming.") + suffix);
}

int64_t ki(const core::Json& kv, const char* suffix, int64_t fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? v->i64() : fallback;
}

bool parse_json_string(const core::Json& kv, const char* suffix, core::Json& out, std::string& err) {
    const core::Json* v = key(kv, suffix);
    if (!v || !v->is_string()) {
        err = std::string("missing ming.") + suffix;
        return false;
    }
    std::string why;
    if (!core::parse_json(v->s.c_str(), v->s.size(), out, why)) {
        err = std::string("ming.") + suffix + ": " + why;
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
    if (!arch || !arch->is_string() || arch->s != "ming") {
        err = p + ": not a ming pack";
        return false;
    }
    const core::Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = p + ": meta has no gguf_kv";
        return false;
    }
    if (!parse_json_string(*kv, "config", config, err)) return false;
    const core::Json* mt = config.get("model_type");
    model_type = mt && mt->is_string() ? mt->s : "dense";
    if (model_type != "dense" && model_type != "lingv3_tts") {
        err = "ming.config: unknown model_type " + model_type;
        return false;
    }
    const core::Json* llm = config.get("llm_config");
    if (!llm || !llm->is_object()) { err = "ming.config: no llm_config"; return false; }
    int head_dim_llm = 0;
    if (!jint(*llm, "num_hidden_layers", n_layers, err) || !jint(*llm, "hidden_size", hidden, err) ||
        !jint(*llm, "intermediate_size", ff, err) || !jint(*llm, "num_attention_heads", n_heads, err) ||
        !jint(*llm, "num_key_value_heads", n_kv, err) || !jint(*llm, "vocab_size", vocab, err) ||
        !jfloat(*llm, "rms_norm_eps", eps, err) || !jfloat(*llm, "rope_theta", rope_theta, err)) {
        return false;
    }
    head_dim_llm = hidden / n_heads;
    if (model_type == "lingv3_tts") {
        if (!jint(*llm, "head_dim", head_dim_llm, err) || !jint(*llm, "layer_group_size", layer_group_size, err) ||
            !jint(*llm, "kv_lora_rank", kv_lora_rank, err) || !jint(*llm, "q_lora_rank", q_lora_rank, err) ||
            !jint(*llm, "qk_rope_head_dim", qk_rope_head_dim, err) ||
            !jint(*llm, "qk_nope_head_dim", qk_nope_head_dim, err) || !jint(*llm, "v_head_dim", v_head_dim, err) ||
            !jint(*llm, "num_experts", n_experts, err) || !jint(*llm, "num_experts_per_tok", n_experts_per_tok, err) ||
            !jint(*llm, "num_shared_experts", n_shared_experts, err) ||
            !jint(*llm, "moe_intermediate_size", moe_inter, err) ||
            !jint(*llm, "moe_shared_expert_intermediate_size", moe_shared_inter, err) ||
            !jint(*llm, "first_k_dense_replace", first_k_dense_replace, err) ||
            !jint(*llm, "n_group", n_group, err) || !jint(*llm, "topk_group", topk_group, err)) return false;
        const core::Json* rs = llm->get("routed_scaling_factor");
        if (rs && rs->is_number()) routed_scale = (float) rs->num();
        const core::Json* kw = llm->get("short_conv_kernel_size");
        if (kw && kw->is_number()) short_conv_kernel = (int) kw->i64();
        const core::Json* lb = llm->get("kda_lower_bound");
        if (lb && lb->is_number()) kda_lower_bound = (float) lb->num();
        const core::Json* ri = llm->get("rope_interleave");
        rope_interleave = !(ri && ri->type == core::Json::Type::Bool && !ri->b);
        kda_heads = n_heads; kda_head_dim = head_dim;
    }
    if (head_dim_llm <= 0) { err = "ming.config: bad llm head geometry"; return false; }
    head_dim = head_dim_llm;
    const core::Json* mp = llm->get("max_position_embeddings");
    max_pos = mp && mp->is_number() ? (int) mp->i64() : 32768;

    const core::Json* at = config.get(model_type == "lingv3_tts" ? "audio_config" : "audio_tokenizer_config");
    if (!at || !at->is_object()) { err = "ming.config: no audio_tokenizer_config"; return false; }
    const core::Json* enc = at->get("enc_kwargs");
    const core::Json* dec = at->get("dec_kwargs");
    if (!enc || !enc->is_object() || !dec || !dec->is_object()) {
        err = "ming.config: no audio enc_kwargs/dec_kwargs";
        return false;
    }
    const core::Json* ebb = enc->get("backbone");
    if (!ebb || !ebb->is_object()) { err = "ming.config: no enc backbone"; return false; }
    if (!jint(*ebb, "num_hidden_layers", audio_layers, err) || !jint(*ebb, "hidden_size", audio_hidden, err) ||
        !jint(*ebb, "intermediate_size", audio_ff, err) || !jint(*ebb, "num_attention_heads", audio_heads, err) ||
        !jint(*ebb, "num_key_value_heads", audio_kv, err) || !jfloat(*ebb, "rms_norm_eps", audio_eps, err) ||
        !jfloat(*ebb, "rope_theta", audio_rope_theta, err)) {
        return false;
    }
    const core::Json* win = ebb->get("sliding_window");
    audio_window = win && win->is_number() ? (int) win->i64() : 64;
    if (audio_hidden % audio_heads != 0) { err = "ming.config: bad audio head geometry"; return false; }
    audio_head_dim = audio_hidden / audio_heads;
    if (!jint(*at, "sample_rate", sample_rate, err) || !jint(*at, "patch_size", patch_size, err) ||
        !jint(*enc, "latent_dim", latent_dim, err) || !jint(*dec, "output_dim", hop, err)) {
        return false;
    }
    n_fft = hop * 4;
    n_bins = n_fft / 2 + 1;
    spec_dim = n_fft + 2;

    const core::Json* dc = config.get(model_type == "lingv3_tts" ? "flow_config" : "ditar_config");
    const core::Json* ac = config.get("aggregator_config");
    if (!dc || !dc->is_object() || !ac || !ac->is_object()) {
        err = "ming.config: no ditar_config/aggregator_config";
        return false;
    }
    if (!jint(*dc, "depth", flow_depth, err) || !jint(*dc, "hidden_size", flow_hidden, err) ||
        !jint(*dc, "num_heads", flow_heads, err) || !jint(*ac, "depth", agg_depth, err) ||
        !jint(*ac, "hidden_size", agg_hidden, err) || !jint(*ac, "num_heads", agg_heads, err)) {
        return false;
    }
    flow_ff = flow_hidden * 4;
    agg_ff = agg_hidden * 4;
    const core::Json* mr = dc->get("mlp_ratio");
    if (mr && mr->is_number()) flow_ff = (int) ((double) flow_hidden * mr->num());
    mr = ac->get("mlp_ratio");
    if (mr && mr->is_number()) agg_ff = (int) ((double) agg_hidden * mr->num());
    flow_eps = 1e-6f;

    const core::Json* ming = meta.get("ming");
    if (ming && ming->is_object()) {
        const core::Json* has = ming->get("speaker_encoder");
        if (has && has->type == core::Json::Type::Bool) has_campplus = has->b;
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
    if (has_campplus && find("campplus.head.conv1.weight") == nullptr) has_campplus = false;
    return true;
}

const TensorInfo* Pack::find(const std::string& name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

}  // namespace basalt::models::ming
