// src/models/cosyvoice2/pack.cpp
#include "pack.hpp"

namespace basalt::models::cosyvoice2 {
namespace {

const core::Json* key(const core::Json& kv, const char* suffix) {
    return kv.get(std::string("cosyvoice2.") + suffix);
}

int64_t ki(const core::Json& kv, const char* suffix, int64_t fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? v->i64() : fallback;
}

float kf(const core::Json& kv, const char* suffix, float fallback) {
    const core::Json* v = key(kv, suffix);
    return v && v->is_number() ? (float) v->num() : fallback;
}

}  // namespace

bool Pack::open(const std::string& p, std::string& err) {
    path = p;
    if (!file.open(p, err, true) || !file.load_meta(err)) return false;
    const core::Json& meta = file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "cosyvoice2") {
        err = p + ": not a cosyvoice2 pack";
        return false;
    }
    const core::Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = p + ": meta has no gguf_kv";
        return false;
    }
    n_layers = (int) ki(*kv, "block_count", n_layers);
    hidden = (int) ki(*kv, "embedding_length", hidden);
    ff = (int) ki(*kv, "feed_forward_length", ff);
    n_heads = (int) ki(*kv, "attention.head_count", n_heads);
    n_kv = (int) ki(*kv, "attention.head_count_kv", n_kv);
    head_dim = (int) ki(*kv, "attention.key_length", head_dim);
    eps = kf(*kv, "attention.layer_norm_rms_epsilon", eps);
    rope_theta = kf(*kv, "rope.freq_base", rope_theta);
    vocab = (int) ki(*kv, "vocab_size", vocab);
    speech_vocab = (int) ki(*kv, "speech_vocab", speech_vocab);
    token_size = (int) ki(*kv, "token_size", token_size);
    sos = (int) ki(*kv, "token.sos", sos);
    task_id = (int) ki(*kv, "token.task_id", task_id);
    eos = (int) ki(*kv, "token.eos", eos);
    top_p = kf(*kv, "sampling.top_p", top_p);
    tau = kf(*kv, "sampling.tau", tau);
    top_k = (int) ki(*kv, "sampling.top_k", top_k);
    win_size = (int) ki(*kv, "sampling.win_size", win_size);
    sample_rate = (int) ki(*kv, "speech.output_sample_rate", sample_rate);
    encode_rate = (int) ki(*kv, "speech.encode_sample_rate", encode_rate);
    hop = (int) ki(*kv, "speech.hop", hop);
    flow_mel = (int) ki(*kv, "flow.mel", flow_mel);
    flow_spk = (int) ki(*kv, "flow.spk", flow_spk);
    flow_emb = (int) ki(*kv, "flow.emb", flow_emb);
    flow_enc_hidden = (int) ki(*kv, "flow.enc_hidden", flow_enc_hidden);
    flow_enc_heads = (int) ki(*kv, "flow.enc_heads", flow_enc_heads);
    flow_enc_ffn = (int) ki(*kv, "flow.enc_ffn", flow_enc_ffn);
    flow_enc_layers = (int) ki(*kv, "flow.enc_layers", flow_enc_layers);
    flow_up_layers = (int) ki(*kv, "flow.up_layers", flow_up_layers);
    flow_lookahead = (int) ki(*kv, "flow.pre_lookahead", flow_lookahead);
    flow_upsample = (int) ki(*kv, "flow.upsample", flow_upsample);
    est_chan = (int) ki(*kv, "flow.est_chan", est_chan);
    est_base = (int) ki(*kv, "flow.est_base", est_base);
    est_down = (int) ki(*kv, "flow.est_down", est_down);
    est_mid = (int) ki(*kv, "flow.est_mid", est_mid);
    est_up = (int) ki(*kv, "flow.est_up", est_up);
    est_attn = (int) ki(*kv, "flow.est_attn", est_attn);
    flow_steps = (int) ki(*kv, "flow.steps", flow_steps);
    flow_cfg = kf(*kv, "flow.cfg_rate", flow_cfg);
    sanm_dim = (int) ki(*kv, "sanm.dim", sanm_dim);
    sanm_heads = (int) ki(*kv, "sanm.heads", sanm_heads);
    sanm_hd = (int) ki(*kv, "sanm.head_dim", sanm_hd);
    sanm_layers = (int) ki(*kv, "sanm.layers", sanm_layers);
    fsq_dim = (int) ki(*kv, "sanm.fsq_dim", fsq_dim);
    fsq_levels = (int) ki(*kv, "sanm.fsq_levels", fsq_levels);
    campp_dim = (int) ki(*kv, "campp.dim", campp_dim);
    const core::Json* stops = key(*kv, "token.stop");
    if (stops && stops->is_array()) {
        stop.clear();
        for (const auto& it : stops->items) stop.push_back((int32_t) it.u64());
    }

    if (n_layers != 24 || hidden != 896 || ff != 4864 || n_heads != 14 || n_kv != 2 || head_dim != 64 ||
        vocab != 151936 || speech_vocab != 6564 || token_size != 6561 || sample_rate != 24000 ||
        encode_rate != 16000 || hop != 480 || flow_mel != 80 || flow_spk != 192 || flow_emb != 512 ||
        flow_enc_hidden != 512 || flow_enc_heads != 8 || flow_enc_ffn != 2048 || flow_enc_layers != 6 ||
        flow_up_layers != 4 || est_chan != 320 || est_base != 256 || est_down != 1 || est_mid != 12 ||
        est_up != 1 || est_attn != 4 || flow_steps != 10 || sanm_dim != 1280 || sanm_heads != 20 ||
        sanm_hd != 64 || sanm_layers != 6 || fsq_dim != 8 || fsq_levels != 3) {
        err = p + ": not the CosyVoice2 geometry the engine implements";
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
        if (info.type != "F32" && info.type != "I32") {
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
    for (const char* need : {"lm.embed_tokens.weight", "lm.speech_embedding.weight", "lm.decoder.weight",
                             "flow.input_embedding.weight", "flow.encoder_proj.weight", "hift.conv_pre.weight",
                             "sanm.rotary.cos", "sanm.rotary.sin", "bake.cfm_noise", "bake.whisper_mel",
                             "bake.matcha_mel"}) {
        if (find(need) == nullptr) {
            err = p + ": pack is missing " + need;
            return false;
        }
    }
    const core::Json* cm = meta.get("cosyvoice2");
    const core::Json* spk = cm ? cm->get("speakers") : nullptr;
    if (spk && spk->is_array()) {
        for (const auto& s : spk->items) {
            const core::Json* nm = s.get("name");
            const core::Json* ix = s.get("index");
            if (nm && nm->is_string() && ix && ix->is_number()) speakers.push_back({nm->s, (int) ix->i64()});
        }
    }
    return true;
}

const TensorInfo* Pack::find(const std::string& name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

}  // namespace basalt::models::cosyvoice2
