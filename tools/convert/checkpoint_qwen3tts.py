"""A Qwen3-TTS 12Hz pack (qwen3_tts: a Qwen3 dense Talker, a 5-layer code predictor and the 12Hz
speech-tokenizer decoder) straight from the Hugging Face checkpoint, for tools/convert/convert.py.

Sections:
  gguf                every tensor of the model checkpoint and of its speech_tokenizer, raw as stored (BF16 / F32),
                      in file order, each starting at a multiple of 4096
  tokenizer/*, meta   the text tokenizer from vocab.json, merges.txt and tokenizer_config.json; the metadata carries the
                      model configs and geometry

The text tokenizer of the 0.6B checkpoints has no tokenizer.json; its BPE tables are read from vocab.json and
merges.txt. Needs numpy. Build it with:
  python3 tools/convert/convert.py --checkpoint DIR --out PACK.basalt
"""
from __future__ import annotations

import json
import pathlib
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S
from model_file import TENSOR_ALIGN

ARCH = "qwen3tts"
MODEL_TYPES = ("base", "custom_voice", "voice_design")
TYPE_ID = {"F32": 0, "F16": 1, "BF16": 30}
UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def checkpoint_dir(d: pathlib.Path) -> C.Checkpoint:
    if (d / "model.safetensors").is_file():
        return C.Checkpoint(d, single=True)
    return C.Checkpoint(d)


def text_tokenizer_kv(d: pathlib.Path, n_vocab: int) -> dict:
    """The GGUF-shaped tokenizer metadata from a Qwen3-TTS text tokenizer directory (no tokenizer.json needed)."""
    vocab_path, merges_path = d / "vocab.json", d / "merges.txt"
    for p in (vocab_path, merges_path, d / "tokenizer_config.json"):
        if not p.is_file():
            raise S.ConvertError(f"{p} not found")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    rev = {int(i): t for t, i in vocab.items()}
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    added = {int(k): v for k, v in (tcfg.get("added_tokens_decoder") or {}).items()}
    for i, a in added.items():
        rev[i] = a["content"]
    if not rev or max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer: id {max(rev) if rev else '?'} is outside the vocabulary of {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
        else:
            t = rev[i]
            tokens.append(t)
            if i in added:
                a = added[i]
                special = bool(a.get("special")) or (t.startswith("<|") and t.endswith("|>"))
                types.append(CONTROL if special else USER_DEFINED)
            else:
                types.append(NORMAL)
    merges = [line.strip() for line in merges_path.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#version:")]
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if isinstance(v, str) else (int(v) if isinstance(v, int) else None)

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges,
          "tokenizer.ggml.add_bos_token": bool(tcfg.get("add_bos_token", False))}
    for name, key in (("eos", "eos_token"), ("padding", "pad_token"), ("bos", "bos_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{name}_token_id"] = int(v)
    return kv


def model_kv(ck: C.Checkpoint, st: C.Checkpoint, name: str) -> dict:
    cfg, tt, cp = ck.config, ck.config.get("talker_config") or {}, (ck.config.get("talker_config") or {}).get("code_predictor_config") or {}
    audio = st.config
    A = ARCH + "."
    scfg = cfg.get("speaker_encoder_config") if cfg.get("tts_model_type") == "base" else None
    kv = {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": C.front_matter(ck.dir / "README.md").get("license", "apache-2.0"),
        A + "block_count": int(tt["num_hidden_layers"]),
        A + "embedding_length": int(tt["hidden_size"]),
        A + "feed_forward_length": int(tt["intermediate_size"]),
        A + "attention.head_count": int(tt["num_attention_heads"]),
        A + "attention.head_count_kv": int(tt["num_key_value_heads"]),
        A + "attention.key_length": int(tt["head_dim"]),
        A + "attention.value_length": int(tt["head_dim"]),
        A + "attention.layer_norm_rms_epsilon": C.f32(tt["rms_norm_eps"]),
        A + "context_length": int(tt.get("max_position_embeddings", 32768)),
        A + "rope.freq_base": C.f32(tt.get("rope_theta", 1000000.0)),
        A + "rope.dimension_sections": [int(x) for x in (tt.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20])],
        A + "rope.mrope_interleaved": bool((tt.get("rope_scaling") or {}).get("interleaved", True)),
        A + "expert_count": 0,
        A + "text.hidden_size": int(tt["text_hidden_size"]),
        A + "text.vocab_size": int(tt["text_vocab_size"]),
        A + "codec.vocab_size": int(tt["vocab_size"]),
        A + "codec.num_groups": int(tt["num_code_groups"]),
        A + "code_predictor.block_count": int(cp["num_hidden_layers"]),
        A + "code_predictor.embedding_length": int(cp["hidden_size"]),
        A + "code_predictor.feed_forward_length": int(cp["intermediate_size"]),
        A + "code_predictor.attention.head_count": int(cp["num_attention_heads"]),
        A + "code_predictor.attention.head_count_kv": int(cp["num_key_value_heads"]),
        A + "code_predictor.attention.key_length": int(cp["head_dim"]),
        A + "code_predictor.vocab_size": int(cp["vocab_size"]),
        A + "speech.output_sample_rate": int(audio.get("output_sample_rate", 24000)),
        A + "speech.decode_upsample_rate": int(audio.get("decode_upsample_rate", 1920)),
        A + "speech.speaker_enc_dim": int((scfg or {}).get("enc_dim", 0)),
        A + "speech.speaker_sample_rate": int((scfg or {}).get("sample_rate", 24000)),
        A + "config": compact(cfg),
        A + "speech_tokenizer_config": compact(audio),
    }
    gen = ck.dir / "generation_config.json"
    if gen.is_file():
        g = json.loads(gen.read_text(encoding="utf-8"))
        for key, name_ in (("top_k", "top_k"), ("top_p", "top_p"), ("temperature", "temp")):
            if key in g:
                v = g[key]
                kv["general.sampling." + name_] = C.f32(v) if isinstance(v, float) else int(v)
        kv[A + "generation_config"] = compact(g)
        kv[A + "max_new_tokens"] = int(g.get("max_new_tokens", 4096))
    kv.update(text_tokenizer_kv(ck.dir, int(tt["text_vocab_size"])))
    return kv


def check_model(ck: C.Checkpoint):
    cfg = ck.config
    if cfg.get("model_type") != "qwen3_tts" or cfg.get("architectures") != ["Qwen3TTSForConditionalGeneration"]:
        raise S.ConvertError(f"config.json: model_type {cfg.get('model_type')!r} / architectures {cfg.get('architectures')!r}; "
                             "expected Qwen3TTSForConditionalGeneration")
    if cfg.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz":
        raise S.ConvertError(f"config.json: tokenizer_type {cfg.get('tokenizer_type')!r}, expected qwen3_tts_tokenizer_12hz")
    if cfg.get("tts_model_type") not in MODEL_TYPES:
        raise S.ConvertError(f"config.json: tts_model_type {cfg.get('tts_model_type')!r}, expected one of {MODEL_TYPES}")
    tt, cp = cfg.get("talker_config") or {}, (cfg.get("talker_config") or {}).get("code_predictor_config") or {}
    if tt.get("model_type") != "qwen3_tts_talker" or tt.get("hidden_act") != "silu" or tt.get("attention_bias", False):
        raise S.ConvertError("config.json: the Talker is not a plain Qwen3 TTS talker")
    if cp.get("model_type") != "qwen3_tts_talker_code_predictor":
        raise S.ConvertError("config.json: the code predictor is not qwen3_tts_talker_code_predictor")
    t = tt
    H, NH, NKV, HD = int(t["hidden_size"]), int(t["num_attention_heads"]), int(t["num_key_value_heads"]), int(t["head_dim"])
    I, NL = int(t["intermediate_size"]), int(t["num_hidden_layers"])
    TH, TV, CV = int(t["text_hidden_size"]), int(t["text_vocab_size"]), int(t["vocab_size"])
    G = int(t["num_code_groups"])
    cP, cH, cNH, cNKV, cHD, cNL, cV = (int(cp[k]) for k in ("intermediate_size", "hidden_size", "num_attention_heads",
                                                            "num_key_value_heads", "head_dim", "num_hidden_layers", "vocab_size"))

    def need(name, shape):
        ck.need(name, "BF16", list(shape))

    need("talker.model.text_embedding.weight", (TV, TH))
    need("talker.model.codec_embedding.weight", (CV, H))
    need("talker.model.norm.weight", (H,))
    need("talker.text_projection.linear_fc1.weight", (TH, TH))
    need("talker.text_projection.linear_fc1.bias", (TH,))
    need("talker.text_projection.linear_fc2.weight", (H, TH))
    need("talker.text_projection.linear_fc2.bias", (H,))
    need("talker.codec_head.weight", (CV, H))
    for l in range(NL):
        p = f"talker.model.layers.{l}."
        for k in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            need(p + k, (H,))
        need(p + "self_attn.q_proj.weight", (NH * HD, H))
        need(p + "self_attn.k_proj.weight", (NKV * HD, H))
        need(p + "self_attn.v_proj.weight", (NKV * HD, H))
        need(p + "self_attn.o_proj.weight", (H, NH * HD))
        need(p + "self_attn.q_norm.weight", (HD,))
        need(p + "self_attn.k_norm.weight", (HD,))
        need(p + "mlp.gate_proj.weight", (I, H))
        need(p + "mlp.up_proj.weight", (I, H))
        need(p + "mlp.down_proj.weight", (H, I))
    for l in range(cNL):
        p = f"talker.code_predictor.model.layers.{l}."
        for k in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            need(p + k, (cH,))
        need(p + "self_attn.q_proj.weight", (cNH * cHD, cH))
        need(p + "self_attn.k_proj.weight", (cNKV * cHD, cH))
        need(p + "self_attn.v_proj.weight", (cNKV * cHD, cH))
        need(p + "self_attn.o_proj.weight", (cH, cNH * cHD))
        need(p + "self_attn.q_norm.weight", (cHD,))
        need(p + "self_attn.k_norm.weight", (cHD,))
        need(p + "mlp.gate_proj.weight", (cP, cH))
        need(p + "mlp.up_proj.weight", (cP, cH))
        need(p + "mlp.down_proj.weight", (cH, cP))
    need("talker.code_predictor.model.norm.weight", (cH,))
    for i in range(G - 1):
        need(f"talker.code_predictor.model.codec_embedding.{i}.weight", (cV, H))
        need(f"talker.code_predictor.lm_head.{i}.weight", (cV, cH))
    if H != cH:
        need("talker.code_predictor.small_to_mtp_projection.weight", (cH, H))
        need("talker.code_predictor.small_to_mtp_projection.bias", (cH,))
    if cfg.get("tts_model_type") == "base":
        scfg = cfg.get("speaker_encoder_config") or {}
        if int(scfg.get("enc_dim", 0)) <= 0:
            raise S.ConvertError("config.json: base model has no speaker_encoder_config")
    known_prefixes = ("talker.", "speaker_encoder.")
    unknown = [k for k in ck.order if not k.startswith(known_prefixes)]
    if unknown:
        raise S.ConvertError("model checkpoint tensors with no counterpart: " + ", ".join(unknown[:8]))


def check_tokenizer(st: C.Checkpoint):
    if st.config.get("model_type") != "qwen3_tts_tokenizer_12hz":
        raise S.ConvertError(f"speech_tokenizer/config.json: model_type {st.config.get('model_type')!r}")
    if "decoder_config" not in st.config:
        raise S.ConvertError("speech_tokenizer/config.json: missing decoder_config")
    unknown = [k for k in st.order if not k.startswith(("decoder.", "encoder."))]
    if unknown:
        raise S.ConvertError("speech tokenizer tensors with no counterpart: " + ", ".join(unknown[:8]))
    if not any(k.startswith("decoder.") for k in st.order):
        raise S.ConvertError("speech tokenizer checkpoint has no decoder tensors")


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    d = pathlib.Path(a.checkpoint)
    st_dir = d / "speech_tokenizer"
    try:
        ck = checkpoint_dir(d)
        st = checkpoint_dir(st_dir)
        check_model(ck)
        check_tokenizer(st)
        cfg = ck.config
        name = getattr(a, "name", None) or f"{cfg.get('tts_model_type', 'qwen3_tts')} {cfg.get('tts_model_size', '0b6')}"
        kv = model_kv(ck, st, name)
        lk = C.front_matter(d / "README.md").get("license", "apache-2.0")
    except (S.ConvertError, OSError, ValueError, KeyError) as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            import tokenizer
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names = [], []
            tens = {}
            sources = []
            for c, fmt in ((ck, "the model checkpoint"), (st, "its speech_tokenizer")):
                for shard in c.shards:
                    sources.append({"path": shard.name, "size": shard.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(shard)})
                for n in c.order:
                    p, off, dt, shape, nb = c.t[n]
                    if dt not in TYPE_ID:
                        raise S.ConvertError(f"{n}: unsupported dtype {dt}")
                    if nb != int(np.prod(shape)) * {"F32": 4, "F16": 2, "BF16": 2}[dt]:
                        raise S.ConvertError(f"{n}: byte length does not match shape")
                    parts.append((str(p), off, nb))
                    names.append(n)
                    tens[n] = {"type": dt, "type_id": TYPE_ID[dt], "shape": [int(x) for x in reversed(shape)],
                               "bytes": nb, "source": fmt}
            for f in ("config.json", "generation_config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                      "tokenizer.json"):
                q = d / f
                if q.is_file():
                    sources.append({"path": q.name, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})
            for f in ("config.json", "model.safetensors"):
                q = st_dir / f
                if q.is_file():
                    sources.append({"path": "speech_tokenizer/" + f, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for n, off in zip(names, offs):
                tens[n]["offset"] = off
            extra = {
                "qwen3tts": {
                    "model_type": cfg.get("tts_model_type"),
                    "model_size": cfg.get("tts_model_size"),
                    "speaker_encoder": cfg.get("tts_model_type") == "base",
                    "speech_tokenizer": {"tensors": len(st.order), "sample_rate": int(st.config.get("output_sample_rate", 24000))},
                    "source": "model.safetensors and speech_tokenizer/model.safetensors raw as stored (BF16/F32)",
                },
            }
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache License 2.0" if lk.lower() == "apache-2.0" else lk},
                **extra,
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
