"""A VoxCPM2 pack (voxcpm2: a MiniCPM4 text LM, a residual acoustic LM, a local feature encoder, a local flow DiT and
the 48 kHz AudioVAE codec) straight from the released PyTorch checkpoint, for tools/convert/convert.py.

Sections:
  gguf                every tensor of model.safetensors (BF16, as released) and of audiovae.safetensors (F32), each
                      starting at a multiple of 4096. The VAE's weight_norm g/v pairs and its `fc_logvar` are dropped:
                      each convolution carries the folded weight next to them, which is checked against g and v here,
                      and encoding returns `fc_mu` (the codec is deterministic).
  tokenizer/*, meta   the text tokenizer (tokenizer.json: SentencePiece-style BPE, byte fallback, U+2581 word markers)
                      plus the metadata: the model config, the geometry, the token ids and the multi-character Chinese
                      split table the reference applies before embedding.

The checkpoint DIR is the release directory (config.json, model.safetensors, audiovae.safetensors, tokenizer.json).
Needs numpy. Build it with:
  python3 tools/convert/convert.py --checkpoint DIR --out voxcpm2.basalt
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S
from model_file import TENSOR_ALIGN

ARCH = "voxcpm2"
TYPE_ID = {"F32": 0, "F16": 1, "BF16": 30}
BYTE = 6          # tokenizer.ggml.token_type: a <0xNN> byte-fallback entry
VAE_PREFIX = "audiovae."
DILATIONS = (1, 3, 9)     # every residual unit of the codec, in order


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def safetensors_items(path: pathlib.Path) -> dict:
    """name -> (path, absolute offset, dtype, shape, bytes) for one file, in file order."""
    head, base = S.read_safetensors_header(path)
    items = sorted(((k, v) for k, v in head.items() if k != "__metadata__"),
                   key=lambda kv: kv[1]["data_offsets"][0])
    return {k: (path, base + a["data_offsets"][0], a["dtype"], list(a["shape"]),
                a["data_offsets"][1] - a["data_offsets"][0]) for k, a in items}


def detect(d: pathlib.Path) -> bool:
    """True when d is a VoxCPM2 release directory."""
    cfg = d / "config.json"
    if not (cfg.is_file() and (d / "model.safetensors").is_file() and (d / "audiovae.safetensors").is_file()):
        return False
    try:
        return json.loads(cfg.read_text(encoding="utf-8")).get("architecture") == ARCH
    except (json.JSONDecodeError, OSError):
        return False


def expected_model(cfg: dict) -> dict:
    """Every tensor model.safetensors must hold, with its shape, from the config's geometry. The four MiniCPM4 stacks
    share the layout: hidden / ffn / heads / kv-channels per stack, two KV heads everywhere (the encoder's and the DiT's
    configs are copies of the LM's with only the widths replaced), and no attention or MLP bias."""
    lm, enc, dit = cfg["lm_config"], cfg["encoder_config"], cfg["dit_config"]
    kv_heads, kv_dim = lm["num_key_value_heads"], lm["kv_channels"]
    out: dict[str, list] = {}

    def attn_mlp(prefix, h, nh, nkv, kvc, ff, layers):
        out[f"{prefix}.norm.weight"] = [h]
        for i in range(layers):
            p = f"{prefix}.layers.{i}"
            out[f"{p}.input_layernorm.weight"] = [h]
            out[f"{p}.post_attention_layernorm.weight"] = [h]
            out[f"{p}.self_attn.q_proj.weight"] = [nh * kvc, h]
            out[f"{p}.self_attn.k_proj.weight"] = [nkv * kvc, h]
            out[f"{p}.self_attn.v_proj.weight"] = [nkv * kvc, h]
            out[f"{p}.self_attn.o_proj.weight"] = [h, nh * kvc]
            out[f"{p}.mlp.gate_proj.weight"] = [ff, h]
            out[f"{p}.mlp.up_proj.weight"] = [ff, h]
            out[f"{p}.mlp.down_proj.weight"] = [h, ff]

    H, FF = lm["hidden_size"], lm["intermediate_size"]
    out["base_lm.embed_tokens.weight"] = [lm["vocab_size"], H]
    attn_mlp("base_lm", H, lm["num_attention_heads"], kv_heads, kv_dim, FF, lm["num_hidden_layers"])
    attn_mlp("residual_lm", H, lm["num_attention_heads"], kv_heads, kv_dim, FF, cfg["residual_lm_num_layers"])

    EH, EFF = enc["hidden_dim"], enc["ffn_dim"]
    out["feat_encoder.special_token"] = [1, 1, 1, EH]
    out["feat_encoder.in_proj.weight"] = [EH, cfg["feat_dim"]]
    out["feat_encoder.in_proj.bias"] = [EH]
    attn_mlp("feat_encoder.encoder", EH, enc["num_heads"], kv_heads, enc["kv_channels"], EFF, enc["num_layers"])
    out["enc_to_lm_proj.weight"] = [H, EH]
    out["enc_to_lm_proj.bias"] = [H]

    DH, DFF = dit["hidden_dim"], dit["ffn_dim"]
    est = "feat_decoder.estimator"
    for proj in ("in_proj", "cond_proj"):
        out[f"{est}.{proj}.weight"] = [DH, cfg["feat_dim"]]
        out[f"{est}.{proj}.bias"] = [DH]
    out[f"{est}.out_proj.weight"] = [cfg["feat_dim"], DH]
    out[f"{est}.out_proj.bias"] = [cfg["feat_dim"]]
    for which in ("time_mlp", "delta_time_mlp"):   # SinusoidalPosEmb -> Linear/SiLU/Linear, summed
        out[f"{est}.{which}.linear_1.weight"] = [DH, DH]
        out[f"{est}.{which}.linear_1.bias"] = [DH]
        out[f"{est}.{which}.linear_2.weight"] = [DH, DH]
        out[f"{est}.{which}.linear_2.bias"] = [DH]
    attn_mlp(f"{est}.decoder", DH, dit["num_heads"], kv_heads, dit["kv_channels"], DFF, dit["num_layers"])
    for proj in ("lm_to_dit_proj", "res_to_dit_proj"):
        out[f"{proj}.weight"] = [DH, H]
        out[f"{proj}.bias"] = [DH]
    out["fusion_concat_proj.weight"] = [H, 2 * H]
    out["fusion_concat_proj.bias"] = [H]

    QL, QS = cfg["scalar_quantization_latent_dim"], cfg["scalar_quantization_scale"]
    out["fsq_layer.in_proj.weight"] = [QL, H]
    out["fsq_layer.in_proj.bias"] = [QL]
    out["fsq_layer.out_proj.weight"] = [H, QL]
    out["fsq_layer.out_proj.bias"] = [H]
    out["stop_proj.weight"] = [H, H]
    out["stop_proj.bias"] = [H]
    out["stop_head.weight"] = [2, H]
    # the engine's kernels take these widths directly; anything else needs new kernels, not a quiet conversion
    if not (cfg["patch_size"] == 4 and cfg["feat_dim"] == 64 and QS == 9 and QL == 512 and EH == DH == 1024
            and kv_dim == dit["kv_channels"] == enc["kv_channels"] == 128 and kv_heads == 2):
        raise S.ConvertError("config.json: a geometry the engine's kernels do not implement")
    return out


def expected_vae(cfg: dict) -> dict:
    """The AudioVAE's tensors, named as the checkpoint names them, from the config's dims and rates. A Conv1d weight is
    [out, in / groups, k] and a ConvTranspose1d weight [in, out / groups, k]; the depthwise layout is the config's.
    The SR-conditioned scale/bias embeddings sit at each decoder block's input channels."""
    cfg.setdefault("depthwise", True)
    cfg.setdefault("use_noise_block", False)
    lat = cfg["latent_dim"]
    # the reference builds the decoder from these pydantic defaults when the config omits the keys; reject a release
    # that sets them differently rather than converting a codec the engine does not implement
    if cfg.get("depthwise", True) is not True or cfg.get("use_noise_block", False) or \
            cfg.get("cond_type", "scale_bias") != "scale_bias" or cfg.get("cond_out_layer", False):
        raise S.ConvertError("audio_vae_config: a codec variant the engine does not implement")
    shapes: dict[str, list] = {}

    def conv1d(prefix, cin, cout, k, groups=1, bias=True):
        shapes[f"{prefix}.weight"] = [cout, cin // groups, k]
        if bias:
            shapes[f"{prefix}.bias"] = [cout]

    def conv1d_t(prefix, cin, cout, k, groups=1):
        shapes[f"{prefix}.weight"] = [cin, cout // groups, k]
        shapes[f"{prefix}.bias"] = [cout]

    def snake(prefix, dim):
        shapes[f"{prefix}.alpha"] = [1, dim, 1]

    # encoder: one conv to encoder_dim, then a block per rate that doubles the channels and strides
    d = cfg["encoder_dim"]
    conv1d("encoder.block.0", 1, d, 7)
    for i, s in enumerate(cfg["encoder_rates"]):
        d *= 2
        base = f"encoder.block.{i + 1}.block"
        for j, dil in enumerate(DILATIONS):
            snake(f"{base}.{j}.block.0", d // 2)
            conv1d(f"{base}.{j}.block.1", d // 2, d // 2, 7, d // 2 if cfg["depthwise"] else 1)
            snake(f"{base}.{j}.block.2", d // 2)
            conv1d(f"{base}.{j}.block.3", d // 2, d // 2, 1)
        snake(f"{base}.3", d // 2)
        conv1d(f"{base}.4", d // 2, d, 2 * s)
    conv1d("encoder.fc_mu", d, lat, 3)      # fc_logvar is dropped: the codec encodes with fc_mu only

    # decoder: latent to decoder_dim, a block per rate upsampling and halving, then the waveform
    c, rates = cfg["decoder_dim"], cfg["decoder_rates"]
    at = 0
    if cfg["depthwise"]:
        conv1d(f"decoder.model.{at}", lat, lat, 7, lat)
        at += 1
        conv1d(f"decoder.model.{at}", lat, c, 1)
        at += 1
    else:
        conv1d(f"decoder.model.{at}", lat, c, 7)
        at += 1
    buckets = len(cfg["sr_bin_boundaries"]) + 1
    for i, s in enumerate(rates):
        cin, cout = c // 2 ** i, c // 2 ** (i + 1)
        base = f"decoder.model.{at + i}"
        snake(f"{base}.block.0", cin)
        conv1d_t(f"{base}.block.1", cin, cout, 2 * s)
        for j in range(3):
            snake(f"{base}.block.{2 + j}.block.0", cout)
            conv1d(f"{base}.block.{2 + j}.block.1", cout, cout, 7, cout if cfg["depthwise"] else 1)
            snake(f"{base}.block.{2 + j}.block.2", cout)
            conv1d(f"{base}.block.{2 + j}.block.3", cout, cout, 1)
        shapes[f"decoder.sr_cond_model.{at + i}.scale_embed.weight"] = [buckets, cin]
        shapes[f"decoder.sr_cond_model.{at + i}.bias_embed.weight"] = [buckets, cin]
    snake(f"decoder.model.{at + len(rates)}", c // 2 ** len(rates))
    conv1d(f"decoder.model.{at + len(rates) + 1}", c // 2 ** len(rates), 1, 7)
    return shapes


def check_vae(tensors: dict, cfg: dict, die) -> int:
    """The released names, shapes and dtypes, and each weight_norm fold the engine reads instead of g and v."""
    shapes = expected_vae(cfg)
    keep = [k for k in tensors if not k.endswith((".weight_g", ".weight_v")) and not k.startswith("encoder.fc_logvar")]
    missing = sorted(set(shapes) - set(keep))
    extra = sorted(set(keep) - set(shapes))
    if missing or extra:
        die(f"audiovae.safetensors: mismatch (missing {missing[:6]}, unexpected {extra[:6]})")
    for name in keep:
        p, off, dt, shape, nb = tensors[name]
        if list(shape) != shapes[name]:
            die(f"audiovae.safetensors: {name} is {shape}, expected {shapes[name]}")
        if dt != "F32":
            die(f"audiovae.safetensors: {name} is {dt}, expected F32")
        if nb != int(np.prod(shape)) * 4:
            die(f"audiovae.safetensors: {name}: byte length does not match its shape")
    for name in keep:
        base = name[: -len(".weight")]
        g, v = tensors.get(base + ".weight_g"), tensors.get(base + ".weight_v")
        if g is None:
            continue
        if v is None or g[3] != [shapes[name][0], 1, 1] or v[3] != shapes[name]:
            die(f"audiovae.safetensors: {base} has an unusable weight_norm pair")
        read = lambda t: np.fromfile(t[0], dtype="<f4", count=int(np.prod(t[3])), offset=t[1]).reshape(t[3])  # noqa: E731
        gv, vv, wv = read(g), read(v), read(tensors[name])
        err = float(np.abs(gv * vv / np.linalg.norm(vv, axis=(1, 2), keepdims=True) - wv).max())
        if err > 1e-5:
            die(f"audiovae.safetensors: {name} is not weight_g * weight_v / |weight_v| (max {err:g}); the engine "
                "reads the folded weight and nothing else")
    return len(keep)


def byte_spelling():
    """GPT-2's byte alphabet: a printable byte stands for itself, the others for U+0100 upward in byte order."""
    out, nxt = {}, 256
    for b in range(256):
        plain = 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255
        out[b] = chr(b) if plain else chr(nxt)
        if not plain:
            nxt += 1
    return out


def tokenizer_kv(d: pathlib.Path, n_vocab: int) -> dict:
    """The checkpoint's SentencePiece-style BPE (normalizer: prepend U+2581 and map space to it, byte fallback) as the
    engine's BPE tables, the way the gemma4 converter writes them: a token's bytes are its text with U+2581 as a space,
    spelled in GPT-2's byte alphabet; a byte-fallback token keeps its `<0xNN>` text. tokenizer.json carries no
    pre-tokenizer (the release loads it with the Llama class, which splits with the Llama regex), so the engine runs the
    `voxcpm2` pre-tokenizer."""
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE" or not model.get("byte_fallback"):
        raise S.ConvertError("tokenizer.json: not a BPE model with byte fallback")
    if tj.get("pre_tokenizer"):
        raise S.ConvertError("tokenizer.json: an explicit pre-tokenizer; the engine assumes the Llama split")
    norm = tj.get("normalizer") or {}
    kids = norm.get("normalizers", []) if norm.get("type") == "Sequence" else []
    if [k.get("prepend") for k in kids if k.get("type") == "Prepend"] != ["\u2581"] or \
            [(k.get("pattern", {}).get("String"), k.get("content")) for k in kids
             if k.get("type") == "Replace"] != [(" ", "\u2581")]:
        raise S.ConvertError("tokenizer.json: the normalizer is not prepend-U+2581 plus space -> U+2581")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    spell = byte_spelling()
    tokens, types, raw_of, seen = [], [], {}, {}
    for i in range(n_vocab):
        if i in added:
            tokens.append(added[i]["content"])
            types.append(C.CONTROL if added[i].get("special") else C.USER_DEFINED)
            continue
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
            continue
        t = rev[i]
        m = re.fullmatch(r"<0x([0-9A-F]{2})>", t)
        raw = bytes([int(m.group(1), 16)]) if m else t.replace("\u2581", " ").encode("utf-8")
        s = "".join(spell[b] for b in raw)
        if not m:
            if s in seen:
                # the SPM vocab carries both "▁" (which spells as a space) and a bare " ", the latter unreachable for
                # encoding: no merge references it and no normalized character is a literal space. Park it as UNUSED.
                if t != " ":
                    raise S.ConvertError(f"tokenizer.json: tokens {seen[s]} and {i} have the same bytes")
                tokens.append(f"[PAD{i}]")
                types.append(C.UNUSED)
                continue
            seen[s] = i
        raw_of[t] = s
        tokens.append(t if m else s)       # a byte-fallback token keeps its <0xNN> text (its byte spells a character's)
        types.append(BYTE if m else C.NORMAL)
    merges = []
    for mg in model["merges"]:
        a, _, b = (mg if isinstance(mg, str) else " ".join(mg)).partition(" ")
        if a not in raw_of or b not in raw_of or (a + b) not in raw_of:
            raise S.ConvertError(f"tokenizer.json: merge {a!r} {b!r} outside the vocabulary")
        merges.append(raw_of[a] + " " + raw_of[b])
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v)

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": ARCH, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges,
          "tokenizer.ggml.add_bos_token": False}   # the speech path tokenizes pieces, never adds special tokens
    for k, key in (("eos", "eos_token"), ("bos", "bos_token"), ("padding", "pad_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    if tcfg.get("chat_template"):
        kv["tokenizer.chat_template"] = tcfg["chat_template"]
    return kv


def cjk_split_json(d: pathlib.Path) -> str:
    """The mask `voxcpm.model.utils.mask_multichar_chinese_tokens` applies (what the goldens were dumped with): a piece
    with its U+2581 markers stripped is split when the bare form is a multi-character vocab token of pure
    CJK Unified Ideographs; the characters' ids are the bare entry, else the U+2581-marked entry, else <unk>. As
    [[piece id, [character ids]], ...] in id order 鈥?every vocab token whose stripped form is such a token."""
    vocab = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    unk = vocab.get("<unk>", 0)
    multichar = {k for k in vocab
                 if len(k) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in k)}
    table = []
    for token, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        clean = token.replace("\u2581", "")
        if clean not in multichar:
            continue
        table.append([tid, [vocab.get(c, vocab.get("\u2581" + c, unk)) for c in clean]])
    return compact(table)


def model_kv(cfg: dict, d: pathlib.Path, name: str, license_: str) -> dict:
    A = ARCH + "."
    lm, enc, dit, vae = cfg["lm_config"], cfg["encoder_config"], cfg["dit_config"], cfg["audio_vae_config"]
    return {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": license_,
        A + "block_count": lm["num_hidden_layers"],
        A + "embedding_length": lm["hidden_size"],
        A + "feed_forward_length": lm["intermediate_size"],
        A + "attention.head_count": lm["num_attention_heads"],
        A + "attention.head_count_kv": lm["num_key_value_heads"],
        A + "attention.key_length": lm["kv_channels"],
        A + "attention.value_length": lm["kv_channels"],
        A + "attention.layer_norm_rms_epsilon": C.f32(lm["rms_norm_eps"]),
        A + "context_length": lm["max_position_embeddings"],
        A + "rope.freq_base": C.f32(float(lm["rope_theta"])),
        A + "vocab_size": lm["vocab_size"],
        A + "residual_block_count": cfg["residual_lm_num_layers"],
        A + "encoder_block_count": enc["num_layers"],
        A + "encoder_embedding_length": enc["hidden_dim"],
        A + "encoder_feed_forward_length": enc["ffn_dim"],
        A + "encoder_head_count": enc["num_heads"],
        A + "dit_block_count": dit["num_layers"],
        A + "dit_embedding_length": dit["hidden_dim"],
        A + "dit_feed_forward_length": dit["ffn_dim"],
        A + "dit_head_count": dit["num_heads"],
        A + "fsq_latent_dim": cfg["scalar_quantization_latent_dim"],
        A + "fsq_scale": cfg["scalar_quantization_scale"],
        A + "latent_dim": cfg["feat_dim"],
        A + "patch_size": cfg["patch_size"],
        A + "max_length": cfg["max_length"],
        A + "speech.output_sample_rate": vae["out_sample_rate"],
        A + "speech.encode_sample_rate": vae["sample_rate"],
        A + "speech.encode_hop": math.prod(vae["encoder_rates"]),
        A + "speech.decode_hop": math.prod(vae["decoder_rates"]),
        A + "token.audio_start": 101,
        A + "token.audio_end": 102,
        A + "token.ref_audio_start": 103,
        A + "token.ref_audio_end": 104,
        A + "config": compact(cfg),               # the RoPE factors and the codec layout live here
        A + "cjk_split": cjk_split_json(d),
    }


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    d = pathlib.Path(a.checkpoint)
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        model_tensors = safetensors_items(d / "model.safetensors")
        if cfg.get("architecture") != ARCH:
            raise S.ConvertError(f"config.json: architecture {cfg.get('architecture')!r}, expected {ARCH!r}")
        if cfg.get("dtype") != "bfloat16":
            raise S.ConvertError(f"config.json: dtype {cfg.get('dtype')!r}, expected bfloat16")
        if not cfg.get("residual_lm_no_rope"):
            raise S.ConvertError("config.json: the residual LM is expected to run without RoPE")
        if cfg.get("enable_dit"):
            raise S.ConvertError("config.json: enable_dit marks a LoRA layout, which is not converted")
        lm = cfg["lm_config"]
        if lm.get("use_mup"):
            raise S.ConvertError("config.json: use_mup rescales the embeddings; the engine assumes it off")
        scale = lm["rope_scaling"]
        if scale.get("type") != "longrope" or scale["long_factor"] != scale["short_factor"]:
            raise S.ConvertError("config.json: the engine keeps one RoPE factor table")
        if lm["max_position_embeddings"] != scale["original_max_position_embeddings"]:
            raise S.ConvertError("config.json: a context longer than the RoPE original, which enables the scaling factor")
        if len(scale["short_factor"]) * 2 != lm["kv_channels"]:
            raise S.ConvertError("config.json: the RoPE factor count is not head_dim / 2")
        want = expected_model(cfg)
        missing = sorted(set(want) - set(model_tensors))
        extra = sorted(set(model_tensors) - set(want))
        if missing or extra:
            raise S.ConvertError(f"model.safetensors: mismatch (missing {missing[:6]}, unexpected {extra[:6]})")
        for name, shape in want.items():
            p, off, dt, got, nb = model_tensors[name]
            if got != shape:
                raise S.ConvertError(f"model.safetensors: {name} is {got}, expected {shape}")
            if dt != "BF16":
                raise S.ConvertError(f"model.safetensors: {name} is {dt}, expected BF16")
        vae_tensors = safetensors_items(d / "audiovae.safetensors")
        kv = tokenizer_kv(d, lm["vocab_size"])
        lic = C.front_matter(d / "README.md").get("license", "apache-2.0")
        kv.update(model_kv(cfg, d, getattr(a, "name", None) or "VoxCPM2", lic))
    except (S.ConvertError, OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        die(str(e))
    vae_count = check_vae(vae_tensors, cfg["audio_vae_config"], die)

    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            import tokenizer
            tokenizer.extract_metadata(kv, tmp)
            print("writing sections:", flush=True)
            for p in sorted(q for q in (tmp / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names_out, sources = [], [], []
            tens: dict[str, dict] = {}
            for f in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
                      "special_tokens_map.json", "audiovae.safetensors"):
                q = d / f
                if q.is_file():
                    sources.append({"path": f, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})

            def add_tensor(name, src, off, dt, shape, nb, source_label):
                if nb != int(np.prod(shape)) * {"F32": 4, "F16": 2, "BF16": 2}[dt]:
                    raise S.ConvertError(f"{name}: byte length does not match shape")
                if dt not in TYPE_ID:
                    raise S.ConvertError(f"{name}: unsupported dtype {dt}")
                parts.append((str(src), off, nb))
                names_out.append(name)
                tens[name] = {"type": dt, "type_id": TYPE_ID[dt], "shape": [int(x) for x in reversed(shape)],
                              "bytes": nb, "source": source_label}

            for name, (p, off, dt, shape, nb) in model_tensors.items():   # the LM stacks in file order (BF16, as released)
                add_tensor(name, p, off, dt, shape, nb, "model.safetensors")
            for name, (p, off, dt, shape, nb) in vae_tensors.items():
                if name.endswith((".weight_g", ".weight_v")) or name.startswith("encoder.fc_logvar"):
                    continue
                add_tensor(VAE_PREFIX + name, p, off, dt, shape, nb, "audiovae.safetensors")
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for n, off in zip(names_out, offs):
                tens[n]["offset"] = off
            meta = {
                "format": "basalt", "version": 2, "name": kv["general.name"], "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache License 2.0" if lic.lower() == "apache-2.0" else lic},
                "voxcpm2": {
                    "sample_rate": cfg["audio_vae_config"]["out_sample_rate"],
                    "latent_dim": cfg["feat_dim"],
                    "patch_size": cfg["patch_size"],
                    "audiovae_tensors": vae_count,
                    "source": ("model.safetensors: BF16 as released; audiovae.safetensors: F32 with each stored conv "
                               "weight checked against its weight_norm pair, which is then dropped"),
                },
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
