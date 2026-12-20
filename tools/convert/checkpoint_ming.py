"""A Ming-3.0-tts-0.5B pack (ming: a Qwen2-0.5B backbone, a flow-matching DiT head, the CAM++ speaker
encoder and the AudioVAE 44.1 kHz decoder) straight from the Hugging Face checkpoint, for tools/convert/convert.py.

Sections:
  gguf                every tensor of model.safetensors raw as stored (BF16 / F32), followed by the CAM++ speaker
                      encoder weights from campplus.onnx as F32, each tensor starting at a multiple of 4096
  tokenizer/*, meta   the text tokenizer from tokenizer.json / tokenizer_config.json; the metadata carries the model
                      config and geometry

Needs numpy, and onnx when campplus.onnx is present. Build it with:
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

ARCH = "ming"
TYPE_ID = {"F32": 0, "F16": 1, "BF16": 30}
UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class MingCheckpoint:
    """The model.safetensors or numbered Hugging Face shards: name -> (path, offset, dtype, shape, bytes)."""

    def __init__(self, d: pathlib.Path):
        self.dir = d
        cfg = d / "config.json"
        if not cfg.is_file():
            raise S.ConvertError(f"{cfg} not found")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        single = d / "model.safetensors"
        if single.is_file():
            self.shards = [single]
        else:
            import re
            self.shards = sorted(p for p in d.glob("model-*.safetensors")
                                 if re.fullmatch(r"model-\d+-of-\d+\.safetensors", p.name))
        if not self.shards:
            raise S.ConvertError(f"{self.dir}: no model.safetensors or model-NNNNN-of-NNNNN.safetensors shards")
        self.t, self.order = {}, []
        for p in self.shards:
            head, base = S.read_safetensors_header(p)
            items = sorted(((k, v) for k, v in head.items() if k != "__metadata__"),
                           key=lambda kv: kv[1]["data_offsets"][0])
            for k, v in items:
                if k in self.t:
                    raise S.ConvertError(f"{p.name}: duplicate tensor {k}")
                a, b = v["data_offsets"]
                self.t[k] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
                self.order.append(k)


def checkpoint_dir(d: pathlib.Path) -> MingCheckpoint:
    return MingCheckpoint(d)


def text_tokenizer_kv(d: pathlib.Path, n_vocab: int) -> dict:
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model") or {}
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: model type {model.get('type')!r}, expected BPE")
    pre = tj.get("pre_tokenizer") or {}
    splits = [p.get("pattern", {}).get("Regex") for p in pre.get("pretokenizers", [])
              if p.get("type") == "Split"]
    from tokenizer import QWEN2_PATTERN
    # LingV3-tts ships the same split with possessive quantifiers and single-newline classes; the differences do not
    # move any piece boundary (py tokenizers parity checked), so the engine's qwen2 pre-tokenizer serves it.
    tiny_pattern = (r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|"
                    r"\s*[\r\n]|\s+(?!\S)|\s+")
    if splits not in ([QWEN2_PATTERN], [tiny_pattern]):
        raise S.ConvertError("tokenizer.json: the pre-tokenizer is not the qwen2/lingv3 split")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if not rev or max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev) if rev else '?'} is outside the vocabulary of {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            special = bool(added[i].get("special")) or (t.startswith("<|") and t.endswith("|>"))
            types.append(CONTROL if special else USER_DEFINED)
        else:
            types.append(NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        if isinstance(v, dict):
            v = v.get("content")
        if isinstance(v, str):
            return ids.get(v)
        return int(v) if isinstance(v, int) else None

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
          "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types,
          "tokenizer.ggml.merges": merges,
          "tokenizer.ggml.add_bos_token": bool(tcfg.get("add_bos_token", False))}
    if (tj.get("normalizer") or {}).get("type") == "NFC":
        kv["tokenizer.ggml.normalizer"] = "nfc"
    for name, key in (("eos", "eos_token"), ("padding", "pad_token"), ("bos", "bos_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{name}_token_id"] = int(v)
    return kv


def check_tiny_model(ck: MingCheckpoint):
    """Ming-3.0-tts-tiny: the 24-layer BailingMoeV3 (18 KDA + 6 MLA, 128 experts) TTS checkpoint."""
    cfg = ck.config
    if cfg.get("architectures") != ["LingV3TTSForConditionalGeneration"]:
        raise S.ConvertError(f"config.json: architectures {cfg.get('architectures')!r}; "
                             "expected LingV3TTSForConditionalGeneration")
    llm = cfg.get("llm_config") or {}
    for k, want in (("hidden_size", 1536), ("num_hidden_layers", 24), ("num_attention_heads", 16),
                    ("num_key_value_heads", 16), ("head_dim", 128), ("intermediate_size", 4608),
                    ("vocab_size", 157184), ("num_experts", 128), ("num_experts_per_tok", 8),
                    ("moe_intermediate_size", 512), ("num_shared_experts", 1), ("first_k_dense_replace", 1),
                    ("layer_group_size", 4), ("kv_lora_rank", 512), ("q_lora_rank", 256),
                    ("qk_rope_head_dim", 64), ("qk_nope_head_dim", 128), ("v_head_dim", 128)):
        if int(llm.get(k, 0)) != want:
            raise S.ConvertError(f"config.json: llm_config.{k}={llm.get(k)!r}, expected {want}")
    for k, want in (("no_kda_lora", True), ("kda_safe_gate", True), ("rope_interleave", True), ("with_rml", True)):
        got = llm.get(k) if k != "with_rml" else (cfg.get("tts_config") or {}).get(k)
        if got != want:
            raise S.ConvertError(f"config.json: {k}={got!r}, expected {want}")
    ac = cfg.get("audio_config") or {}
    enc, dec = ac.get("enc_kwargs") or {}, ac.get("dec_kwargs") or {}
    for side, sc in (("enc_kwargs", enc), ("dec_kwargs", dec)):
        bb = sc.get("backbone") or {}
        if int(bb.get("hidden_size", 0)) != 896 or int(bb.get("num_hidden_layers", 0)) != 24 or \
                int(bb.get("num_attention_heads", 0)) != 14 or int(bb.get("num_key_value_heads", 0)) != 2 or \
                int(bb.get("intermediate_size", 0)) != 4864 or int(bb.get("sliding_window") or 0) != 64:
            raise S.ConvertError(f"config.json: {side}.backbone is not the 24-layer 896-wide Qwen2 with window 64")
        if int(sc.get("latent_dim", 0)) != 64:
            raise S.ConvertError(f"config.json: {side}.latent_dim={sc.get('latent_dim')!r}, expected 64")
    if int(ac.get("sample_rate", 0)) != 44100 or int(ac.get("patch_size", 0)) != 4:
        raise S.ConvertError("config.json: audio_config is not 44.1 kHz with patch_size 4")
    if int(enc.get("input_dim", 0)) != 882 or int(enc.get("hop_size", 0)) != 882 or int(dec.get("output_dim", 0)) != 882:
        raise S.ConvertError("config.json: AudioVAE framing is not 882 samples")
    fc = cfg.get("flow_config") or {}
    if int(fc.get("depth", 0)) != 16 or int(fc.get("hidden_size", 0)) != 1024 or int(fc.get("num_heads", 0)) != 16:
        raise S.ConvertError("config.json: flow_config is not the 16-layer 1024-wide 16-head DiT")
    gc = cfg.get("aggregator_config") or {}
    if int(gc.get("depth", 0)) != 8 or int(gc.get("hidden_size", 0)) != 1024 or int(gc.get("num_heads", 0)) != 16:
        raise S.ConvertError("config.json: aggregator_config is not the 8-layer 1024-wide 16-head DiT")

    expected_prefixes = ("audio.", "model.", "flowloss.cfm.", "linear_proj_audio.", "spk_head.", "stop_head.")
    unknown = [k for k in ck.order if not k.startswith(expected_prefixes)]
    if unknown:
        raise S.ConvertError("model.safetensors: tensors with no counterpart: " + ", ".join(unknown[:8]))
    # layer 0 is a dense KDA layer; 1..23 are sparse MoE; layers 3,7,.. are MLA.
    need = {
        "model.model.word_embeddings.weight": (157184, 1536),
        "model.lm_head.weight": (157184, 1536),
        "model.model.norm.weight": (1536,),
        "model.model.layers.0.input_layernorm.weight": (1536,),
        "model.model.layers.0.attention.q_proj.weight": (2048, 1536),
        "model.model.layers.0.attention.q_conv1d.weight": (2048, 1, 4),
        "model.model.layers.0.attention.A_log": (16,),
        "model.model.layers.0.attention.dt_bias": (2048,),
        "model.model.layers.0.attention.o_norm.weight": (128,),
        "model.model.layers.0.mlp.gate_proj.weight": (4608, 1536),
        "model.model.layers.1.mlp.gate.weight": (128, 1536),
        "model.model.layers.1.mlp.gate.expert_bias": (128,),
        "model.model.layers.1.mlp.experts.0.gate_proj.weight": (512, 1536),
        "model.model.layers.1.mlp.shared_experts.down_proj.weight": (1536, 512),
        "model.model.layers.3.attention.q_a_proj.weight": (256, 1536),
        "model.model.layers.3.attention.q_b_proj.weight": (3072, 256),
        "model.model.layers.3.attention.kv_a_proj_with_mqa.weight": (576, 1536),
        "model.model.layers.3.attention.kv_b_proj.weight": (4096, 512),
        "model.model.layers.3.attention.dense.weight": (1536, 2048),
        "model.model.layers.3.attention.g_proj.weight": (16, 1536),
        "spk_head.weight": (1536, 192), "spk_head.bias": (1536,),
        "stop_head.weight": (2, 1536), "stop_head.bias": (2,),
        "audio.encoder.fc3.weight": (128, 896), "audio.decoder.fc1.weight": (896, 64),
        "audio.decoder.head.out.weight": (3530, 896), "audio.decoder.head.istft.window": (3528,),
        "flowloss.cfm.model.x_embedder.weight": (1024, 64),
        "flowloss.cfm.model.c_embedder.cond_embedder.weight": (1024, 1536),
        "flowloss.cfm.model.blocks.15.attn.to_q.weight": (1024, 1024),
        "linear_proj_audio.final_layer.linear.weight": (1536, 1024),
    }
    for name, shape in need.items():
        if name not in ck.t:
            raise S.ConvertError(f"model.safetensors: missing {name}")
        _, _, _, sh, _ = ck.t[name]
        if list(sh) != list(shape):
            raise S.ConvertError(f"{name}: shape {sh}, expected {list(shape)}")


def check_model(ck: MingCheckpoint):
    cfg = ck.config
    if cfg.get("model_type") == "lingv3_tts":
        check_tiny_model(ck)
        return
    if cfg.get("model_type") != "dense" or cfg.get("architectures") != ["BailingMMNativeForConditionalGeneration"]:
        raise S.ConvertError(f"config.json: model_type {cfg.get('model_type')!r} / architectures "
                             f"{cfg.get('architectures')!r}; expected BailingMMNativeForConditionalGeneration dense")
    llm = cfg.get("llm_config") or {}
    for k, want in (("hidden_size", 896), ("num_hidden_layers", 24), ("num_attention_heads", 14),
                    ("num_key_value_heads", 2), ("intermediate_size", 4864), ("vocab_size", 151936)):
        if int(llm.get(k, 0)) != want:
            raise S.ConvertError(f"config.json: llm_config.{k}={llm.get(k)!r}, expected {want}")
    at = cfg.get("audio_tokenizer_config") or {}
    enc, dec = at.get("enc_kwargs") or {}, at.get("dec_kwargs") or {}
    for side, sc in (("enc_kwargs", enc), ("dec_kwargs", dec)):
        bb = sc.get("backbone") or {}
        if int(bb.get("hidden_size", 0)) != 896 or int(bb.get("num_hidden_layers", 0)) != 24 or \
                int(bb.get("num_attention_heads", 0)) != 14 or int(bb.get("num_key_value_heads", 0)) != 2 or \
                int(bb.get("intermediate_size", 0)) != 4864 or int(bb.get("sliding_window") or 0) != 64:
            raise S.ConvertError(f"config.json: {side}.backbone is not the 24-layer 896-wide Qwen2 with window 64")
        if int(sc.get("latent_dim", 0)) != 64:
            raise S.ConvertError(f"config.json: {side}.latent_dim={sc.get('latent_dim')!r}, expected 64")
    if int(at.get("sample_rate", 0)) != 44100 or int(at.get("patch_size", 0)) != 4:
        raise S.ConvertError("config.json: audio_tokenizer_config is not 44.1 kHz with patch_size 4")
    if int(enc.get("input_dim", 0)) != 882 or int(enc.get("hop_size", 0)) != 882 or int(dec.get("output_dim", 0)) != 882:
        raise S.ConvertError("config.json: AudioVAE framing is not 882 samples")
    for key in ("ditar_config", "aggregator_config"):
        fc = cfg.get(key) or {}
        if int(fc.get("depth", 0)) != 8 or int(fc.get("hidden_size", 0)) != 1024 or int(fc.get("num_heads", 0)) != 16:
            raise S.ConvertError(f"config.json: {key} is not the 8-layer 1024-wide 16-head DiT")

    expected_prefixes = ("audio.encoder.", "audio.decoder.", "model.model.", "flowloss.cfm.", "linear_proj_audio.",
                         "spk_head.", "stop_head.")
    unknown = [k for k in ck.order if not k.startswith(expected_prefixes)]
    if unknown:
        raise S.ConvertError("model.safetensors: tensors with no counterpart: " + ", ".join(unknown[:8]))
    if "model.model.embed_tokens.weight" not in ck.t or "model.lm_head.weight" in ck.t:
        raise S.ConvertError("model.safetensors: expected tied lm_head with model.model.embed_tokens.weight")
    need = {
        "model.model.embed_tokens.weight": (151936, 896),
        "model.model.norm.weight": (896,),
        "spk_head.weight": (896, 192), "spk_head.bias": (896,),
        "stop_head.weight": (2, 896), "stop_head.bias": (2,),
        "audio.encoder.fc3.weight": (128, 896), "audio.decoder.fc1.weight": (896, 64),
        "audio.decoder.head.out.weight": (3530, 896), "audio.decoder.head.istft.window": (3528,),
        "flowloss.cfm.model.x_embedder.weight": (1024, 64),
        "linear_proj_audio.final_layer.linear.weight": (896, 1024),
    }
    for name, shape in need.items():
        if name not in ck.t:
            raise S.ConvertError(f"model.safetensors: missing {name}")
        _, _, _, sh, _ = ck.t[name]
        if list(sh) != list(shape):
            raise S.ConvertError(f"{name}: shape {sh}, expected {list(shape)}")


def model_kv(ck: MingCheckpoint, name: str) -> dict:
    cfg = ck.config
    llm = cfg["llm_config"]
    tiny = cfg.get("model_type") == "lingv3_tts"
    at = cfg["audio_config"] if tiny else cfg["audio_tokenizer_config"]
    A = ARCH + "."
    kv = {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": C.front_matter(ck.dir / "README.md").get("license", "mit"),
        A + "block_count": int(llm["num_hidden_layers"]),
        A + "embedding_length": int(llm["hidden_size"]),
        A + "feed_forward_length": int(llm["intermediate_size"]),
        A + "attention.head_count": int(llm["num_attention_heads"]),
        A + "attention.head_count_kv": int(llm["num_key_value_heads"]),
        A + "attention.key_length": int(llm.get("head_dim") or
                                         int(llm["hidden_size"]) // int(llm["num_attention_heads"])),
        A + "attention.layer_norm_rms_epsilon": C.f32(llm["rms_norm_eps"]),
        A + "context_length": int(llm.get("max_position_embeddings", 32768)),
        A + "rope.freq_base": C.f32(llm.get("rope_theta", 1000000.0)),
        A + "expert_count": int(llm.get("num_experts") or 0),
        A + "vocab_size": int(llm["vocab_size"]),
        A + "speech.output_sample_rate": int(at["sample_rate"]),
        A + "speech.latent_dim": int(at["enc_kwargs"]["latent_dim"]),
        A + "speech.patch_size": int(at["patch_size"]),
        A + "speech.hop_size": int(at["dec_kwargs"]["output_dim"]),
        A + "config": compact(cfg),
    }
    kv.update(text_tokenizer_kv(ck.dir, int(llm["vocab_size"])))
    return kv


def campplus_parts(onnx_path: pathlib.Path, spool: pathlib.Path) -> dict:
    """The CAM++ conv and batch-norm weights from campplus.onnx as F32, laid into one spool file."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    consts = {}

    def tensor(name):
        if name in inits:
            arr = numpy_helper.to_array(inits[name])
        elif name in consts:
            arr = consts[name]
        else:
            for n in graph.node:
                if n.op_type == "Constant" and n.output[0] == name:
                    arr = numpy_helper.to_array(n.attribute[0].t)
                    consts[name] = arr
                    break
            else:
                return None
        return np.asarray(arr, dtype=np.float32)

    out = {}
    with open(spool, "wb") as f:
        def put(name, arr):
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            off = f.tell()
            f.write(arr.tobytes(order="C"))
            out[name] = (str(spool), off, int(arr.nbytes), list(arr.shape))

        for n in graph.node:
            path = n.name.strip("/").replace("/", ".")
            if n.op_type == "Conv":
                if path.endswith(".Conv"):
                    path = path[:-5]
                w = tensor(n.input[1])
                if w is None:
                    raise S.ConvertError(f"campplus.onnx: no weight for {n.name}")
                b = tensor(n.input[2]) if len(n.input) > 2 and n.input[2] else None
                if b is None:
                    b = np.zeros([w.shape[0]], dtype=np.float32)
                put("campplus." + path + ".weight", w)
                put("campplus." + path + ".bias", b)
            elif n.op_type == "BatchNormalization":
                if path.endswith(".BatchNormalization"):
                    path = path[:-len(".BatchNormalization")]
                scale = tensor(n.input[1])
                bias = tensor(n.input[2])
                mean = tensor(n.input[3])
                var = tensor(n.input[4])
                if any(x is None for x in (scale, bias, mean, var)):
                    raise S.ConvertError(f"campplus.onnx: incomplete batch norm {n.name}")
                put("campplus." + path + ".weight", scale)
                put("campplus." + path + ".bias", bias)
                put("campplus." + path + ".mean", mean)
                put("campplus." + path + ".var", var)
    return out


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    d = pathlib.Path(a.checkpoint)
    try:
        ck = checkpoint_dir(d)
        check_model(ck)
        tiny = ck.config.get("model_type") == "lingv3_tts"
        name = getattr(a, "name", None) or ("Ming-3.0-tts-tiny" if tiny else "Ming-3.0-tts-0.5B")
        kv = model_kv(ck, name)
        lk = C.front_matter(d / "README.md").get("license", "mit")
    except (OSError, ValueError, KeyError) as e:
        die(str(e))
    except S.ConvertError as e:
        die(str(e))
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
            parts, names, tens = [], [], {}
            sources = []
            for shard in ck.shards:
                sources.append({"path": shard.name, "size": shard.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(shard)})
            for n in ck.order:
                p, off, dt, shape, nb = ck.t[n]
                if dt not in TYPE_ID:
                    raise S.ConvertError(f"{n}: unsupported dtype {dt}")
                if nb != int(np.prod(shape)) * {"F32": 4, "F16": 2, "BF16": 2}[dt]:
                    raise S.ConvertError(f"{n}: byte length does not match shape")
                parts.append((str(p), off, nb))
                names.append(n)
                tens[n] = {"type": dt, "type_id": TYPE_ID[dt], "shape": [int(x) for x in reversed(shape)],
                           "bytes": nb, "source": "model.safetensors"}
            cam = d / "campplus.onnx"
            cam_count = 0
            if cam.is_file():
                sources.append({"path": cam.name, "size": cam.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(cam)})
                extra = campplus_parts(cam, tmp / "campplus.f32")
                for n, (p, off, nb, shape) in extra.items():
                    parts.append((p, off, nb))
                    names.append(n)
                    tens[n] = {"type": "F32", "type_id": TYPE_ID["F32"],
                               "shape": [int(x) for x in reversed(shape)], "bytes": nb,
                               "source": "campplus.onnx"}
                    cam_count += 1
            for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                q = d / f
                if q.is_file():
                    sources.append({"path": q.name, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for n, off in zip(names, offs):
                tens[n]["offset"] = off
            at = ck.config["audio_config"] if tiny else ck.config["audio_tokenizer_config"]
            extra = {
                "ming": {
                    "model_type": cfg_type(ck.config),
                    "speaker_encoder": cam_count > 0,
                    "speaker_encoder_tensors": cam_count,
                    "sample_rate": int(at["sample_rate"]),
                    "latent_dim": int(at["enc_kwargs"]["latent_dim"]),
                    "source": "model.safetensors raw as stored (BF16/F32), campplus.onnx weights as F32",
                },
            }
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "MIT" if lk.lower() == "mit" else lk},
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


def cfg_type(cfg: dict) -> str:
    return str(cfg.get("model_type", ""))
