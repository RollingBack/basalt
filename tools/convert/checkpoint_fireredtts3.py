"""A FireRedTTS3 pack (fireredtts3: a Qwen3-1.7B backbone, PatchEncoder, flow DiT, RedAE 24 kHz codec and,
for Base, the CAM++ 512 speaker encoder) straight from the released PyTorch checkpoint, for tools/convert/convert.py.

Sections:
  gguf                every tensor of the variant, redae and (Base) CAM++ weights, raw F32, each starting at a
                      multiple of 4096
  tokenizer/*, meta   the text tokenizer (tokenizer.json plus the FireRed speech special tokens); metadata carries the
                      model configs, geometry and token ids

The checkpoint DIR is either the release root (holding fireredtts3_base or fireredtts3_instruct, redae, campp and
text_tokenizer) or a variant directory whose parent holds the others. Needs numpy. Build it with:
  python3 tools/convert/convert.py --checkpoint DIR --out PACK.basalt
"""
from __future__ import annotations

import io
import json
import pathlib
import pickle
import tempfile
import time
import zipfile

import numpy as np

import checkpoint as C
import model_sections as S
from model_file import TENSOR_ALIGN

ARCH = "fireredtts3"
TYPE_ID = {"F32": 0, "F16": 1, "BF16": 30}
UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4

MULTI_LANG_TAGS = [
    "<|Chinese|>", "<|English|>", "<|Cantonese|>", "<|Japanese|>", "<|Korean|>", "<|Spanish|>",
    "<|French|>", "<|Russian|>", "<|Arabic|>", "<|Turkish|>", "<|Indonesian|>", "<|Portuguese|>",
    "<|Italian|>", "<|Dutch|>", "<|Vietnamese|>", "<|German|>", "<|Ukrainian|>", "<|Thai|>",
    "<|Polish|>", "<|Romanian|>", "<|Greek|>", "<|Czech|>", "<|Finnish|>", "<|Hindi|>",
]
MULTI_DIALECT_TAGS = [
    "<|ZH_Anhui|>", "<|ZH_Fujian|>", "<|ZH_Gansu|>", "<|ZH_Guizhou|>", "<|ZH_Hebei|>", "<|ZH_Henan|>",
    "<|ZH_Hubei|>", "<|ZH_Hunan|>", "<|ZH_Jiangxi|>", "<|ZH_Liaoning|>", "<|ZH_Minnan|>", "<|ZH_Ningxia|>",
    "<|ZH_Shaanxi|>", "<|ZH_Shandong|>", "<|ZH_Shanghai|>", "<|ZH_Shanxi|>", "<|ZH_Sichuan|>",
    "<|ZH_Tianjin|>", "<|ZH_Wenzhou|>", "<|ZH_Wu|>", "<|ZH_Yunnan|>",
]
SPEECH_TOKENS = [
    "<|sosp|>", "<|eosp|>", "<|empty|>", "<|Human|>", "<|SpeechLM|>", "<|sostm|>", "<|eostm|>",
    "<|sot|>", "<|eot|>", "<|TEXT_ONLY|>", "<|AUDIO_ONLY|>", "<|ASR|>", "<|TTS|>", "<|INTERLEAVE|>",
    "<|UNDERSTANDING|>",
    *[f"<|placeholder_{i:03d}|>" for i in range(1, 193)],
    *MULTI_LANG_TAGS,
    *MULTI_DIALECT_TAGS,
    "<|edit|>", "<|frame_patch|>", "<|end_edit|>",
]

# RedAE's unused token-embedding tables; the codec runs on inputs_embeds only.
REDAE_SKIP = ("encoder.qwen3.embed_tokens.weight", "encoder.downsample.qwen3.embed_tokens.weight",
              "decoder.qwen3.embed_tokens.weight")
VOCAB = 151936
AUTOCAST_SUFFIXES = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                     "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                     "mlp.down_proj.weight")


def autocast_weight(name: str) -> bool:
    """Linear weights PyTorch autocast casts to BF16 for the RedAE encoder and the backbone."""
    if name in ("encoder.in_proj.0.weight", "encoder.in_proj.1.weight", "encoder.out_proj.weight"):
        return True
    if name.startswith(("backbone_llm.model.layers.", "encoder.qwen3.layers.", "encoder.downsample.qwen3.layers.")):
        return name.endswith(AUTOCAST_SUFFIXES)
    return False


def write_bf16(src: pathlib.Path, off: int, nb: int, spool, die) -> tuple[str, int, int]:
    with open(src, "rb") as f:
        f.seek(off)
        raw = f.read(nb)
    if len(raw) != nb or nb % 4:
        die(f"{src}: short read for a BF16 tensor")
    arr = np.frombuffer(raw, dtype="<f4")
    u = arr.view("<u4")
    b = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
    out_off = spool.tell()
    data = b.tobytes()
    spool.write(data)
    return str(spool.name), out_off, len(data)


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class Checkpoint:
    """model.safetensors or numbered shards: name -> (path, offset, dtype, shape, bytes)."""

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
            raise S.ConvertError(f"{d}: no model.safetensors or model-*-of-*.safetensors shards")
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


def variant_config(d: pathlib.Path) -> str | None:
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    arch = json.loads(cfg.read_text(encoding="utf-8")).get("architectures") or []
    if arch == ["FireRedTTS3BaseCore"]:
        return "base"
    if arch == ["FireRedTTS3InstructCore"]:
        return "instruct"
    return None


def detect(d: pathlib.Path) -> bool:
    """True when d is a FireRedTTS3 release root or variant directory."""
    if not d.is_dir():
        return False
    if variant_config(d):
        return True
    return (d / "fireredtts3_base" / "config.json").is_file() or \
        (d / "fireredtts3_instruct" / "config.json").is_file()


def locate(d: pathlib.Path) -> tuple[str, pathlib.Path, pathlib.Path, pathlib.Path | None, pathlib.Path]:
    """(variant, variant_dir, redae_dir, campp_dir, tokenizer_dir) for a release root or variant directory."""
    v = variant_config(d)
    if v:
        root = d.parent
        variant_dir = d
    else:
        cands = [x for x in ("base", "instruct") if (d / f"fireredtts3_{x}" / "config.json").is_file()]
        if len(cands) != 1:
            raise S.ConvertError(f"{d}: found {len(cands)} FireRedTTS3 variants; point --checkpoint at the "
                                 f"fireredtts3_base or fireredtts3_instruct directory")
        v = cands[0]
        root = d
        variant_dir = d / f"fireredtts3_{v}"
    redae = next((p for p in (root / "redae", variant_dir.parent / "redae") if (p / "config.json").is_file()), None)
    if redae is None:
        raise S.ConvertError(f"{root}: no redae/config.json")
    tok = root / "text_tokenizer"
    if not (tok / "tokenizer.json").is_file():
        raise S.ConvertError(f"{root}: no text_tokenizer/tokenizer.json")
    campp = root / "campp" if v == "base" else None
    if campp is not None and not (campp / "campplus_voxceleb.bin").is_file():
        raise S.ConvertError(f"{campp}: no campplus_voxceleb.bin")
    return v, variant_dir, redae, campp, tok


def text_tokenizer_kv(d: pathlib.Path, n_vocab: int = VOCAB) -> dict:
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model") or {}
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: model type {model.get('type')!r}, expected BPE")
    pre = tj.get("pre_tokenizer") or {}
    splits = [p.get("pattern", {}).get("Regex") for p in pre.get("pretokenizers", [])
              if p.get("type") == "Split"]
    from tokenizer import QWEN2_PATTERN
    if splits != [QWEN2_PATTERN]:
        raise S.ConvertError("tokenizer.json: the pre-tokenizer is not the qwen2 split")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    # The loader appends its speech special tokens in this order (add_tokens skips existing strings).
    present = set(rev.values())
    nxt = max(rev) + 1
    for t in SPEECH_TOKENS:
        if t in present:
            continue
        rev[nxt] = t
        added[nxt] = {"id": nxt, "content": t, "special": True}
        present.add(t)
        nxt += 1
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
        return ids.get(v) if isinstance(v, str) else (int(v) if isinstance(v, int) else None)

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


def to_torch_zip_parts(path: pathlib.Path) -> dict:
    """Read a torch.save zip checkpoint of FloatStorage tensors as numpy arrays (no torch needed)."""
    class StorageRef:
        def __init__(self, dtype, key, size):
            self.dtype, self.key, self.size = dtype, key, size

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pkl = next((n for n in names if n.endswith("data.pkl")), None)
        if pkl is None:
            raise S.ConvertError(f"{path}: not a torch.save zip checkpoint")
        prefix = pkl[: -len("data.pkl")]
        storages: dict[str, bytes] = {}

        def rebuild(storage, offset, size, stride, *_):
            if storage.dtype != "FloatStorage":
                return None
            if storage.key not in storages:
                storages[storage.key] = z.read(prefix + "data/" + str(storage.key))
            raw = np.frombuffer(storages[storage.key], dtype=np.float32, count=storage.size)
            shape = tuple(int(x) for x in size)
            if not shape:
                return np.float32(raw[offset])
            expect = tuple(int(x) for x in stride)
            cont = tuple(int(x) for x in np.cumprod([1] + list(shape[::-1])[:-1])[::-1])
            if expect != cont:
                raise S.ConvertError(f"{path}: non-contiguous tensor shape {shape}")
            n = int(np.prod(shape))
            return raw[offset:offset + n].reshape(shape).copy()

        class Unpickler(pickle.Unpickler):
            def find_class(self, mod, name):
                if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                    return rebuild
                if mod == "torch" and name in ("FloatStorage", "LongStorage"):
                    return name
                if mod == "torch._utils" and name == "_rebuild_parameter":
                    return lambda a, *_: a
                if mod == "collections" and name == "OrderedDict":
                    import collections
                    return collections.OrderedDict
                raise S.ConvertError(f"{path}: unsupported pickle class {mod}.{name}")

            def persistent_load(self, pid):
                _, dtype, key, _, size = pid
                return StorageRef(dtype, key, int(size))

        sd = Unpickler(io.BytesIO(z.read(pkl))).load()
    if not isinstance(sd, dict):
        raise S.ConvertError(f"{path}: checkpoint is not a tensor dict")
    out = {}
    for k, v in sd.items():
        if isinstance(v, np.ndarray):
            out["campplus." + k] = v.astype(np.float32, copy=False)
    return out


def torch_zip_parts(path: pathlib.Path, spool: pathlib.Path) -> dict:
    """Write CAM++ tensors to one F32 spool; returns name -> (path, offset, bytes, shape)."""
    arrs = to_torch_zip_parts(path)
    out = {}
    with open(spool, "wb") as f:
        for name, arr in arrs.items():
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            off = f.tell()
            f.write(arr.tobytes(order="C"))
            out[name] = (str(spool), off, int(arr.nbytes), list(arr.shape))
    return out


def canonical_names(variant: str, ck: Checkpoint, die_check) -> list[tuple[str, tuple]]:
    """The variant tensors with Base's Qwen3Model names folded onto backbone_llm.model.*."""
    out = []
    for n in ck.order:
        p, off, dt, shape, nb = ck.t[n]
        name = n
        if variant == "base":
            for a, b in (("backbone_llm.embed_tokens.", "backbone_llm.model.embed_tokens."),
                         ("backbone_llm.layers.", "backbone_llm.model.layers."),
                         ("backbone_llm.norm.", "backbone_llm.model.norm.")):
                if name.startswith(a):
                    name = b + name[len(a):]
                    break
        if dt not in TYPE_ID:
            raise S.ConvertError(f"{n}: unsupported dtype {dt}")
        if nb != int(np.prod(shape)) * {"F32": 4, "F16": 2, "BF16": 2}[dt]:
            raise S.ConvertError(f"{n}: byte length does not match shape")
        out.append((name, (p, off, dt, shape, nb), n))
    return out


def need(ck: Checkpoint, name: str, shape, what: str) -> None:
    if name not in ck.t:
        raise S.ConvertError(f"{what}: missing {name}")
    got = ck.t[name][3]
    if list(got) != list(shape):
        raise S.ConvertError(f"{what}: {name} shape {got}, expected {list(shape)}")


def check_common(cfg: dict, variant: str) -> None:
    for k, want in (("redae_dim", 64), ("num_history_patches", 2), ("patch_size", 4),
                    ("patch_encoder_hidden_size", 1024), ("patch_encoder_mlp_ratio", 4),
                    ("patch_encoder_depth", 8), ("patch_encoder_num_heads", 16),
                    ("dit_depth", 11), ("dit_hidden_size", 1024), ("dit_mlp_ratio", 3),
                    ("dit_num_heads", 16)):
        if int(cfg.get(k, 0)) != want:
            raise S.ConvertError(f"config.json: {k}={cfg.get(k)!r}, expected {want}")
    if variant == "base" and int(cfg.get("spk_in_dim", 0)) != 512:
        raise S.ConvertError("config.json: base spk_in_dim is not 512")
    if variant == "instruct" and "spk_in_dim" in cfg:
        raise S.ConvertError("config.json: instruct must not carry spk_in_dim")


def check_model(variant: str, ck: Checkpoint, names: set[str]) -> None:
    w = "model.safetensors"
    if "backbone_llm.model.embed_tokens.weight" not in names:
        raise S.ConvertError(f"{w}: missing backbone_llm.model.embed_tokens.weight")
    if "backbone_llm.model.norm.weight" not in names:
        raise S.ConvertError(f"{w}: missing backbone_llm.model.norm.weight")
    if "lm_head.weight" in names:
        raise S.ConvertError(f"{w}: unexpected untied lm_head.weight")
    in_ch = 1600 if variant == "base" else 1088
    for l in range(28):
        p = f"backbone_llm.model.layers.{l}."
        for k in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            if p + k not in names:
                raise S.ConvertError(f"{w}: missing {p + k}")
        for k in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            need(ck, p + k, (2048,), w)
        need(ck, p + "self_attn.q_proj.weight", (2048, 2048), w)
        need(ck, p + "self_attn.k_proj.weight", (1024, 2048), w)
        need(ck, p + "self_attn.v_proj.weight", (1024, 2048), w)
        need(ck, p + "self_attn.o_proj.weight", (2048, 2048), w)
        need(ck, p + "self_attn.q_norm.weight", (128,), w)
        need(ck, p + "self_attn.k_norm.weight", (128,), w)
        need(ck, p + "mlp.gate_proj.weight", (6144, 2048), w)
        need(ck, p + "mlp.up_proj.weight", (6144, 2048), w)
        need(ck, p + "mlp.down_proj.weight", (2048, 6144), w)
    need(ck, "backbone_llm.model.embed_tokens.weight", (VOCAB, 2048), w)
    need(ck, "backbone_llm.model.norm.weight", (2048,), w)
    need(ck, "dit.in_proj.weight", (1024, in_ch), w)
    need(ck, "dit.in_proj.bias", (1024,), w)
    need(ck, "dit_head.weight", (1024, 2048), w)
    need(ck, "dit_head.bias", (1024,), w)
    need(ck, "stop_head.weight", (1, 2048), w)
    need(ck, "stop_head.bias", (1,), w)
    need(ck, "patch_encoder.in_proj.weight", (1024, 64), w)
    need(ck, "patch_encoder.in_proj.bias", (1024,), w)
    need(ck, "patch_encoder.cls_tok", (1, 1, 1024), w)
    need(ck, "patch_encoder.out_proj.norm_final.weight", (1024,), w)
    need(ck, "patch_encoder.out_proj.linear.weight", (2048, 1024), w)
    need(ck, "patch_encoder.out_proj.linear.bias", (2048,), w)
    for i in range(8):
        p = f"patch_encoder.blocks.{i}."
        for k in ("norm1.weight", "norm2.weight"):
            need(ck, p + k, (1024,), w)
        for k in ("to_q", "to_k", "to_v", "to_out.0"):
            need(ck, p + f"attn.{k}.weight", (1024, 1024), w)
            need(ck, p + f"attn.{k}.bias", (1024,), w)
        need(ck, p + "mlp.ff.0.0.weight", (4096, 1024), w)
        need(ck, p + "mlp.ff.0.0.bias", (4096,), w)
        need(ck, p + "mlp.ff.2.weight", (1024, 4096), w)
        need(ck, p + "mlp.ff.2.bias", (1024,), w)
    for i in range(11):
        p = f"dit.blocks.{i}."
        for k in ("norm1.weight", "norm2.weight", "norm3.weight"):
            need(ck, p + k, (1024,), w)
        for k in ("to_q", "to_k", "to_v", "to_out.0"):
            need(ck, p + f"attn.{k}.weight", (1024, 1024), w)
            need(ck, p + f"attn.{k}.bias", (1024,), w)
        for k in ("0", "2"):
            need(ck, p + f"conv.block.{k}.weight", (1024, 1024, 3), w)
            need(ck, p + f"conv.block.{k}.bias", (1024,), w)
        need(ck, p + "mlp.ff.0.0.weight", (3072, 1024), w)
        need(ck, p + "mlp.ff.0.0.bias", (3072,), w)
        need(ck, p + "mlp.ff.2.weight", (1024, 3072), w)
        need(ck, p + "mlp.ff.2.bias", (1024,), w)
        need(ck, p + "adaLN_modulation.1.weight", (9216, 1024), w)
        need(ck, p + "adaLN_modulation.1.bias", (9216,), w)
    need(ck, "dit.final_layer.adaLN_modulation.1.weight", (2048, 1024), w)
    need(ck, "dit.final_layer.adaLN_modulation.1.bias", (2048,), w)
    need(ck, "dit.final_layer.linear.weight", (64, 1024), w)
    need(ck, "dit.final_layer.linear.bias", (64,), w)
    if variant == "base":
        need(ck, "spk_proj_llm.weight", (2048, 512), w)
        need(ck, "spk_proj_llm.bias", (2048,), w)
        need(ck, "spk_proj_dit.weight", (512, 512), w)
        need(ck, "spk_proj_dit.bias", (512,), w)
        allowed = ("backbone_llm.", "dit.", "patch_encoder.", "spk_proj_llm.", "spk_proj_dit.", "stop_head.", "dit_head.")
    else:
        allowed = ("backbone_llm.", "dit.", "patch_encoder.", "stop_head.", "dit_head.")
    unknown = [k for k in names if not k.startswith(allowed)]
    if unknown:
        raise S.ConvertError(f"{w}: tensors with no counterpart: " + ", ".join(sorted(unknown)[:8]))


def check_redae(rcfg: dict, ck: Checkpoint) -> None:
    for k, want in (("audio_patch_size", 480), ("audio_sample_rate", 24000), ("bottleneck_dim", 64),
                    ("enc_hidden_size", 896), ("enc_intermediate_size", 3584),
                    ("enc_num_hidden_layers", 18), ("enc_num_attention_heads", 14),
                    ("enc_num_key_value_heads", 2), ("enc_sliding_window", 64),
                    ("enc_extra_downsample_rate", 2), ("enc_downsample_num_hidden_layers", 4),
                    ("dec_hidden_size", 896), ("dec_intermediate_size", 3584),
                    ("dec_num_hidden_layers", 18), ("dec_num_attention_heads", 14),
                    ("dec_num_key_value_heads", 2), ("dec_sliding_window", 64)):
        if int(rcfg.get(k, 0)) != want:
            raise S.ConvertError(f"redae/config.json: {k}={rcfg.get(k)!r}, expected {want}")
    w = "redae/model.safetensors"
    need(ck, "encoder.in_proj.0.weight", (896, 480), w)
    need(ck, "encoder.in_proj.0.bias", (896,), w)
    need(ck, "encoder.in_proj.1.weight", (896, 896), w)
    need(ck, "encoder.in_proj.1.bias", (896,), w)
    need(ck, "encoder.out_proj.weight", (64, 896), w)
    need(ck, "encoder.out_proj.bias", (64,), w)
    need(ck, "encoder.downsample.cls_tok", (1, 1, 896), w)
    need(ck, "decoder.in_proj.weight", (1792, 64), w)
    need(ck, "decoder.in_proj.bias", (1792,), w)
    need(ck, "decoder.istft_head.out.weight", (1922, 896), w)
    need(ck, "decoder.istft_head.out.bias", (1922,), w)
    need(ck, "decoder.istft_head.istft.window", (1920,), w)
    for prefix, layers in (("encoder.qwen3", 18), ("encoder.downsample.qwen3", 4), ("decoder.qwen3", 18)):
        need(ck, prefix + ".norm.weight", (896,), w)
        for l in range(layers):
            p = f"{prefix}.layers.{l}."
            need(ck, p + "input_layernorm.weight", (896,), w)
            need(ck, p + "post_attention_layernorm.weight", (896,), w)
            need(ck, p + "self_attn.q_proj.weight", (1792, 896), w)
            need(ck, p + "self_attn.k_proj.weight", (256, 896), w)
            need(ck, p + "self_attn.v_proj.weight", (256, 896), w)
            need(ck, p + "self_attn.o_proj.weight", (896, 1792), w)
            need(ck, p + "self_attn.q_norm.weight", (128,), w)
            need(ck, p + "self_attn.k_norm.weight", (128,), w)
            need(ck, p + "mlp.gate_proj.weight", (3584, 896), w)
            need(ck, p + "mlp.up_proj.weight", (3584, 896), w)
            need(ck, p + "mlp.down_proj.weight", (896, 3584), w)
    allowed = ("encoder.", "decoder.")
    unknown = [k for k in ck.order if k not in REDAE_SKIP and not k.startswith(allowed)]
    if unknown:
        raise S.ConvertError(f"{w}: tensors with no counterpart: " + ", ".join(sorted(unknown)[:8]))


def model_kv(cfg: dict, rcfg: dict, variant: str, name: str, license_: str) -> dict:
    A = ARCH + "."
    kv = {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": license_,
        A + "variant": variant,
        A + "block_count": 28,
        A + "embedding_length": 2048,
        A + "feed_forward_length": 6144,
        A + "attention.head_count": 16,
        A + "attention.head_count_kv": 8,
        A + "attention.key_length": 128,
        A + "attention.value_length": 128,
        A + "attention.layer_norm_rms_epsilon": C.f32(1e-6),
        A + "context_length": 40960,
        A + "rope.freq_base": C.f32(1000000.0),
        A + "expert_count": 0,
        A + "vocab_size": VOCAB,
        A + "speech.output_sample_rate": 24000,
        A + "speech.latent_dim": 64,
        A + "speech.patch_size": 4,
        A + "speech.downsample_rate": 960,
        A + "speech.speaker_dim": 512 if variant == "base" else 0,
        A + "speech.speaker_encoder": variant == "base",
        A + "token.text_eot_id": 151677,
        A + "token.audio_sos_id": 151669,
        A + "token.image_pad_id": 151655,
        A + "token.video_pad_id": 151656,
        A + "token.sosp_id": 151669,
        A + "token.eosp_id": 151670,
        A + "config": compact(cfg),
        A + "redae_config": compact(rcfg),
    }
    return kv


def check_model_wrapper(cfg: dict, variant: str) -> None:
    want_arch = "FireRedTTS3BaseCore" if variant == "base" else "FireRedTTS3InstructCore"
    if cfg.get("architectures") != [want_arch]:
        raise S.ConvertError(f"config.json: architectures {cfg.get('architectures')!r}, expected {want_arch}")


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    d = pathlib.Path(a.checkpoint)
    try:
        variant, variant_dir, redae_dir, campp_dir, tok_dir = locate(d)
        ck = Checkpoint(variant_dir)
        rck = Checkpoint(redae_dir)
        check_model_wrapper(ck.config, variant)
        check_common(ck.config, variant)
        check_redae(rck.config, rck)
        norm = canonical_names(variant, ck, die)
        ck_canon = {n: ck.t[orig] for n, _, orig in norm}
        names = set(ck_canon)

        class CView:
            def __init__(self):
                self.config = ck.config
                self.t = ck_canon
                self.order = [n for n, _, _ in norm]
        check_model(variant, CView(), names)
        red_names = {n for n in rck.order if n not in REDAE_SKIP}
        # Rewrite redae view without unused embeddings; shape checks use the full header.
        rck_names = {n: rck.t[n] for n in red_names}
        class RView:
            def __init__(self, t):
                self.config = rck.config
                self.t = t
                self.order = [n for n in rck.order if n in t]
        check_redae(rck.config, RView(rck_names))
        lic = C.front_matter(d / "README.md").get("license", "apache-2.0")
        if not (d / "README.md").is_file() and (variant_dir.parent / "README.md").is_file():
            lic = C.front_matter(variant_dir.parent / "README.md").get("license", lic)
        label = "FireRedTTS3-Base" if variant == "base" else "FireRedTTS3-Instruct"
        name = getattr(a, "name", None) or label
        kv = model_kv(ck.config, rck.config, variant, name, lic)
        kv.update(text_tokenizer_kv(tok_dir, VOCAB))
    except (S.ConvertError, OSError, ValueError, KeyError, json.JSONDecodeError) as e:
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
            parts, names_out, tens = [], [], {}
            sources = []
            for shard in ck.shards:
                sources.append({"path": shard.name, "size": shard.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(shard)})
            for shard in rck.shards:
                sources.append({"path": "redae/" + shard.name, "size": shard.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(shard)})
            for f in ("config.json",):
                q = variant_dir / f
                if q.is_file():
                    sources.append({"path": f, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})
                q = redae_dir / f
                if q.is_file():
                    sources.append({"path": "redae/" + f, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})
            for f in ("tokenizer.json", "tokenizer_config.json"):
                q = tok_dir / f
                if q.is_file():
                    sources.append({"path": "text_tokenizer/" + f, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})

            def add_tensor(name, src, off, dt, shape, nb, source_label):
                if nb != int(np.prod(shape)) * {"F32": 4, "F16": 2, "BF16": 2}[dt]:
                    raise S.ConvertError(f"{name}: byte length does not match shape")
                if dt not in TYPE_ID:
                    raise S.ConvertError(f"{name}: unsupported dtype {dt}")
                parts.append((str(src), off, nb))
                names_out.append(name)
                tens[name] = {"type": dt, "type_id": TYPE_ID[dt],
                              "shape": [int(x) for x in reversed(shape)], "bytes": nb,
                              "source": source_label}

            bf_spool_path = tmp / "autocast_bf16.bin"
            with open(bf_spool_path, "wb") as bf_spool:
                for name, (p, off, dt, shape, nb), orig in norm:
                    if autocast_weight(name):
                        sp, so, sb = write_bf16(p, off, nb, bf_spool, die)
                        add_tensor(name, sp, so, "BF16", shape, sb, "model.safetensors (BF16 autocast weight)")
                    else:
                        add_tensor(name, p, off, dt, shape, nb, "model.safetensors")
                for n in rck.order:
                    if n in REDAE_SKIP:
                        continue
                    p, off, dt, shape, nb = rck.t[n]
                    if autocast_weight(n):
                        sp, so, sb = write_bf16(p, off, nb, bf_spool, die)
                        add_tensor(n, sp, so, "BF16", shape, sb, "redae/model.safetensors (BF16 autocast weight)")
                    else:
                        add_tensor(n, p, off, dt, shape, nb, "redae/model.safetensors")
            cam_count = 0
            if variant == "base":
                cam = campp_dir / "campplus_voxceleb.bin"
                sources.append({"path": "campp/campplus_voxceleb.bin", "size": cam.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(cam)})
                extra = torch_zip_parts(cam, tmp / "campplus.f32")
                for n, (p, off, nb, shape) in extra.items():
                    add_tensor(n, p, off, "F32", shape, nb, "campp/campplus_voxceleb.bin")
                    cam_count += 1
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for n, off in zip(names_out, offs):
                tens[n]["offset"] = off
            extra = {
                "fireredtts3": {
                    "variant": variant,
                    "speaker_encoder": cam_count > 0,
                    "speaker_encoder_tensors": cam_count,
                    "sample_rate": 24000,
                    "latent_dim": 64,
                    "source": "model.safetensors, redae/model.safetensors and campplus_voxceleb.bin: F32, with autocast linear weights rounded once to BF16",
                },
            }
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache License 2.0" if lic.lower() == "apache-2.0" else lic},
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
