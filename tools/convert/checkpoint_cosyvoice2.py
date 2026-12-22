"""A CosyVoice2 pack (cosyvoice2: a Qwen2-0.5B text LM emitting speech tokens, a SANM speech tokenizer and a CAM++
speaker encoder over the prompt audio, a conformer-conditioned conditional flow-matching mel decoder and a HiFT
sine-vocoder) straight from the released PyTorch checkpoint, for tools/convert/convert.py.

Sections:
  gguf       every F32 tensor of llm.pt / flow.pt / hift.pt with the release names folded to the engine's (weight_norm
             g/v pairs folded to the conv weight, the tied lm_head dropped), the speech tokenizer and speaker encoder
             initializers read straight out of the two ONNX files, and the fixed tables the frontend bakes (CFM noise,
             the whisper-128 and matcha-80 mel bases, the hann windows) plus the preset speakers of spk2info.pt.
  tokenizer/*, meta
             the Qwen2 BPE of CosyVoice-BlankEN/tokenizer.json plus the metadata: the geometry, the token ids, the
             sampling constants and the speaker name table.

The checkpoint DIR is a CosyVoice2 release directory (cosyvoice2.yaml, llm.pt, flow.pt, hift.pt, spk2info.pt,
speech_tokenizer_v2.onnx, campplus.onnx, CosyVoice-BlankEN/). The fixed tables are read from the repository's golden
directory (tests/models/cosyvoice2/golden), which the reference harness produced. Needs numpy. Build it with:

    python3 tools/convert/convert.py --checkpoint COSYVOICE2_DIR --out cosyvoice2.basalt
"""
import builtins as builtins_
import collections
import io
import json
import pathlib
import pickle
import struct
import tempfile
import time
import zipfile

import numpy as np

import checkpoint as C
import model_sections as S
from model_file import TENSOR_ALIGN

ARCH = "cosyvoice2"
TYPE_ID = {"F32": 0, "I32": 1}
GOLDEN = pathlib.Path(__file__).resolve().parents[2] / "tests" / "models" / "cosyvoice2" / "golden"

# the geometry of the released CosyVoice2-0.5B (cosyvoice2.yaml); a checkpoint whose tensors disagree fails the shape
# checks rather than producing a pack the engine misreads.
LM = dict(layers=24, hidden=896, heads=14, kv_heads=2, kv_dim=64, ffn=4864, text_vocab=151936, rope_theta=1e6,
          rms_eps=1e-6)
SPEECH = dict(speech_vocab=6564, token_size=6561, sos=0, task_id=1, eos=6561, stop=[6561, 6562, 6563],
              top_p=0.8, top_k=25, win_size=10, tau_infer=0.1)
FLOW = dict(mel=80, spk=192, emb=512, enc_hidden=512, enc_heads=8, enc_ffn=2048, enc_layers=6, up_layers=4,
            lookahead=3, upsample=2, est_chan=320, est_base=256, est_down=1, est_mid=12, est_up=1, est_attn=4,
            steps=10, cfg=0.7)
HIFT = dict(hop=480, rate=24000)
SANM = dict(dim=1280, heads=20, hd=64, layers=6, fsq_dim=8, fsq_levels=3, mel=128, nfft=400, sr=16000, pos=2048)
CAMPP = dict(dim=512)


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- torch zip -> numpy (no torch)

_STORAGE_DT = {"FloatStorage": np.float32, "IntStorage": np.int32, "LongStorage": np.int64,
               "DoubleStorage": np.float64}


def _torch_zip(path: pathlib.Path, die):
    """The object graph of a torch.save zip checkpoint: dense tensors rebuilt as numpy arrays, containers as-is."""
    class StorageRef:
        def __init__(self, dtype, key, size):
            self.dtype, self.key, self.size = dtype, key, size

    with zipfile.ZipFile(path) as z:
        pkl = next((n for n in z.namelist() if n.endswith("data.pkl")), None)
        if pkl is None:
            die(f"{path}: not a torch.save zip checkpoint")
        prefix = pkl[: -len("data.pkl")]
        blobs: dict[str, bytes] = {}

        def rebuild(storage, offset, size, stride, *_):
            if storage.dtype not in _STORAGE_DT:
                return None
            if storage.key not in blobs:
                blobs[storage.key] = z.read(prefix + "data/" + str(storage.key))
            dt = _STORAGE_DT[storage.dtype]
            raw = np.frombuffer(blobs[storage.key], dtype=dt, count=storage.size)
            shape = tuple(int(x) for x in size)
            if not shape:
                return raw[int(offset)]
            cont = tuple(int(x) for x in np.cumprod([1] + list(shape[::-1])[:-1])[::-1])
            stride_t = tuple(int(x) for x in stride)
            n = int(np.prod(shape))
            if stride_t != cont:
                grid = np.indices(shape).reshape(len(shape), -1)
                flat = np.zeros(grid.shape[1], dtype=np.int64)
                for ax, s in enumerate(stride_t):
                    flat += grid[ax] * s
                return raw[int(offset) + flat].reshape(shape).copy()
            return raw[offset:offset + n].reshape(shape).copy()

        class Unpickler(pickle.Unpickler):
            def find_class(self, mod, name):
                if mod == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return rebuild
                if mod == "torch._utils" and name == "_rebuild_parameter":
                    return lambda a, *_: a
                if mod == "torch" and name in _STORAGE_DT:
                    return name
                if mod == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if mod == "builtins" and hasattr(builtins_, name):
                    return getattr(builtins_, name)
                die(f"{path}: unsupported pickle class {mod}.{name}")

            def persistent_load(self, pid):
                _, dtype, key, _, size = pid
                return StorageRef(dtype, key, int(size))

        sd = Unpickler(io.BytesIO(z.read(pkl))).load()
    return sd


def torch_zip_arrays(path: pathlib.Path, die) -> dict:
    sd = _torch_zip(path, die)
    if not isinstance(sd, dict):
        die(f"{path}: checkpoint is not a tensor dict")
    return {k: v for k, v in sd.items() if isinstance(v, np.ndarray)}


# ---------------------------------------------------------------- ONNX -> numpy (no onnx)

# ONNX protobuf field numbers (onnx.onnx_ml_pb2); the message is walked by hand to keep the converter numpy-only.
_MP_GRAPH, _GP_NODE, _GP_INIT = 7, 1, 5
_NP_IN, _NP_NAME, _NP_OPT, _NP_ATTR = 1, 3, 4, 5
_AP_NAME, _AP_TYPE, _AP_T = 1, 20, 5
_TP_DIMS, _TP_DT, _TP_F4, _TP_I4, _TP_I8, _TP_NAME, _TP_RAW = 1, 2, 4, 5, 7, 8, 9
_ONNX_DT = {1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16, 6: np.int32, 7: np.int64,
            10: np.float16, 11: np.float64, 12: np.uint32, 13: np.uint64}


def _fields(buf: bytes):
    """(field number, wire type, value) of one protobuf message; varints as int, length-delimited as bytes."""
    i, n = 0, len(buf)
    while i < n:
        tag, sh = 0, 0
        while True:
            b = buf[i]
            i += 1
            tag |= (b & 0x7F) << sh
            sh += 7
            if not b & 0x80:
                break
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, sh = 0, 0
            while True:
                b = buf[i]
                i += 1
                v |= (b & 0x7F) << sh
                sh += 7
                if not b & 0x80:
                    break
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, sh = 0, 0
            while True:
                b = buf[i]
                i += 1
                ln |= (b & 0x7F) << sh
                sh += 7
                if not b & 0x80:
                    break
            v, i = buf[i:i + ln], i + ln
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise S.ConvertError(f"protobuf wire type {wt}")
        yield fn, wt, v


def _varints(buf: bytes):
    out, i, n = [], 0, len(buf)
    while i < n:
        v, sh = 0, 0
        while True:
            b = buf[i]
            i += 1
            v |= (b & 0x7F) << sh
            sh += 7
            if not b & 0x80:
                break
        out.append(v)
    return out


def _u64(v: int) -> int:  # int64 fields come back unsigned from the wire walk
    return v - (1 << 64) if v >= 1 << 63 else v


def _tensor_proto(buf: bytes):
    dims, dt, name, raw, f4, i4, i8 = [], 0, "", None, None, None, None
    for fn, wt, v in _fields(buf):
        if fn == _TP_DIMS:
            dims += [_u64(x) for x in _varints(v)] if wt == 2 else [_u64(v)]
        elif fn == _TP_DT:
            dt = v
        elif fn == _TP_NAME:
            name = v.decode("utf-8")
        elif fn == _TP_RAW:
            raw = v
        elif fn == _TP_F4:
            f4 = v
        elif fn == _TP_I4:
            i4 = v
        elif fn == _TP_I8:
            i8 = v
    npdt = _ONNX_DT.get(dt)
    if npdt is None:
        raise S.ConvertError(f"ONNX tensor {name!r}: data_type {dt}")
    a = np.frombuffer(raw, dtype=npdt) if raw is not None else \
        np.frombuffer(f4, dtype=np.float32) if f4 is not None else \
        np.frombuffer(i4, dtype=np.int32) if i4 is not None else \
        np.frombuffer(i8, dtype=np.int64) if i8 is not None else None
    if a is None:
        raise S.ConvertError(f"ONNX tensor {name!r}: no data")
    shape = [int(d) for d in dims]
    if a.size != (int(np.prod(shape)) if shape else 1):
        raise S.ConvertError(f"ONNX tensor {name!r}: {a.size} values, shape {shape}")
    return name, (a.reshape(shape) if shape else a)


def onnx_tensors(path: pathlib.Path):
    """(initializers, constants, consumers, node_count): the graph's named arrays, Constant-node tensors keyed by
    their node name, and initializer name -> consuming NodeProtos."""
    buf = path.read_bytes()
    graph = next((v for fn, _, v in _fields(buf) if fn == _MP_GRAPH), None)
    if graph is None:
        raise S.ConvertError(f"{path}: no graph")
    inits, consts, nodes = {}, {}, []
    for fn, _, v in _fields(graph):
        if fn == _GP_INIT:
            name, a = _tensor_proto(v)
            inits[name] = a
        elif fn == _GP_NODE:
            nodes.append(v)
    consumers: dict[str, list] = {}
    for node in nodes:
        for fn, _, v in _fields(node):
            if fn == _NP_IN:
                consumers.setdefault(v.decode("utf-8"), []).append(node)
        opt = name = None
        outs = []
        for fn, wt, v in _fields(node):
            if fn == _NP_OPT:
                opt = v.decode("utf-8")
            elif fn == _NP_NAME:
                name = v.decode("utf-8")
            elif fn == 2 and wt == 2:
                outs.append(v.decode("utf-8"))
        if opt == "Constant" and name and outs:
            for a in (v for fn, wt, v in _fields(node) if fn == _NP_ATTR):
                an, at, tv = "", 0, None
                for fn2, wt2, v2 in _fields(a):
                    if fn2 == _AP_NAME:
                        an = v2.decode("utf-8")
                    elif fn2 == _AP_TYPE:
                        at = v2
                    elif fn2 == _AP_T:
                        tv = v2
                if an == "value" and at == 4 and tv is not None:  # AttributeType.TENSOR
                    _, arr = _tensor_proto(tv)
                    consts[name] = (outs[0], arr)
    return inits, consts, consumers, len(nodes)


def semantic_names(inits: dict, consumers: dict, die) -> dict:
    """ONNX initializer name -> engine name. Names that are already module paths pass through; the exporter's
    'onnx::...' names take the module path of their single consumer node plus the input slot (1 -> weight,
    2 -> bias)."""
    out = {}
    for name in inits:
        if not name.startswith("onnx::"):
            out[name] = name
            continue
        feed = consumers.get(name, [])
        if len(feed) != 1:
            die(f"speech_tokenizer: {name} feeds {len(feed)} nodes; the converter expects one")
        node = feed[0]
        nname, ins, opt = None, [], None
        for fn, _, v in _fields(node):
            if fn == _NP_NAME:
                nname = v.decode("utf-8")
            elif fn == _NP_IN:
                ins.append(v.decode("utf-8"))
            elif fn == _NP_OPT:
                opt = v.decode("utf-8")
        parts = (nname or "").strip("/").split("/")
        mod = ".".join(parts[:-1]) if len(parts) > 1 else (parts[0] if parts else (opt or "n").lower())
        idx = ins.index(name)
        out[name] = f"{mod}." + {1: "weight", 2: "bias"}.get(idx, f"in{idx}")
    return out


# ---------------------------------------------------------------- pack build

def fold_weight_norm(t: dict, die) -> tuple[dict, int]:
    """hift.pt's weight_norm parametrizations: w = g * v / ||v|| over every axis but the output one (dim=0), in the
    release's F32, replacing the original0/original1 pair with '...weight'."""
    out, pairs = {}, {}
    for k, v in t.items():
        if ".parametrizations.weight.original" not in k:
            out[k] = v
            continue
        base = k[: -len(".parametrizations.weight.original0")]
        pairs.setdefault(base, {})[int(k[-1])] = v
    for base, p in pairs.items():
        if 0 not in p or 1 not in p:
            die(f"hift.pt: {base} has an incomplete weight_norm pair")
        g, v = np.ascontiguousarray(p[0], dtype=np.float32), np.ascontiguousarray(p[1], dtype=np.float32)
        if list(g.shape) != [v.shape[0]] + [1] * (v.ndim - 1):
            die(f"hift.pt: {base} g shape {list(g.shape)} vs v {list(v.shape)}")
        norm = np.sqrt((v * v).sum(axis=tuple(range(1, v.ndim)), keepdims=True))
        out[base + ".weight"] = (g * (v / norm)).astype(np.float32)
    return out, len(pairs)


def engine_tensors(raw: dict, die) -> dict:
    """The release tensors under the engine-facing names, every one checked against the geometry above."""
    llm, flow, hift = raw["llm"], raw["flow"], raw["hift"]
    out = {}

    def take(d, key, want, name):
        v = d.get(key)
        if v is None:
            die(f"missing {key}")
        if list(np.shape(v)) != list(want):
            die(f"{key}: shape {list(np.shape(v))}, expected {list(want)}")
        out[name] = v

    H = LM["hidden"]
    take(llm, "llm.model.model.embed_tokens.weight", (LM["text_vocab"], H), "lm.embed_tokens.weight")
    lh = llm.get("llm.model.lm_head.weight")
    if lh is None or not np.array_equal(lh, llm["llm.model.model.embed_tokens.weight"]):
        die("llm.model.lm_head.weight is not the tied embed_tokens, which the engine drops")
    take(llm, "llm.model.model.norm.weight", (H,), "lm.norm.weight")
    take(llm, "speech_embedding.weight", (SPEECH["speech_vocab"], H), "lm.speech_embedding.weight")
    take(llm, "llm_decoder.weight", (SPEECH["speech_vocab"], H), "lm.decoder.weight")
    take(llm, "llm_decoder.bias", (SPEECH["speech_vocab"],), "lm.decoder.bias")
    take(llm, "llm_embedding.weight", (2, H), "lm.task_embedding.weight")
    for i in range(LM["layers"]):
        p = f"llm.model.model.layers.{i}."
        e = f"lm.layers.{i}."
        take(llm, p + "input_layernorm.weight", (H,), e + "input_layernorm.weight")
        take(llm, p + "post_attention_layernorm.weight", (H,), e + "post_attention_layernorm.weight")
        take(llm, p + "self_attn.q_proj.weight", (LM["heads"] * LM["kv_dim"], H), e + "self_attn.q_proj.weight")
        take(llm, p + "self_attn.q_proj.bias", (LM["heads"] * LM["kv_dim"],), e + "self_attn.q_proj.bias")
        for nm in ("k", "v"):
            take(llm, p + f"self_attn.{nm}_proj.weight", (LM["kv_heads"] * LM["kv_dim"], H), e + f"self_attn.{nm}_proj.weight")
            take(llm, p + f"self_attn.{nm}_proj.bias", (LM["kv_heads"] * LM["kv_dim"],), e + f"self_attn.{nm}_proj.bias")
        take(llm, p + "self_attn.o_proj.weight", (H, LM["heads"] * LM["kv_dim"]), e + "self_attn.o_proj.weight")
        for nm, sh in (("gate_proj", (LM["ffn"], H)), ("up_proj", (LM["ffn"], H)), ("down_proj", (H, LM["ffn"]))):
            take(llm, p + f"mlp.{nm}.weight", sh, e + f"mlp.{nm}.weight")
    E, M = FLOW["emb"], FLOW["mel"]
    take(flow, "input_embedding.weight", (SPEECH["token_size"], E), "flow.input_embedding.weight")
    take(flow, "spk_embed_affine_layer.weight", (M, FLOW["spk"]), "flow.spk_embed_affine_layer.weight")
    take(flow, "spk_embed_affine_layer.bias", (M,), "flow.spk_embed_affine_layer.bias")
    take(flow, "encoder_proj.weight", (M, E), "flow.encoder_proj.weight")
    take(flow, "encoder_proj.bias", (M,), "flow.encoder_proj.bias")
    def count(prefix):
        return len({k[len(prefix):].split(".")[0] for k in flow if k.startswith(prefix)})
    want = {"encoder.encoders.": FLOW["enc_layers"], "encoder.up_encoders.": FLOW["up_layers"],
            "decoder.estimator.down_blocks.": FLOW["est_down"], "decoder.estimator.mid_blocks.": FLOW["est_mid"],
            "decoder.estimator.up_blocks.": FLOW["est_up"]}
    for prefix, n in want.items():
        if count(prefix) != n:
            die(f"flow.pt: {prefix} holds {count(prefix)} stages, expected {n}")
    for prefix in want:
        if prefix.startswith("decoder."):
            for i in range(n if False else count(prefix)):
                if count(prefix + str(i) + ".1.") != FLOW["est_attn"]:
                    die(f"flow.pt: {prefix}{i}.1 holds {count(prefix + str(i) + '.1.')} attention layers, "
                        f"expected {FLOW['est_attn']}")
    for k, v in flow.items():
        if k.startswith(("encoder.", "decoder.")):
            out["flow." + k] = v
    for k, v in hift.items():
        out["hift." + k] = v
    return out


def sanm_tensors(path: pathlib.Path, die) -> dict:
    """speech_tokenizer_v2.onnx: every initializer under its semantic name, the two rotary position tables found by
    their row-0 spelling (cos(0) = 1, sin(0) = 0), and every other constant checked to be small shape/FSQ data the
    engine hardcodes (levels = 3, dim = 8, codebook 3**i, bound 0.999)."""
    inits, consts, consumers, nodes = onnx_tensors(path)
    names = semantic_names(inits, consumers, die)
    out, cos, sin = {}, None, None

    def take_table(v):
        nonlocal cos, sin
        if v.dtype == np.float32 and list(v.shape) == [SANM["pos"], SANM["hd"]]:
            if cos is None and np.allclose(v[0], 1.0, atol=1e-5):
                cos = v
                return True
            if sin is None and np.allclose(v[0], 0.0, atol=1e-5):
                sin = v
                return True
        return False

    for k, v in inits.items():
        if take_table(v):
            continue
        if v.dtype != np.float32:
            if v.size <= 8:
                continue       # small integer shape/loop scalars; the engine hardcodes them
            die(f"speech_tokenizer_v2.onnx: initializer {k} is {v.dtype} {list(v.shape)}")
        out["sanm." + names[k]] = v
    for name, (src, arr) in consts.items():
        if take_table(arr):
            continue
        if arr.size > 8:
            die(f"speech_tokenizer_v2.onnx: constant {name} {arr.shape} {arr.dtype} is not a rotary table")
        # size <= 8: shape/loop scalars and the FSQ vectors (zeros, 0.999 bound, ones, 3**i codebook)
    if cos is None or sin is None:
        die("speech_tokenizer_v2.onnx: the [2048, 64] rotary cos/sin tables were not both found")
    out["sanm.rotary.cos"], out["sanm.rotary.sin"] = cos, sin
    return out


def read_bakes(die) -> dict:
    """The fixed frontend tables from the repository's golden directory, at their checked shapes."""
    out = {}
    for f, name, shape in (("flow_rand_noise.f32.bin", "bake.cfm_noise", (FLOW["mel"], 15000)),
                           ("frontend_whisper_mel.f32.bin", "bake.whisper_mel", (SANM["mel"], SANM["nfft"] // 2 + 1)),
                           ("frontend_matcha_mel.f32.bin", "bake.matcha_mel", (FLOW["mel"], 1920 // 2 + 1)),
                           ("window_hann400.f32.bin", "bake.hann400", (SANM["nfft"],)),
                           ("window_hann1920.f32.bin", "bake.hann1920", (1920,))):
        p = GOLDEN / f
        if not p.is_file():
            die(f"{p} is missing; the pack bakes the reference tables from the golden directory")
        a = np.fromfile(p, dtype=np.float32)
        if a.size != int(np.prod(shape)):
            die(f"{f}: {a.size} values, expected {int(np.prod(shape))}")
        out[name] = a.reshape(shape)
    return out


def tokenizer_kv(d: pathlib.Path, n_vocab: int) -> dict:
    """The release's Qwen2 BPE (tokenizer.json at the release root) as the engine's BPE tables: the qwen2 split,
    NFC, byte-alphabet-free token spellings (the HF vocab is already byte-level). No speech special tokens are
    appended -- CosyVoice2's speech tokens live in speech_embedding/llm_decoder, not in the text vocab."""
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model") or {}
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: model type {model.get('type')!r}, expected BPE")
    pre = tj.get("pre_tokenizer") or {}
    splits = [p.get("pattern", {}).get("Regex") for p in pre.get("pretokenizers", [])
              if p.get("type") == "Split"] if pre.get("type") == "Sequence" else []
    if pre.get("type") == "Split":
        splits = [pre.get("pattern", {}).get("Regex")]
    from tokenizer import QWEN2_PATTERN
    if splits != [QWEN2_PATTERN]:
        raise S.ConvertError("tokenizer.json: the pre-tokenizer is not the qwen2 split")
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
            types.append(C.UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            types.append(C.CONTROL if added[i].get("special") else C.USER_DEFINED)
        else:
            types.append(C.NORMAL)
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
    for name, key in (("eos", "eos_token"), ("padding", "pad_token"), ("bos", "bos_token"), ("unk", "unk_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{name}_token_id"] = int(v)
    return kv


def model_kv(tok_vocab: int, name: str, license_: str) -> dict:
    A = ARCH + "."
    return {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": license_,
        A + "block_count": LM["layers"],
        A + "embedding_length": LM["hidden"],
        A + "feed_forward_length": LM["ffn"],
        A + "attention.head_count": LM["heads"],
        A + "attention.head_count_kv": LM["kv_heads"],
        A + "attention.key_length": LM["kv_dim"],
        A + "attention.value_length": LM["kv_dim"],
        A + "attention.layer_norm_rms_epsilon": C.f32(LM["rms_eps"]),
        A + "rope.freq_base": C.f32(LM["rope_theta"]),
        A + "vocab_size": LM["text_vocab"],
        A + "speech_vocab": SPEECH["speech_vocab"],
        A + "token_size": SPEECH["token_size"],
        A + "token.sos": SPEECH["sos"],
        A + "token.task_id": SPEECH["task_id"],
        A + "token.eos": SPEECH["eos"],
        A + "token.stop": list(SPEECH["stop"]),
        A + "sampling.top_p": C.f32(SPEECH["top_p"]),
        A + "sampling.top_k": SPEECH["top_k"],
        A + "sampling.win_size": SPEECH["win_size"],
        A + "sampling.tau": C.f32(SPEECH["tau_infer"]),
        A + "speech.output_sample_rate": HIFT["rate"],
        A + "speech.encode_sample_rate": SANM["sr"],
        A + "speech.hop": HIFT["hop"],
        A + "flow.mel": FLOW["mel"],
        A + "flow.emb": FLOW["emb"],
        A + "flow.enc_hidden": FLOW["enc_hidden"],
        A + "flow.enc_heads": FLOW["enc_heads"],
        A + "flow.enc_ffn": FLOW["enc_ffn"],
        A + "flow.enc_layers": FLOW["enc_layers"],
        A + "flow.up_layers": FLOW["up_layers"],
        A + "flow.pre_lookahead": FLOW["lookahead"],
        A + "flow.upsample": FLOW["upsample"],
        A + "flow.est_chan": FLOW["est_chan"],
        A + "flow.est_base": FLOW["est_base"],
        A + "flow.est_down": FLOW["est_down"],
        A + "flow.est_mid": FLOW["est_mid"],
        A + "flow.est_up": FLOW["est_up"],
        A + "flow.est_attn": FLOW["est_attn"],
        A + "flow.steps": FLOW["steps"],
        A + "flow.cfg_rate": C.f32(FLOW["cfg"]),
        A + "sanm.dim": SANM["dim"],
        A + "sanm.heads": SANM["heads"],
        A + "sanm.head_dim": SANM["hd"],
        A + "sanm.layers": SANM["layers"],
        A + "sanm.fsq_dim": SANM["fsq_dim"],
        A + "sanm.fsq_levels": SANM["fsq_levels"],
        A + "campp.dim": CAMPP["dim"],
    }


def detect(d: pathlib.Path) -> bool:
    """True when d is a CosyVoice2 release directory."""
    return (d / "cosyvoice2.yaml").is_file() and (d / "llm.pt").is_file() and (d / "hift.pt").is_file() \
        and (d / "speech_tokenizer_v2.onnx").is_file()


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
        return
    d = pathlib.Path(a.checkpoint)
    tensors: dict[str, np.ndarray] = {}
    try:
        for f in ("cosyvoice2.yaml", "llm.pt", "flow.pt", "hift.pt", "speech_tokenizer_v2.onnx", "campplus.onnx",
                  "tokenizer.json", "tokenizer_config.json"):
            if not (d / f).is_file():
                raise S.ConvertError(f"{d}: missing {f}")
        raw = {"llm": torch_zip_arrays(d / "llm.pt", die), "flow": torch_zip_arrays(d / "flow.pt", die)}
        hift, folded = fold_weight_norm(torch_zip_arrays(d / "hift.pt", die), die)
        raw["hift"] = hift
        tensors.update(engine_tensors(raw, die))
        tensors.update(sanm_tensors(d / "speech_tokenizer_v2.onnx", die))
        cam_i, cam_c, _, _ = onnx_tensors(d / "campplus.onnx")
        for name, (src, arr) in cam_c.items():
            cam_i.setdefault(name, arr)
        for k, v in cam_i.items():
            if v.dtype != np.float32:
                if v.size <= 8:
                    continue       # scalar shape constants; the engine hardcodes them
                raise S.ConvertError(f"campplus.onnx: {k} is {v.dtype} {list(v.shape)}, expected float32")
            tensors["campp." + k] = v
        tensors.update(read_bakes(die))
        spk = []
        spk_path = d / "spk2info.pt"
        if spk_path.is_file():
            sd = _torch_zip(spk_path, die)
            for i, key in enumerate(sorted(sd)):
                ent = sd[key]
                if not isinstance(ent, dict) or not all(isinstance(v, np.ndarray) for v in ent.values()):
                    raise S.ConvertError(f"spk2info.pt: {key} is not a tensor dict")
                spk.append({"name": key, "index": i})
                for k2, v in ent.items():
                    v = v.astype(np.int32) if v.dtype == np.int64 else v
                    tensors[f"spk.{i}.{k2}"] = np.ascontiguousarray(v)
        kv = tokenizer_kv(d, LM["text_vocab"])
        kv.update(model_kv(LM["text_vocab"], getattr(a, "name", None) or "CosyVoice2-0.5B", "apache-2.0"))
    except (S.ConvertError, OSError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as e:
        die(str(e))
        return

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
            t0 = time.time()
            sources = []
            for f in ("cosyvoice2.yaml", "llm.pt", "flow.pt", "hift.pt", "spk2info.pt",
                      "speech_tokenizer_v2.onnx", "campplus.onnx", "tokenizer.json"):
                q = d / f
                if q.is_file():
                    sources.append({"path": f, "size": q.stat().st_size,
                                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(q)})
            spool = tmp / "tensors.bin"
            parts, names_out, tens = [], [], {}
            with open(spool, "wb") as f:
                for name, arr in tensors.items():
                    dt = {np.dtype(np.float32): "F32", np.dtype(np.int32): "I32"}.get(arr.dtype)
                    if dt not in TYPE_ID:
                        raise S.ConvertError(f"{name}: dtype {arr.dtype} is not storable")
                    arr = np.ascontiguousarray(arr)
                    parts.append((str(spool), f.tell(), int(arr.nbytes)))
                    f.write(arr.tobytes(order="C"))
                    names_out.append(name)
                    tens[name] = {"type": dt, "type_id": TYPE_ID[dt], "shape": [int(x) for x in reversed(arr.shape)],
                                  "bytes": int(arr.nbytes)}
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            for n, off in zip(names_out, offs):
                tens[n]["offset"] = off
            meta = {
                "format": "basalt", "version": 2, "name": kv["general.name"], "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache License 2.0"},
                "cosyvoice2": {
                    "folded_weight_norm": folded,
                    "speakers": spk,
                    "source": ("llm/flow/hift .pt (F32 as released; weight_norm pairs folded, tied lm_head dropped); "
                               "speech_tokenizer_v2.onnx and campplus.onnx initializers; the CFM noise and the mel "
                               "tables baked from tests/models/cosyvoice2/golden"),
                },
            }
            job.bytes("meta", compact(meta).encode("utf-8"))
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
    if not ok:
        return
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
