"""A Fish Drama 3 pack (fish_omni; its backbone is the Qwen3.5-35B-A3B family, text model_type fish_omni_text)
from the HF checkpoint, for tools/convert/convert.py.

The backbone follows checkpoint_qwen35moe's plan: Drama 3's checkpoint keeps the Qwen3.5-family tensor names
(`model.language_model.layers.N.*`, GDN and gated attention, the router and the gated shared expert), so the
dense rules and the MoE rules apply unchanged. What differs, and what this plan adds:

  experts             the 40 layers' 256 routed experts, MXFP8 (type 46), rounded once from the checkpoint's
                      block-FP8 E4M3 codes dequantized by their 128x128 F32 block scales (checkpoint_experts)
  experts.layout      the layer layout text
  audio_tower         the shared enrichment layers, the codebook layers, their heads and the codebook embedding
                      (`audio_decoder*` tensors), raw as stored (BF16 / F32), in the checkpoint's tensor order
  audio_tower.index   every audio_tower tensor's name, dtype, shape, offset and bytes, as JSON
  codec               the Fish DAC encoder/decoder, from a .npz dump of the checkpoint's codec.pth
                      (--codec-npz): F32 as stored, BF16 as its uint16 view, bools as uint8
  codec.index         the same index for codec
  meta                plus the fishdrama3.audio.* geometry and the token ids the voice loop needs

The pack carries no vision sections and no drafter: Drama 3's own MTP is the audio head above, not a text
drafter, and the backbone has no hyper-connections, PLE or indexer.

Needs numpy. Build it with:
  python3 tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --codec-npz CODEC.NPZ --out PACK.basalt
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

import checkpoint as C
import checkpoint_experts as CE
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

ARCH = "fishdrama3"

# the .npz dump records a BF16 tensor as its uint16 view; the engine reads it back as BF16
_RAW_DT = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F8_E4M3": "u1", "BOOL": "u1", "U8": "u1", "I64": "<i8", "I32": "<i4"}

_CODEC_NPZ: pathlib.Path | None = None
_MXFP8 = False


class FishDrama3Plan(M.MoePlan):
    ARCH = ARCH
    TEXT_TYPE = "fish_omni_text"
    # Drama 3 has no text MTP drafter: the base plan's mtp.* globals would fail the completeness check
    GLOBALS = {k: v for k, v in Q.GLOBAL.items() if not k.startswith("mtp.")}

    def keys(self, ck):
        """The backbone's tensors only: the voice parts get sections of their own."""
        return [k for k in super().keys(ck) if not k.startswith("audio_")]

    def __init__(self, ck, head=None):
        """MoePlan's init insists the one-by-one experts are BF16 and sizes NVFP4 blobs; Drama 3's experts are
        block-FP8 and go to MXFP8 through checkpoint_experts, so only the Qwen3.5 half of the init runs."""
        tc = ck.text
        self.ck = ck
        self.experts = {}
        self.n_expert, self.ff, self.hidden = int(tc["num_experts"]), int(tc["moe_intermediate_size"]), int(tc["hidden_size"])
        if int(tc["num_experts_per_tok"]) > self.n_expert or int(tc.get("shared_expert_intermediate_size", 0)) != self.ff:
            raise S.ConvertError("config.json: the routed and shared experts differ in width, which the pack does not hold")
        self.n_layers = int(tc["num_hidden_layers"])
        # the base plan's NVFP4 blob geometry (its write_sections reads self.blob/self.pad when --experts-mxfp8 is off)
        if self.ff % 64 or self.hidden % 64:
            raise S.ConvertError("NVFP4 expert rows must be whole 64-value blocks")
        mats = (self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in mats) + S.NVFP4_TAIL
        self.blob = -(-raw // M.BLOB_ALIGN) * M.BLOB_ALIGN
        self.pad = self.blob - raw
        Q.Plan.__init__(self, ck, head)

    def make_kv(self, name):
        # MoePlan.make_kv hardcodes its own module's ARCH; rebuild the same keys under fishdrama3
        kv = Q.model_kv(self.ck, name, ARCH)
        A = ARCH + "."
        kv.pop(A + "feed_forward_length", None)
        tc, c = self.ck.text, self.ck.config
        kv.update({
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(tc["num_experts_per_tok"]),
            A + "expert_feed_forward_length": self.ff,
            A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
        })
        adc = c.get("audio_decoder_config") or {}
        shared = len({k.split(".")[2] for k in self.ck.t if k.startswith("audio_decoder_mtp_shared.layers.")})
        codebook = len({k.split(".")[2] for k in self.ck.t if k.startswith("audio_decoder_mtp.layers.")})
        # Tower geometry the voice loop needs (FishOmniAudioDecoder / TowerAttention). residual_codebook
        # is the codec residual width; reference sampling clamps residual heads to it (tower.py).
        kv.update({
            A + "vocab": int(tc["vocab_size"]),
            A + "audio.sample_rate": 44100,
            A + "audio.frame_samples": 2048,
            A + "audio.num_codebooks": int(adc.get("num_codebooks", 10)),
            A + "audio.shared_layers": shared,
            A + "audio.codebook_layers": codebook,
            A + "audio.dim": int(adc.get("dim", adc.get("text_dim", 2048))),
            A + "audio.text_dim": int(adc.get("text_dim", 2048)),
            A + "audio.hidden_dim": int(adc.get("audio_hidden_dim", 4096)),
            A + "audio.intermediate_size": int(adc.get("intermediate_size", 6144)),
            A + "audio.n_head": int(adc.get("n_head", 16)),
            A + "audio.n_local_heads": int(adc.get("n_local_heads", 2)),
            A + "audio.head_dim": int(adc.get("head_dim", 256)),
            A + "audio.rope_base": C.f32(adc.get("rope_base", 10_000_000.0)),
            A + "audio.rotary_percent": C.f32(adc.get("rotary_percent", 0.25)),
            A + "audio.norm_eps": C.f32(adc.get("norm_eps", 1e-6)),
            A + "audio.codebook_vocab": int(adc.get("vocab_size", 4096)),
            A + "audio.residual_codebook": 1024,
            A + "audio.vq_backbone_codebooks": int(adc.get("vq_backbone_codebooks", 1)),
            A + "audio.semantic_start_token": int(c.get("semantic_start_token_id", 0)),
            A + "audio.semantic_end_token": int(c.get("semantic_end_token_id", 0)),
            A + "audio.pad_token": int(c.get("audio_pad_token_id", 0)),
            A + "audio.eos_token": int(c.get("eos_token_id", 0)),
        })
        return kv

    # ---- the raw sections: streamed one tensor at a time, so memory stays O(one tensor)

    def _tower(self):
        """(total, generator of each audio tensor's raw bytes, index list). The sizes live in ck.t, so the
        section total is known before a single byte is read."""
        keys = [k for k in self.ck.order if k.startswith("audio_")]
        tensors = []

        def gen():
            off = 0
            for k in keys:
                path, o, dt, shape, nb = self.ck.t[k][:5]
                data = np.fromfile(str(path), dtype=_RAW_DT[dt], count=nb // np.dtype(_RAW_DT[dt]).itemsize,
                                   offset=o).tobytes()
                tensors.append({"name": k, "dtype": dt, "shape": [int(x) for x in shape],
                                "offset": off, "bytes": len(data)})
                off += len(data)
                yield data

        return sum(self.ck.t[k][4] for k in keys), gen(), tensors

    def _codec(self):
        """(total, generator, index list) from the npz dump: one pass records the shapes and sizes, a second
        streams the arrays one at a time."""
        if _CODEC_NPZ is None or not _CODEC_NPZ.is_file():
            raise S.ConvertError(f"--codec-npz: missing {_CODEC_NPZ}")
        keys = []
        with np.load(_CODEC_NPZ) as z:
            for k in z.files:
                a = z[k]
                dt = "BOOL" if a.dtype == np.bool_ else ("BF16" if a.dtype == np.uint16 else "F32")
                keys.append((k, dt, [int(x) for x in a.shape], a.nbytes))
        tensors = []

        def gen():
            off = 0
            with np.load(_CODEC_NPZ) as z:
                for k, dt, shape, nb in keys:
                    a = np.ascontiguousarray(z[k])
                    tensors.append({"name": k, "dtype": dt, "shape": shape, "offset": off, "bytes": nb})
                    off += nb
                    yield a.tobytes()

        return sum(x[3] for x in keys), gen(), tensors

    def write_sections(self, job, w, pool):
        extra = {}
        # 1) the routed experts: MXFP8 when --experts-mxfp8 named the layers, else the base plan's NVFP4 blobs
        if _MXFP8:
            em = CE.ExpertsMxfp8(self.ck, list(range(self.n_layers)))

            def jobs():
                for l in range(self.n_layers):
                    layer = em.entries[l]
                    for s in range(0, em.n_expert, em.GROUP):
                        yield layer[s:s + em.GROUP]

            def gen():
                for b in S.bounded_imap(pool, CE._mxfp8_expert_job, jobs(), 16):
                    if isinstance(b, str):
                        raise S.ConvertError(f"experts: {b}")
                    yield b

            job.chunks("experts", gen(), em.total)
            if w.entries[-1][2] != em.total:
                raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {em.total} planned")
            job.bytes("experts.layout", em.layout_text())
            extra["experts"] = {
                "format": "mxfp8", "count": em.n_expert, "used": int(self.ck.text["num_experts_per_tok"]),
                "hidden": em.h, "ff": em.ff, "blob_bytes": em.blob, "layers": self.n_layers,
                "source": em.repack_text() + "; the source matrices are the checkpoint's block-FP8 E4M3 codes, "
                          "dequantized by their 128x128 F32 block scales before rounding",
            }
        else:
            # NVFP4 experts: the base plan's blob geometry (MMQ strides them in whole 36-byte blocks, 16-byte
            # aligned), rounded once from the checkpoint's block-FP8 codes through checkpoint_experts
            ce = CE.CheckpointExperts(self.ck)
            raw = ce.blob

            def gen():
                for b in ce.chunks(pool, 8, 32):
                    for i in range(0, len(b), raw):
                        yield b[i:i + raw] + bytes(self.pad)

            total = self.n_layers * self.n_expert * self.blob
            rows = [(l, S.NVFP4, S.NVFP4, i * self.n_expert * self.blob, self.blob)
                    for i, l in enumerate(range(self.n_layers))]
            job.chunks("experts", gen(), total)
            if w.entries[-1][2] != total:
                raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {total} planned")
            job.bytes("experts.layout", S.nvfp4_layout_text(self.n_expert, total, rows))
            extra["experts"] = {
                "format": "nvfp4", "count": self.n_expert, "used": int(self.ck.text["num_experts_per_tok"]),
                "hidden": self.hidden, "ff": self.ff, "blob_bytes": self.blob, "layers": self.n_layers,
                "source": ce.repack_text() + "; the source matrices are the checkpoint's block-FP8 E4M3 codes, "
                          "dequantized by their 128x128 F32 block scales before rounding",
            }
        # 2) the audio tower: streamed, raw as stored, in the checkpoint's tensor order
        total, gen, tensors = self._tower()
        job.chunks("audio_tower", gen, total)
        if w.entries[-1][2] != total:
            raise S.ConvertError(f"audio_tower: {w.entries[-1][2]} bytes written, {total} planned")
        job.bytes("audio_tower.index",
                  json.dumps({"format": "raw", "tensors": tensors}, separators=(",", ":")).encode("utf-8"))
        extra["audio_tower"] = {"tensors": len(tensors),
                                "source": "the checkpoint's audio_decoder* tensors, raw as stored"}
        # 3) the DAC codec from its npz dump
        total, gen, tensors = self._codec()
        job.chunks("codec", gen, total)
        if w.entries[-1][2] != total:
            raise S.ConvertError(f"codec: {w.entries[-1][2]} bytes written, {total} planned")
        job.bytes("codec.index",
                  json.dumps({"format": "raw", "tensors": tensors}, separators=(",", ":")).encode("utf-8"))
        extra["codec"] = {"tensors": len(tensors),
                          "source": f"{_CODEC_NPZ.name}: a torch dump of the checkpoint's codec.pth; "
                                    "BF16 tensors are stored as their uint16 view"}
        return extra


def build(a, Job, fingerprint, die) -> None:
    global _CODEC_NPZ, _MXFP8
    if not getattr(a, "name", None):
        a.name = "Fish Drama 3 MXFP8" if getattr(a, "experts_mxfp8", None) else "Fish Drama 3 NVFP4"
    _CODEC_NPZ = pathlib.Path(a.codec_npz) if getattr(a, "codec_npz", None) else None
    _MXFP8 = bool(getattr(a, "experts_mxfp8", None))
    Q.build(a, Job, fingerprint, die, FishDrama3Plan)
