"""checkpoint_fireredtts3.py on synthetic FireRedTTS3 inputs.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_fireredtts3.py'"""
import json
import pickle
import sys
import tempfile
import types
import unittest
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_fireredtts3 as F  # noqa: E402
import model_sections as S  # noqa: E402
from tokenizer import QWEN2_PATTERN  # noqa: E402


def small_tokenizer(d: Path):
    vocab = {"a": 0, "b": 1, "ab": 2}
    added = []
    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] + [f"<|t{i}|>" for i in range(3, 26)]
    names[12] = "<|image_pad|>"   # id 151655
    names[13] = "<|video_pad|>"   # id 151656
    for i, name in enumerate(names):
        added.append({"id": 151643 + i, "content": name, "special": name.startswith("<|"), })
    tj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]]},
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [{"type": "Split", "pattern": {"Regex": QWEN2_PATTERN}, "behavior": "Isolated"}],
        },
        "normalizer": {"type": "NFC"},
    }
    (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None, "add_bos_token": False,
    }), encoding="utf-8")


class FireRedTTS3CheckpointTest(unittest.TestCase):
    def test_text_tokenizer_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_tokenizer(d)
            kv = F.text_tokenizer_kv(d, F.VOCAB)
            toks = kv["tokenizer.ggml.tokens"]
            types_ = kv["tokenizer.ggml.token_type"]
            self.assertEqual(len(toks), F.VOCAB)
            self.assertEqual(kv["tokenizer.ggml.model"], "gpt2")
            self.assertEqual(kv["tokenizer.ggml.pre"], "qwen2")
            self.assertEqual(kv["tokenizer.ggml.normalizer"], "nfc")
            self.assertEqual(kv["tokenizer.ggml.merges"], ["a b"])
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 151645)
            self.assertEqual(kv["tokenizer.ggml.padding_token_id"], 151643)
            self.assertNotIn("tokenizer.ggml.bos_token_id", kv)
            # 151643..151668 were the 26 existing added tokens; speech tokens start at 151669.
            self.assertEqual(toks[151643], "<|endoftext|>")
            self.assertEqual(toks[151669], "<|sosp|>")
            self.assertEqual(toks[151676], "<|sot|>")
            self.assertEqual(toks[151677], "<|eot|>")
            self.assertEqual(toks[151921], "<|edit|>")
            self.assertEqual(toks[151923], "<|end_edit|>")
            self.assertEqual(toks[151655], "<|image_pad|>")
            self.assertEqual(toks[151656], "<|video_pad|>")
            self.assertEqual(types_[151643], F.CONTROL)
            self.assertEqual(types_[151669], F.CONTROL)
            self.assertEqual(types_[1], F.NORMAL)
            self.assertEqual(types_[4], F.UNUSED)
            self.assertEqual(types_[151700], F.CONTROL)
            self.assertEqual(types_[151925], F.UNUSED)

    def test_autocast_weight(self):
        self.assertTrue(F.autocast_weight("backbone_llm.model.layers.3.self_attn.q_proj.weight"))
        self.assertTrue(F.autocast_weight("encoder.qwen3.layers.0.mlp.down_proj.weight"))
        self.assertTrue(F.autocast_weight("encoder.downsample.qwen3.layers.2.self_attn.k_proj.weight"))
        self.assertTrue(F.autocast_weight("encoder.in_proj.0.weight"))
        self.assertTrue(F.autocast_weight("encoder.out_proj.weight"))
        self.assertFalse(F.autocast_weight("backbone_llm.model.layers.0.input_layernorm.weight"))
        self.assertFalse(F.autocast_weight("backbone_llm.model.embed_tokens.weight"))
        self.assertFalse(F.autocast_weight("decoder.qwen3.layers.0.self_attn.q_proj.weight"))
        self.assertFalse(F.autocast_weight("dit.blocks.0.attn.to_q.weight"))
        self.assertFalse(F.autocast_weight("patch_encoder.in_proj.weight"))
        self.assertFalse(F.autocast_weight("decoder.in_proj.weight"))

    def test_write_bf16_rounds_nearest_even(self):
        vals = np.array([1.0, 1.00390625, 1.0078125, -2.5, 0.0, 3.1415926], dtype="<f4")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.f32"
            src.write_bytes(vals.tobytes())
            spool = Path(tmp) / "spool.bin"
            with open(spool, "wb") as f:
                name, off, nb = F.write_bf16(src, 0, vals.nbytes, f, lambda m: self.fail(m))
            got = np.frombuffer(spool.read_bytes()[off:off + nb], dtype="<u2").astype(np.uint32) << 16
            expect = vals.view("<u4").astype(np.uint32)
            expect = (expect + 0x7FFF + ((expect >> 16) & 1)) & 0xFFFF0000
            np.testing.assert_array_equal(got, expect)
            self.assertEqual(name, str(spool))
            self.assertEqual(nb, vals.size * 2)

    def test_torch_zip_parts(self):
        # A synthetic torch.save zip: {'w': FloatStorage 2x2 tensor, 'n': LongStorage scalar}
        fake_torch = types.ModuleType("torch")
        fake_utils = types.ModuleType("torch._utils")
        fake_torch._utils = fake_utils

        class FloatStorage:
            pass
        FloatStorage.__module__ = "torch"
        FloatStorage.__name__ = "FloatStorage"
        FloatStorage.__qualname__ = "FloatStorage"

        class LongStorage:
            pass
        LongStorage.__module__ = "torch"
        LongStorage.__name__ = "LongStorage"
        LongStorage.__qualname__ = "LongStorage"

        def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad, hooks):
            return storage, offset, size, stride
        _rebuild_tensor_v2.__module__ = "torch._utils"
        _rebuild_tensor_v2.__name__ = "_rebuild_tensor_v2"
        _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
        fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2
        fake_torch.FloatStorage = FloatStorage
        fake_torch.LongStorage = LongStorage
        old_t = sys.modules.get("torch")
        old_u = sys.modules.get("torch._utils")
        sys.modules["torch"] = fake_torch
        sys.modules["torch._utils"] = fake_utils
        try:
            class StorageProxy:
                def __init__(self, cls, key, size):
                    self.cls, self.key, self.size = cls, key, size

            class TensorProxy:
                def __init__(self, storage, shape, stride):
                    self.storage, self.shape, self.stride = storage, shape, stride

                def __reduce__(self):
                    return (_rebuild_tensor_v2,
                            (self.storage, 0, self.shape, self.stride, False, OrderedDict()))

            class Pickler(pickle.Pickler):
                def persistent_id(self, obj):
                    if isinstance(obj, StorageProxy):
                        return ("storage", obj.cls, obj.key, "cpu", obj.size)
                    return None

            w = np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4")
            obj = {"w": TensorProxy(StorageProxy(FloatStorage, "0", 4), (2, 2), (2, 1)),
                   "n": TensorProxy(StorageProxy(LongStorage, "1", 1), (), ())}
            import io
            buf = io.BytesIO()
            Pickler(buf, protocol=2).dump(obj)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "model.bin"
                with zipfile.ZipFile(p, "w") as z:
                    z.writestr("model/data.pkl", buf.getvalue())
                    z.writestr("model/data/0", w.tobytes())
                    z.writestr("model/data/1", (7).to_bytes(8, "little"))
                parts = F.to_torch_zip_parts(p)
                self.assertEqual(list(parts), ["campplus.w"])
                np.testing.assert_array_equal(parts["campplus.w"], w.reshape(2, 2))
        finally:
            if old_t is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old_t
            if old_u is None:
                sys.modules.pop("torch._utils", None)
            else:
                sys.modules["torch._utils"] = old_u

    def test_detect_locate_and_model_kv(self):
        cfg_base = {"architectures": ["FireRedTTS3BaseCore"], "redae_dim": 64, "num_history_patches": 2,
                    "spk_in_dim": 512, "patch_size": 4, "patch_encoder_hidden_size": 1024,
                    "patch_encoder_mlp_ratio": 4, "patch_encoder_depth": 8, "patch_encoder_num_heads": 16,
                    "dit_depth": 11, "dit_hidden_size": 1024, "dit_mlp_ratio": 3, "dit_num_heads": 16}
        cfg_inst = dict(cfg_base)
        cfg_inst["architectures"] = ["FireRedTTS3InstructCore"]
        cfg_inst.pop("spk_in_dim")
        rcfg = {"audio_patch_size": 480, "audio_sample_rate": 24000, "bottleneck_dim": 64,
                "enc_hidden_size": 896, "enc_intermediate_size": 3584, "enc_num_hidden_layers": 18,
                "enc_num_attention_heads": 14, "enc_num_key_value_heads": 2, "enc_sliding_window": 64,
                "enc_extra_downsample_rate": 2, "enc_downsample_num_hidden_layers": 4,
                "dec_hidden_size": 896, "dec_intermediate_size": 3584, "dec_num_hidden_layers": 18,
                "dec_num_attention_heads": 14, "dec_num_key_value_heads": 2, "dec_sliding_window": 64}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fireredtts3_base").mkdir()
            (root / "redae").mkdir()
            (root / "text_tokenizer").mkdir()
            (root / "campp").mkdir()
            (root / "fireredtts3_base" / "config.json").write_text(json.dumps(cfg_base), encoding="utf-8")
            (root / "redae" / "config.json").write_text(json.dumps(rcfg), encoding="utf-8")
            (root / "campp" / "campplus_voxceleb.bin").write_bytes(b"x")
            (root / "text_tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertTrue(F.detect(root))
            self.assertTrue(F.detect(root / "fireredtts3_base"))
            variant, vdir, redae, campp, tok = F.locate(root)
            self.assertEqual((variant, vdir.name, redae.name, campp.name, tok.name),
                             ("base", "fireredtts3_base", "redae", "campp", "text_tokenizer"))
            self.assertTrue(campp is not None)
            # Both variants in the root are ambiguous.
            (root / "fireredtts3_instruct").mkdir()
            (root / "fireredtts3_instruct" / "config.json").write_text(json.dumps(cfg_inst), encoding="utf-8")
            with self.assertRaises(S.ConvertError):
                F.locate(root)
            variant, vdir, redae, campp, tok = F.locate(root / "fireredtts3_instruct")
            self.assertEqual((variant, campp), ("instruct", None))
            F.check_common(cfg_base, "base")
            F.check_common(cfg_inst, "instruct")
            kv = F.model_kv(cfg_base, rcfg, "base", "FireRedTTS3-Base", "apache-2.0")
            self.assertEqual(kv["general.architecture"], "fireredtts3")
            self.assertEqual(kv["fireredtts3.variant"], "base")
            self.assertEqual(kv["fireredtts3.block_count"], 28)
            self.assertEqual(kv["fireredtts3.embedding_length"], 2048)
            self.assertEqual(kv["fireredtts3.attention.key_length"], 128)
            self.assertEqual(kv["fireredtts3.speech.speaker_dim"], 512)
            self.assertEqual(kv["fireredtts3.token.text_eot_id"], 151677)
            self.assertEqual(kv["fireredtts3.token.audio_sos_id"], 151669)
            self.assertEqual(json.loads(kv["fireredtts3.config"]), cfg_base)
            self.assertEqual(json.loads(kv["fireredtts3.redae_config"]), rcfg)
            kv2 = F.model_kv(cfg_inst, rcfg, "instruct", "FireRedTTS3-Instruct", "apache-2.0")
            self.assertEqual(kv2["fireredtts3.speech.speaker_dim"], 0)
            self.assertFalse(kv2["fireredtts3.speech.speaker_encoder"])


if __name__ == "__main__":
    unittest.main()
