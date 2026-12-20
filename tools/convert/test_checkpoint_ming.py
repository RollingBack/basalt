"""checkpoint_ming.py on synthetic Ming inputs.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_ming.py'"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_ming as M  # noqa: E402
import model_sections as S  # noqa: E402
from tokenizer import QWEN2_PATTERN  # noqa: E402


def small_tokenizer(d: Path):
    tokens = {"a": 0, "b": 1, "ab": 2}
    tj = {
        "model": {"type": "BPE", "vocab": tokens, "merges": [["a", "b"]]},
        "added_tokens": [
            {"id": 3, "content": "<|endoftext|>", "special": True},
            {"id": 4, "content": "<|im_end|>", "special": True},
        ],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [{"type": "Split", "pattern": {"Regex": QWEN2_PATTERN}, "behavior": "Isolated"}],
        },
    }
    (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": "<|endoftext|>",
    }), encoding="utf-8")


class MingCheckpointTest(unittest.TestCase):
    def test_text_tokenizer_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_tokenizer(d)
            kv = M.text_tokenizer_kv(d, 6)
            self.assertEqual(kv["tokenizer.ggml.model"], "gpt2")
            self.assertEqual(kv["tokenizer.ggml.pre"], "qwen2")
            self.assertEqual(kv["tokenizer.ggml.tokens"], ["a", "b", "ab", "<|endoftext|>", "<|im_end|>", "[PAD5]"])
            self.assertEqual(kv["tokenizer.ggml.token_type"], [1, 1, 1, 3, 3, 5])
            self.assertEqual(kv["tokenizer.ggml.merges"], ["a b"])
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 4)
            self.assertEqual(kv["tokenizer.ggml.padding_token_id"], 3)

    def test_campplus_parts(self):
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError:
            self.skipTest("onnx not installed")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            W = np.arange(4 * 3 * 3, dtype=np.float32).reshape(4, 3, 3)
            b = np.arange(4, dtype=np.float32) + 0.5
            scale, bias = np.ones(4, np.float32) * 2, np.ones(4, np.float32) * 0.25
            mean, var = np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32) + 1
            inits = [numpy_helper.from_array(a, name=n) for n, a in [
                ("W", W), ("b", b), ("s", scale), ("bb", bias), ("m", mean), ("v", var)]]
            conv = onnx.helper.make_node("Conv", ["input", "W", "b"], ["y"], name="/xvector/tdnn/linear/Conv")
            bn = onnx.helper.make_node(
                "BatchNormalization", ["y", "s", "bb", "m", "v"], ["z"],
                name="/xvector/dense/nonlinear/batchnorm/BatchNormalization")
            graph = onnx.helper.make_graph(
                [conv, bn], "g",
                [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 10])],
                [onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 4, 10])],
                initializer=inits)
            model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
            onnx.save(model, str(tmp / "campplus.onnx"))
            parts = M.campplus_parts(tmp / "campplus.onnx", tmp / "spool.f32")
            self.assertEqual(sorted(parts), sorted([
                "campplus.xvector.tdnn.linear.weight", "campplus.xvector.tdnn.linear.bias",
                "campplus.xvector.dense.nonlinear.batchnorm.weight",
                "campplus.xvector.dense.nonlinear.batchnorm.bias",
                "campplus.xvector.dense.nonlinear.batchnorm.mean",
                "campplus.xvector.dense.nonlinear.batchnorm.var",
            ]))
            spool = (tmp / "spool.f32").read_bytes()
            for name, arr in [("campplus.xvector.tdnn.linear.weight", W), ("campplus.xvector.tdnn.linear.bias", b),
                              ("campplus.xvector.dense.nonlinear.batchnorm.var", var)]:
                _, off, nb, shape = parts[name]
                self.assertEqual(shape, list(arr.shape))
                self.assertEqual(nb, arr.nbytes)
                got = np.frombuffer(spool[off:off + nb], dtype=np.float32).reshape(arr.shape)
                np.testing.assert_array_equal(got, arr)

    def test_model_kv_and_check_model(self):
        def config():
            bb = {"hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14,
                  "num_key_value_heads": 2, "intermediate_size": 4864, "sliding_window": 64}
            return {
                "model_type": "dense", "architectures": ["BailingMMNativeForConditionalGeneration"],
                "llm_config": {
                    "hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14,
                    "num_key_value_heads": 2, "intermediate_size": 4864, "vocab_size": 151936,
                    "max_position_embeddings": 32768, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
                },
                "audio_tokenizer_config": {
                    "sample_rate": 44100, "patch_size": 4,
                    "enc_kwargs": {"input_dim": 882, "hop_size": 882, "latent_dim": 64, "backbone": dict(bb)},
                    "dec_kwargs": {"output_dim": 882, "latent_dim": 64, "backbone": dict(bb)},
                },
                "ditar_config": {"depth": 8, "hidden_size": 1024, "num_heads": 16},
                "aggregator_config": {"depth": 8, "hidden_size": 1024, "num_heads": 16},
            }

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
        head = {k: {"dtype": "BF16", "shape": list(sh), "data_offsets": [0, 0]} for k, sh in need.items()}
        hb = json.dumps(head).encode()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text(json.dumps(config()), encoding="utf-8")
            small_tokenizer(d)
            (d / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb)
            ck = M.MingCheckpoint(d)
            M.check_model(ck)
            kv = M.model_kv(ck, "Tiny Ming")
            self.assertEqual(kv["general.architecture"], "ming")
            self.assertEqual(kv["ming.block_count"], 24)
            self.assertEqual(kv["ming.expert_count"], 0)
            self.assertEqual(kv["ming.vocab_size"], 151936)
            self.assertEqual(kv["ming.speech.output_sample_rate"], 44100)
            self.assertEqual(len(kv["tokenizer.ggml.tokens"]), 151936)
            self.assertEqual(kv["tokenizer.ggml.tokens"][0], "a")
            self.assertEqual(kv["tokenizer.ggml.tokens"][-1], "[PAD151935]")
            self.assertIn("audio_tokenizer_config", kv["ming.config"])

            bad = M.MingCheckpoint(d)
            del bad.t["audio.encoder.fc3.weight"]
            bad.order = [k for k in bad.order if k != "audio.encoder.fc3.weight"]
            with self.assertRaises(S.ConvertError):
                M.check_model(bad)
            bad_cfg = M.MingCheckpoint(d)
            bad_cfg.config["audio_tokenizer_config"]["sample_rate"] = 24000
            with self.assertRaises(S.ConvertError):
                M.check_model(bad_cfg)


if __name__ == "__main__":
    unittest.main()
