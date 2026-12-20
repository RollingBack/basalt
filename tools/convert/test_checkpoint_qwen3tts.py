"""checkpoint_qwen3tts.py on a tiny synthetic Qwen3-TTS checkpoint.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen3tts.py'"""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_qwen3tts as Q  # noqa: E402
from convert_job import Job, die, fingerprint  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402


def tiny_checkpoint(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    NL, H, NH, NKV, HD, I = 2, 8, 2, 1, 4, 16
    TH, TV, CV, G = 8, 12, 10, 3
    cL, cH, cNH, cNKV, cHD, cP, cV = 1, 8, 2, 1, 4, 12, 6
    cfg = {
        "architectures": ["Qwen3TTSForConditionalGeneration"], "model_type": "qwen3_tts",
        "tokenizer_type": "qwen3_tts_tokenizer_12hz", "tts_model_type": "custom_voice", "tts_model_size": "0b6",
        "tts_bos_token_id": 0, "tts_eos_token_id": 1, "tts_pad_token_id": 2,
        "talker_config": {
            "model_type": "qwen3_tts_talker", "hidden_act": "silu", "attention_bias": False,
            "hidden_size": H, "intermediate_size": I, "num_hidden_layers": NL, "num_attention_heads": NH,
            "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-6, "max_position_embeddings": 64,
            "rope_theta": 1000000.0, "rope_scaling": {"mrope_section": [24, 20, 20], "interleaved": True},
            "text_hidden_size": TH, "text_vocab_size": TV, "vocab_size": CV, "num_code_groups": G,
            "codec_bos_id": 8, "codec_eos_token_id": 9, "codec_pad_id": 0, "codec_think_id": 1,
            "codec_nothink_id": 2, "codec_think_bos_id": 3, "codec_think_eos_id": 4,
            "codec_language_id": {"english": 5}, "spk_id": {"serena": 6}, "spk_is_dialect": {"serena": False},
            "code_predictor_config": {
                "model_type": "qwen3_tts_talker_code_predictor", "hidden_size": cH, "intermediate_size": cP,
                "num_hidden_layers": cL, "num_attention_heads": cNH, "num_key_value_heads": cNKV,
                "head_dim": cHD, "vocab_size": cV, "rms_norm_eps": 1e-6,
            },
        },
    }
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "generation_config.json").write_text(json.dumps({"top_k": 50, "top_p": 1.0, "temperature": 0.9,
                                                          "max_new_tokens": 64}), encoding="utf-8")
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")
    tokens = {f"t{i}": i for i in range(10)}
    (d / "vocab.json").write_text(json.dumps(tokens), encoding="utf-8")
    (d / "merges.txt").write_text("t0 t1\n", encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "add_bos_token": False, "eos_token": "<|im_end|>", "pad_token": "<|im_end|>",
        "added_tokens_decoder": {"10": {"content": "<|im_end|>", "special": True},
                                 "11": {"content": "<|im_start|>", "special": True}},
    }), encoding="utf-8")

    tens = {}
    def add(name, shape, dtype="BF16"):
        kind = np.float32 if dtype == "F32" else np.uint16
        arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) * np.float32(0.01)
        raw = arr.astype(np.float32).tobytes() if dtype == "F32" else (arr.view(np.uint32) >> 16).astype("<u2").tobytes()
        tens[name] = (dtype, shape, raw)

    add("talker.model.text_embedding.weight", (TV, TH))
    add("talker.model.codec_embedding.weight", (CV, H))
    add("talker.model.norm.weight", (H,))
    add("talker.text_projection.linear_fc1.weight", (TH, TH))
    add("talker.text_projection.linear_fc1.bias", (TH,))
    add("talker.text_projection.linear_fc2.weight", (H, TH))
    add("talker.text_projection.linear_fc2.bias", (H,))
    add("talker.codec_head.weight", (CV, H))
    for l in range(NL):
        p = f"talker.model.layers.{l}."
        add(p + "input_layernorm.weight", (H,))
        add(p + "post_attention_layernorm.weight", (H,))
        add(p + "self_attn.q_proj.weight", (NH * HD, H))
        add(p + "self_attn.k_proj.weight", (NKV * HD, H))
        add(p + "self_attn.v_proj.weight", (NKV * HD, H))
        add(p + "self_attn.o_proj.weight", (H, NH * HD))
        add(p + "self_attn.q_norm.weight", (HD,))
        add(p + "self_attn.k_norm.weight", (HD,))
        add(p + "mlp.gate_proj.weight", (I, H))
        add(p + "mlp.up_proj.weight", (I, H))
        add(p + "mlp.down_proj.weight", (H, I))
    add("talker.code_predictor.model.norm.weight", (cH,))
    for l in range(cL):
        p = f"talker.code_predictor.model.layers.{l}."
        add(p + "input_layernorm.weight", (cH,))
        add(p + "post_attention_layernorm.weight", (cH,))
        add(p + "self_attn.q_proj.weight", (cNH * cHD, cH))
        add(p + "self_attn.k_proj.weight", (cNKV * cHD, cH))
        add(p + "self_attn.v_proj.weight", (cNKV * cHD, cH))
        add(p + "self_attn.o_proj.weight", (cH, cNH * cHD))
        add(p + "self_attn.q_norm.weight", (cHD,))
        add(p + "self_attn.k_norm.weight", (cHD,))
        add(p + "mlp.gate_proj.weight", (cP, cH))
        add(p + "mlp.up_proj.weight", (cP, cH))
        add(p + "mlp.down_proj.weight", (cH, cP))
    for i in range(G - 1):
        add(f"talker.code_predictor.model.codec_embedding.{i}.weight", (cV, cH))
        add(f"talker.code_predictor.lm_head.{i}.weight", (cV, cH))
    write_safetensors(d / "model.safetensors", tens)

    st = d / "speech_tokenizer"
    st.mkdir()
    (st / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts_tokenizer_12hz", "output_sample_rate": 24000, "decode_upsample_rate": 1920,
        "decoder_config": {"latent_dim": 4},
    }), encoding="utf-8")
    st_t = {}
    add_st = lambda n, shape: st_t.setdefault(n, ("F32", shape, np.zeros(shape, np.float32).tobytes()))
    add_st("decoder.pre_conv.conv.weight", (4, 4, 3))
    add_st("decoder.pre_conv.conv.bias", (4,))
    write_safetensors(st / "model.safetensors", st_t)


class Qwen3TtsCheckpointTest(unittest.TestCase):
    def test_convert_writes_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiny_checkpoint(root / "ckpt")
            out = root / "tiny.basalt"
            a = argparse.Namespace(checkpoint=str(root / "ckpt"), out=str(out), force=True, name="Tiny Qwen3-TTS")
            Q.build(a, Job, fingerprint, die)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["arch"], "qwen3tts")
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen3tts")
            self.assertEqual(kv["qwen3tts.block_count"], 2)
            self.assertEqual(kv["qwen3tts.code_predictor.block_count"], 1)
            self.assertEqual(kv["qwen3tts.speech.output_sample_rate"], 24000)
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 10)
            self.assertIn("talker.model.layers.1.mlp.down_proj.weight", meta["tensors"])
            self.assertIn("decoder.pre_conv.conv.weight", meta["tensors"])
            self.assertEqual(meta["tensors"]["talker.model.layers.0.mlp.down_proj.weight"]["shape"], [16, 8])
            self.assertIn("tokenizer/vocab.json", mf.names())
            self.assertIn("tokenizer/merges.txt", mf.names())
            self.assertEqual(mf.verify("gguf"), True)


if __name__ == "__main__":
    unittest.main()
