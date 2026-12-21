"""checkpoint_voxcpm2.py on synthetic VoxCPM2 inputs.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_voxcpm2.py'"""
import json
import pathlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import checkpoint_voxcpm2 as F  # noqa: E402
import model_sections as S  # noqa: E402

LM_CFG = {"num_hidden_layers": 28, "hidden_size": 2048, "intermediate_size": 6144, "num_attention_heads": 16,
          "num_key_value_heads": 2, "kv_channels": 128, "rms_norm_eps": 1e-5, "max_position_embeddings": 8192,
          "rope_theta": 10000.0, "vocab_size": 73448, "use_mup": False, "rope_scaling": {}}
ENC_CFG = {"num_layers": 12, "hidden_dim": 1024, "ffn_dim": 4096, "num_heads": 16, "kv_channels": 128}
DIT_CFG = {"num_layers": 12, "hidden_dim": 1024, "ffn_dim": 4096, "num_heads": 16, "kv_channels": 128}
VAE_CFG = {"latent_dim": 64, "sample_rate": 16000, "out_sample_rate": 48000, "encoder_dim": 128,
           "encoder_rates": [2, 5, 8, 8], "decoder_dim": 1536, "decoder_rates": [8, 8, 5, 6],
           "sr_bin_boundaries": [24000, 32000, 48000, 64000]}   # hops 640 in, 1920 out
CFG = {"architecture": "voxcpm2", "dtype": "bfloat16", "residual_lm_no_rope": True, "enable_dit": False,
       "lm_config": LM_CFG, "encoder_config": ENC_CFG, "dit_config": DIT_CFG, "audio_vae_config": VAE_CFG,
       "residual_lm_num_layers": 8, "scalar_quantization_latent_dim": 512, "scalar_quantization_scale": 9,
       "feat_dim": 64, "patch_size": 4, "max_length": 8192}

G = chr(256 + 32)   # the byte spelling of a space: 0x20 is the 33rd non-printable byte
EOQ = "<|" + "end|>"   # the release's eos token, spelled so this file carries no control sequence


def small_tokenizer(d: Path):
    """A miniature SentencePiece-style BPE: U+2581 word markers, byte fallback, the bare " " entry the normalizer
    can never produce, a multi-character CJK token plus its U+2581-marked form, and one added token."""
    vocab = {"<unk>": 0, "▁": 1, " ": 2, "▁a": 3, "b": 4, "ab": 5, "<0xE2>": 6,
             "你好": 7, "你": 8, "a": 9, "▁你好": 10}
    tj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": ["▁ a", "a b"], "byte_fallback": True},
        "added_tokens": [{"id": 101, "content": EOQ, "special": True}],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
    }
    (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": EOQ, "pad_token": None}), encoding="utf-8")


class VoxCPM2CheckpointTest(unittest.TestCase):
    def test_byte_spelling(self):
        sp = F.byte_spelling()
        self.assertEqual(len(sp), 256)
        self.assertEqual(sp[0], chr(256))
        self.assertEqual(sp[32], G)
        self.assertEqual(sp[127], chr(256 + 33))    # 0..32 and 127 are the non-printables below it
        self.assertEqual(sp[ord("!")], "!")
        self.assertEqual(sp[ord("A")], "A")
        self.assertEqual(sp[161], chr(161))

    def test_tokenizer_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_tokenizer(d)
            kv = F.tokenizer_kv(d, 120)
            toks, types_ = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"]
            self.assertEqual(len(toks), 120)
            self.assertEqual(kv["tokenizer.ggml.model"], "gpt2")
            self.assertEqual(kv["tokenizer.ggml.pre"], "voxcpm2")
            self.assertFalse(kv["tokenizer.ggml.add_bos_token"])
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 101)
            self.assertNotIn("tokenizer.ggml.bos_token_id", kv)
            self.assertNotIn("tokenizer.ggml.padding_token_id", kv)
            self.assertEqual(toks[0], "<unk>")
            self.assertEqual(types_[0], C.NORMAL)   # in-vocab, not an added token
            self.assertEqual(toks[1], G)            # "▁" spells as the space byte
            self.assertEqual(types_[1], C.NORMAL)
            self.assertEqual(toks[2], "[PAD2]")     # the bare " " parks: same bytes, unreachable
            self.assertEqual(types_[2], C.UNUSED)
            self.assertEqual(toks[3], G + "a")
            self.assertEqual(toks[4], "b")
            self.assertEqual(toks[6], "<0xE2>")     # a byte-fallback token keeps its text
            self.assertEqual(types_[6], F.BYTE)
            self.assertEqual(toks[101], EOQ)
            self.assertEqual(types_[101], C.CONTROL)
            self.assertEqual(toks[119], "[PAD119]")
            self.assertEqual(types_[119], C.UNUSED)
            self.assertEqual(kv["tokenizer.ggml.merges"], [G + " a", "a b"])

    def test_tokenizer_kv_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_tokenizer(d)
            tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
            tj["pre_tokenizer"] = {"type": "Whitespace"}
            (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
            with self.assertRaises(S.ConvertError):
                F.tokenizer_kv(d, 120)

    def test_cjk_split_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_tokenizer(d)
            table = json.loads(F.cjk_split_json(d))
            # "你好" (7) and its marked form (10) split to 你 (8) and 好 (absent bare and marked -> <unk> 0).
            self.assertEqual(table, [[7, [8, 0]], [10, [8, 0]]])

    def test_geometry_guard(self):
        want = F.expected_model(CFG)
        self.assertEqual(want["base_lm.embed_tokens.weight"], [LM_CFG["vocab_size"], 2048])
        self.assertEqual(want["base_lm.layers.27.self_attn.k_proj.weight"], [2 * 128, 2048])
        self.assertEqual(want["residual_lm.layers.7.mlp.down_proj.weight"], [2048, 6144])
        self.assertEqual(want["feat_encoder.encoder.layers.11.self_attn.o_proj.weight"], [1024, 16 * 128])
        self.assertEqual(want["feat_decoder.estimator.decoder.layers.0.self_attn.q_proj.weight"], [16 * 128, 1024])
        self.assertEqual(want["fusion_concat_proj.weight"], [2048, 2 * 2048])
        self.assertEqual(want["stop_head.weight"], [2, 2048])
        bad = json.loads(json.dumps(CFG))
        bad["patch_size"] = 5
        with self.assertRaises(S.ConvertError):
            F.expected_model(bad)

    def test_model_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_tokenizer(d)
            kv = F.model_kv(CFG, d, "VoxCPM2", "apache-2.0")
            A = "voxcpm2."
            self.assertEqual(kv["general.architecture"], "voxcpm2")
            self.assertEqual(kv[A + "block_count"], 28)
            self.assertEqual(kv[A + "embedding_length"], 2048)
            self.assertEqual(kv[A + "attention.key_length"], 128)
            self.assertEqual(kv[A + "residual_block_count"], 8)
            self.assertEqual(kv[A + "encoder_block_count"], 12)
            self.assertEqual(kv[A + "dit_block_count"], 12)
            self.assertEqual(kv[A + "fsq_latent_dim"], 512)
            self.assertEqual(kv[A + "latent_dim"], 64)
            self.assertEqual(kv[A + "patch_size"], 4)
            self.assertEqual(kv[A + "speech.encode_hop"], 640)
            self.assertEqual(kv[A + "speech.decode_hop"], 1920)
            self.assertEqual(kv[A + "token.audio_start"], 101)
            self.assertEqual(json.loads(kv[A + "config"])["max_length"], 8192)
            self.assertEqual(json.loads(kv[A + "cjk_split"]), [[7, [8, 0]], [10, [8, 0]]])

    def test_expected_vae(self):
        shapes = F.expected_vae(VAE_CFG)
        self.assertEqual(shapes["encoder.block.0.weight"], [128, 1, 7])
        self.assertEqual(shapes["encoder.fc_mu.weight"], [64, 2048, 3])   # 128 * 2**4 encoder channels
        self.assertNotIn("encoder.fc_logvar.weight", shapes)              # dropped: the codec is deterministic
        self.assertEqual(shapes["decoder.model.0.weight"], [64, 1, 7])    # the depthwise latent conv
        self.assertEqual(shapes["decoder.model.2.block.1.weight"], [1536, 768, 16])   # convT in/out/groups/k
        self.assertEqual(shapes["decoder.model.5.block.1.weight"], [192, 96, 12])
        self.assertEqual(shapes["decoder.model.6.alpha"], [1, 96, 1])   # the final snake
        self.assertEqual(shapes["decoder.model.7.weight"], [1, 96, 7])
        self.assertEqual(shapes["decoder.sr_cond_model.2.scale_embed.weight"], [5, 1536])
        self.assertEqual(len([k for k in shapes if k.endswith(".alpha")]), 57)  # 28 enc + 28 dec blocks + final
        with self.assertRaises(S.ConvertError):
            F.expected_vae({**VAE_CFG, "depthwise": False})

    def test_detect(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            self.assertFalse(F.detect(d))
            (d / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
            self.assertFalse(F.detect(d))                              # the safetensors are missing
            (d / "model.safetensors").write_bytes(b"")
            (d / "audiovae.safetensors").write_bytes(b"")
            self.assertTrue(F.detect(d))
            (d / "config.json").write_text(json.dumps({**CFG, "architecture": "other"}), encoding="utf-8")
            self.assertFalse(F.detect(d))


if __name__ == "__main__":
    unittest.main()
