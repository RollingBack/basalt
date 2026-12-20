# Qwen3-TTS 12Hz

Qwen3-TTS is a speech model whose Talker and code predictor are Qwen3 dense transformers and whose 12 Hz speech tokenizer
decodes the generated codebooks to 24 kHz mono audio. The fork's adapter runs the whole 12Hz family:

- CustomVoice 0.6B / 1.7B: speaker name (`voice`), `language` and optional `instructions` (0.6B ignores instructions,
  as upstream does).
- VoiceDesign 1.7B: `language` and `instructions` select the voice; speaker is unused.
- Base 0.6B / 1.7B: voice cloning from `reference_wav_b64` (pcm16/float32 mono or stereo WAV at any sample rate;
  resampled to 24 kHz, the speaker encoder's rate). With `reference_transcript` the reference audio is encoded by the
  12Hz speech tokenizer encoder and used as an ICL prompt; without a transcript only the ECAPA-TDNN speaker embedding
  is used (`x_vector_only` mode).

The Talker, code predictor and text projection run in F32 with the pack's BF16 weights cast once at load, matching the
float32 PyTorch reference to ~1e-6 hidden/logit relative error; the codec decoder runs in F32 as well.
`max_frames` is the frame cap (12.5 frames per second); generation also stops on EOS. The Hugging Face wrapper's
`max_new_tokens` counts Talker tokens and returns `max_new_tokens - 1` frames when EOS has not been reached, so
`max_new_tokens = max_frames + 1` matches `max_frames` frames.

Convert a checkpoint with `python tools/convert/convert.py --checkpoint DIR --out PACK.basalt`.
Run `/v1/audio/speech` with `input`, `voice`, `language`, `instructions`, `reference_wav_b64` and
`reference_transcript`; `reference_wav_b64` is required for Base packs.

`qwen3tts_runtime_test` checks each released variant against Python float32 goldens in
`tests/models/qwen3tts/golden_cases.json`: Base x-vector and ICL cloning for both sizes, CustomVoice speaker and
instruction paths (including 0.6B ignoring instructions), and VoiceDesign, plus a 48 kHz reference resample smoke.
