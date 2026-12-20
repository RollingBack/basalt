# Qwen3-TTS 12Hz

Qwen3-TTS is a speech model whose Talker and code predictor are Qwen3 dense transformers and whose 12 Hz speech tokenizer
decodes the generated codebooks to 24 kHz mono audio. The fork's adapter runs CustomVoice and VoiceDesign packs; the
language, speaker and instruction are request fields of `/v1/audio/speech` (`language`, `voice`, `instructions`).

Convert a checkpoint with `python tools/convert/convert.py --checkpoint DIR --out PACK.basalt`.
