# Ming-3.0-tts-0.5B

Ming-3.0-tts-0.5B is a dense 0.5B multilingual text-to-speech model: a 24-layer Qwen2 backbone, a flow-matching DiT
head (8 layers, CFG 2.0, 10 Euler steps), a 64-dim AudioVAE at 44.1 kHz, and a 192-dim CAM++ speaker encoder. Basalt
serves it through `/v1/audio/speech`.

## Features

- Plain TTS with an optional `language` hint (`Target language: ...` in the prompt).
- Style and voice conditioning through the assistant caption: `instructions` freeform text becomes the caption's
  `style` field, `voice` becomes the built-in IP voice id (`ip` field), and a caption that starts with `{` is sent as
  the JSON instruction verbatim. A conditioned request without a reference voice uses the protocol's zero speaker row.
- Reference-audio voice cloning from `reference_wav_b64`. With `reference_transcript` the reference is encoded by the
  AudioVAE encoder into acoustic prompt latents and spliced as `<audioPatch>` rows after `<audio>`; without a
  transcript only the CAM++ speaker embedding is used (`x-vector` mode). The CAM++ speaker embedding is used in both
  modes.
- Trailing silence trim per request (`trim_silence`, default on).
- Text frontend splitting on punctuation boundaries: 50 semantic units for CJK/kana/Hangul-dominant text, 300 otherwise
  (capped at 120 when the text splits into several fragments), min tail 5. Fragments are synthesized separately with
  `seed + fragment_index`; later fragments reuse the first fragment's waveform as the CAM++ speaker anchor and acoustic
  prompt when the request carries no reference audio. Trimming is applied per fragment before joining.
- Deterministic seeded decoding. The default seed is 1895. The seed drives the AudioVAE posterior draw of a reference
  prompt and the torch CUDA Philox noise stream for the AR/flow steps (64 init draws plus the 640 SDE draws burned per
  step), matching the Python reference. Reference resampling uses the torchaudio sinc_interp_hann kernel (lowpass width
  6, rolloff 0.99).

`temperature`, `top_p`, and `top_k` are accepted for the shared speech request shape; the flow sampler always runs at
temperature 0.

## Runtime

- Weights are stored BF16 as-is in the pack `gguf` section and widened to an F32 device arena once at load. The CAM++
  speaker encoder weights are F32 tensors (`campplus.<onnx path>.{weight,bias,mean,var}`).
- The Qwen2 backbone runs with a 512-position KV cache, sliding-window 64 in the AudioVAE encoder/decoder. Each emitted
  latent frame is 80 ms (12.5 frames/s) and decodes to 3528 samples at 44.1 kHz.
- The text frontend follows the released prompt contract token-for-token: system/user head, optional speaker block,
  ` Text input:`, optional prompt transcript, target text, assistant turn, optional instruction caption plus
  `<|im_end|>`, `<audio>`, then one `<audioPatch>` row per prompt latent patch.
- The AudioVAE encoder frames audio at 882 samples, pads the reference prompt at the front to a multiple of 3528
  samples (4 frames), runs the 24-layer encoder plus the 4-layer CLS aggregator, and samples the Oobleck posterior.
- The CAM++ speaker path runs the Kaldi fbank frontend (16 kHz, 80 mels, no CMN token, per-frame DC removal and 0.97
  pre-emphasis) and the FCM/TDNN/CAM graph with dilation 1 in block 1 and dilation 2 in blocks 2 and 3. The 100-frame
  CAM pooling segments match the reference ONNX Runtime AveragePool behavior, including a partial tail segment.

## Accuracy

`ming_runtime_test` checks the real pack against Python-reference fixtures:

- Plain TTS golden: 65 frames vs 61, first 10 step cosines above 0.9 (step 0: 0.9999), worst step 0.3278, 40 ms RMS
  envelope cosine 0.875.
- Speaker encoder: CAM++ cosine 1.000000 on the 16 kHz fixture, the 3x multi-segment concatenation, and the 44.1 kHz
  resample path.
- AudioVAE encoder: latent cosine 0.999698 on the decoder waveform fixture.
- Voice clone golden (reference waveform with transcript, CAM++ embedding, 12 steps): prompt latent cosine 0.999202,
  step 0 cosine 0.9965, worst step 0.6927. The x-vector-only path runs without the acoustic prompt.
- Frontend golden: all 5 Python `split_text(text, 24)` cases match exactly (semantic lengths and fragments).
- Multi-fragment long CJK request: splits into 2 fragments, anchors the second fragment to the first waveform, and
  concatenates the per-fragment frames.

## Convert

```sh
python3 tools/convert/convert.py --checkpoint DIR --out ming.basalt
```

`DIR` is the released `Ming-3.0-tts-0.5b` checkpoint (`config.json`, `model.safetensors` or shards, tokenizer files,
`campplus.onnx`). The converter keeps the model weights BF16 and the CAM++ ONNX weights F32 in one pack. The tokenizer
uses the `qwen2` pre-tokenizer pattern.

## Run

```sh
bin/basalt serve --model ming.basalt --max-context 4096
```

`POST /v1/audio/speech` accepts `input` (the text to speak), `language` (optional language hint), `instructions` or
`instruct` (optional style text or a JSON caption), `voice` (built-in IP voice id), `reference_wav_b64` (reference WAV
for cloning), `reference_transcript` (optional with reference audio), `max_frames` (1 to 2048, default 600), `seed`,
`response_format` (`wav` or `pcm`), and `stream`. The server preloads the Ming speech assets (`speech_kind=ming`,
44.1 kHz) when the model loads.

The 512-position cache bounds the prompt plus decoded frames: the request fails with `prompt exceeds the 512-token
cache` or `no decode budget left` when a fragment plus prompt rows do not fit, and reference audio longer than 200
latent patches is refused.
