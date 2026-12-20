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

## Audition

Local audition clips from the current build cover Voice Design (Chinese gentle female, English cheerful, long Chinese
calm news) and a 16 kHz x-vector reference clone. They decode to 44.1 kHz mono s16le without clipping, but the residual
MoE routing sensitivity in Accuracy still applies: a flipped expert set can move later autoregressive frames even when
the first frame and the waveform envelope match the Python reference.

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
for cloning), `reference_transcript` (optional with reference audio), `references` (tiny Podcast ordered array of
`{reference_wav_b64, reference_transcript}`; mutually exclusive with `reference_wav_b64`), `max_frames` (1 to 2048,
default 600), `seed`, `response_format` (`wav` or `pcm`), and `stream`. The server preloads the Ming speech assets
(`speech_kind=ming`, 44.1 kHz) when the model loads.

The 512-position cache bounds the prompt plus decoded frames: the request fails with `prompt exceeds the 512-token
cache` or `no decode budget left` when a fragment plus prompt rows do not fit, and reference audio longer than 200
latent patches is refused.

# Ming-3.0-tts-tiny

Ming-3.0-tts-tiny is a 7.9B total / ~1.3B active MoE TTS model served by the same `ming` architecture and
`/v1/audio/speech` endpoint: a 24-layer LingV3 backbone (18 KDA linear-attention layers with 4-tap causal short conv,
6 MLA layers with interleaved RoPE, 128 experts top-8 by group-limited sigmoid routing plus one shared expert, layer 0
dense), a 16-layer flow-matching DiT conditioned on the 1536-wide hidden state, an 8-layer audio aggregator, the same
64-dim 44.1 kHz AudioVAE and CAM++ speaker encoder as 0.5B.

## Features

- `base_v1` prompt contract: `<role>HUMAN</role>Please generate speech based on the following description.`, optional
  `Target language: ...` line for reference-audio cloning, `<spk><audioPatch></spk>` speaker slot, `Text input:`,
  target text, `<role>ASSISTANT</role>`, optional structured Chinese caption with EOS, `<audio>` and one `<audioPatch>`
  per prompt-latent patch.
- `instructions` becomes the caption's `??` (style) field, `voice` becomes `IP`, and a caption starting with `{` (or
  `Speaking instruction:`) is sent verbatim. Requests without reference audio use the zeroed speaker row.
- Reference cloning: with `reference_transcript` the reference is right-padded to multiples of 3528 samples, encoded by
  the AudioVAE encoder (seeded posterior draw), projected by the aggregator and spliced into the prompt as
  `<audioPatch>` rows, with the CAM++ row; without a transcript only the CAM++ speaker row is used (`x-vector`).
- Seeded decoding: CPU MT19937 vectorized Box-Muller draws for the initial float32 flow noise (64 draws per frame,
  matching `torch.randn` CPU), float32 flow history and noise, BF16 autocast rounding at backbone and Aggregator/Flow
  DiT linear/norm/attention boundaries, flow CFG 2.0 and 10 EPSS Euler steps, 13 minimum decode steps, 0.5 stop
  threshold.
- Text splits on the tiny API's punctuation boundary (24 semantic units); Voice Design/Freeform fragments after the
  first reuse the first waveform as an acoustic prompt, other tasks synthesize fragments independently.
- Tokenizer NFC normalization follows the checkpoint's `tokenizer.json` `normalizer: NFC` (the pack stores
  `tokenizer.ggml.normalizer=nfc`); the server enables it from the pack's tokenizer config.
- Multi-speaker Podcast: `references` carries an ordered array of `reference_wav_b64` / `reference_transcript` pairs
  (at least two). The script must use `speaker_N:` lines matching references `1..N`; the runtime canonicalizes the
  dialogue, concatenates the reference audio for the AudioVAE prompt, injects one CAM++/RML row per speaker, and
  derives the 12.5 Hz frame budget from the script text (`max_frames` is not used for Podcast).

## Accuracy

`ming_runtime_test` checks the real tiny pack against Python-reference fixtures in `tests/models/ming`:

The tiny backbone runs BF16 cuBLAS linears matching the Python BF16 GEMM bit-for-bit, and the KDA gate/cumsum,
L2 normalization and beta use device kernels with the reference Triton arithmetic before the FLA chunk-path block math
(TF32-truncated dots, BF16 storage points and BF16 output rounding) on the host. Remaining golden drift comes from
TF32/BF16 dot rounding at ill-conditioned heads and from the tiny margins of group-limited MoE routing, which can flip
an expert set and then move later autoregressive frames.

- Voice Design golden (style `cheerful`, 16 frames, seed 1234): frame count exact, step 0 cosine 0.9995, worst step 10
  cosine 0.0921, 40 ms RMS envelope cosine 0.9900.
- Reference-audio `seed` golden (16 kHz reference resampled to 44.1 kHz, right-padded prompt latent, CAM++ speaker,
  transcript, 8 frames): step 0 cosine 0.9920, worst step 0.8269 (float32 prompt latent kept for Flow history, BF16
  Aggregator/Flow DiT rounding, BF16 CAM++ row before `spk_head`).
- x-vector-only clone: first step 0.9918, worst 0.7384; Freeform instruction: first step 0.9992, worst 0.9916;
  built-in IP caption: first step 0.9997, worst 0.9965; long multi-fragment Voice Design: first step 0.9999, worst
  0.9922.
- Podcast golden (two 16 kHz references, concatenated 25-patch AudioVAE prompt, ordered CAM++ rows, canonical
  `speaker_1`/`speaker_2` dialogue, 32 frames): frame count exact, first step 0.9999, worst 0.9207.
## Convert

```sh
python3 tools/convert/convert.py --checkpoint DIR --out ming-tiny.basalt
```

`DIR` is `Ming-3.0-tts-tiny` (`config.json` with `model_type lingv3_tts`, 30 safetensors shards, tokenizer files,
`campplus.onnx`). The converter stores every tensor BF16/F32 as released, extracts CAM++ F32 weights, uses the `qwen2`
pre-tokenizer (the released split differs only in possessive/single-newline regex forms that do not move pieces) and
writes the `ming` architecture pack. The tiny runtime keeps the BF16 pack for cuBLAS GEMM weights alongside the shared
F32 arena (~53 GiB total); the shared runtime uses one dynamic LingV3 state per request (KDA conv/recurrent state + 6
MLA KV caches) bounded by the 4096-position context.
