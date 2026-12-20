# FireRedTTS3

FireRedTTS3 is a speech generation and editing family built on a Qwen3-1.7B dense backbone, a PatchEncoder, a flow
DiT head, a 24 kHz RedAE codec (Qwen3 encoder/decoder with a 1920-point ISTFT head) and, for Base, a 512-dim CAM++
speaker encoder. Basalt serves both released variants through `/v1/audio/speech` under the `fireredtts3` architecture.

## Variants and features

- **Base** (`reference_wav_b64` required): zero-shot voice cloning from a reference waveform, optional
  `reference_transcript` prepended to the target text inside the `<|lang|><|sot|>...<|eot|>` prompt. `language`
  selects one of the 24 language tags or 21 Chinese dialect tags; empty or `Auto` detects CJK/Japanese/Korean/Latin.
- **Instruct**:
  - Reference audio without `instructions` is TTS cloning; `reference_transcript` is the prompt text.
  - Reference audio with `instructions` is speech editing: instructions naming speed/pitch/volume/prosody (or
    starting with `acoustic`) run acoustic editing, otherwise semantic editing (greedy text response then speech).
  - No reference audio with `instructions` is voice design; `input` is the text to speak and the model samples its
    text planning step before audio.
- The ChatML prompts, special token ids (`<|sosp|>`-style speech tags, `<|image_pad|>` = 151655,
  `<|video_pad|>` = 151656, `<|sot|>` = 151676, `<|eot|>` = 151677), and `REDAE_SCALE = 0.4` follow the release.
- `max_frames` caps generated patch steps (160 ms each); generation also stops when the stop head reaches 0.5
  after 6 steps. `seed` selects the flow noise stream (default 1234; voice design 2).

## Runtime

- Packs store the autocast linear projections of the backbone and RedAE encoder as BF16 (the release runs those
  under BF16 autocast), while norms, RedAE decoder, PatchEncoder, DiT, speaker projections and CAM++ stay F32.
  Backbone and encoder emulate the autocast boundaries (BF16 linears, per-head RMSNorm, SDPA input/output rounding,
  residual stream dtype), matching the PyTorch reference.
- RedAE runs its encoder at 25 Hz latents (960 samples each), decodes through an 18-layer Qwen3 decoder and a
  host Bluestein ISTFT with the release Hann window and `padding="same"` overlap-add.
- CAM++ runs the Kaldi 80-mel fbank with per-mel mean subtraction (Kaldi povey window and DC/pre-emphasis), the FCM
  frontend, TDNN, three dense TDNN/CAM blocks, transit layers, stats pooling and the affine-free dense BatchNorm.
  Its internal 24 kHz to 16 kHz resample matches the reference CUDA torchaudio path (TF32-rounded sinc convolution).
- Flow sampling is 10 cosine-schedule Euler steps with CFG (2.0 for cloning/Base, 1.2 for voice design and editing),
  using a port of torch's CUDA Philox 4x32-10 normal stream.

## Audition

Local clips generated through the server at 24 kHz mono cover Base cloning (12 patches, peak 0.734 RMS 0.254), Instruct
voice design (12 patches, peak 0.614 RMS 0.134), Instruct clone, acoustic edit and semantic edit (8 patches each, peaks
0.61-0.74); all are finite without clipping. Voice-design sampling differs from the PyTorch text-planning RNG as noted
below.

## Accuracy

`fireredtts3_runtime_test` checks the real packs against committed Python-reference goldens:

- Base (16 kHz fixture, 2 Euler steps, 2 generated patches): prompt latent cosine 0.999819, generated latent cosine
  0.999987, decoded audio cosine 0.999891.
- Instruct TTS clone: latent cosine 0.999973, audio 0.999909.
- Instruct acoustic edit: latent cosine 0.998106, audio 0.994695.
- Instruct semantic edit: generated text tokens exact, latent cosine 0.999874, audio 0.999594.
- Instruct voice design smoke: 2 patches generated with finite non-clipping audio and text tokens produced.

## Convert

```sh
python3 tools/convert/convert.py --checkpoint RELEASE_ROOT --out fireredtts3-base.basalt
python3 tools/convert/convert.py --checkpoint RELEASE_ROOT/fireredtts3_instruct --out fireredtts3-instruct.basalt
```

`RELEASE_ROOT` holds `fireredtts3_base` and/or `fireredtts3_instruct`, `redae`, `campp` (Base) and `text_tokenizer`.
Point `--checkpoint` at a variant directory when both variants are present. The converter appends the speech special
tokens to the release tokenizer and records the geometry and token ids in pack metadata.

## Run

```sh
bin/basalt serve --model fireredtts3-base.basalt --max-context 4096
```

`POST /v1/audio/speech` accepts `input`, `language`, `instructions`/`instruct`, `voice`, `reference_wav_b64`,
`reference_transcript`, `max_frames`, `seed`, `response_format` (`wav` or `pcm`), and `stream`. Output is 24 kHz
mono. Voice-design text sampling uses Basalt's own RNG, so voice-design audio differs run-to-run in the sampled
planning tokens from the PyTorch reference, while Base, clone, edit, and semantic token paths are parity-tested.
