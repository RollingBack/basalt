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
  Backbone and encoder emulate the autocast boundaries (BF16 linears including PyTorch's BF16-output cuBLAS GEMM
  path, per-head RMSNorm, SDPA input/output rounding, residual stream dtype), matching the PyTorch reference.
- RedAE runs its encoder at 25 Hz latents (960 samples each), decodes through an 18-layer Qwen3 decoder and a
  host Bluestein ISTFT with the release Hann window and `padding="same"` overlap-add.
- CAM++ runs the Kaldi 80-mel fbank with per-mel mean subtraction (Kaldi povey window and DC/pre-emphasis), the FCM
  frontend, TDNN, three dense TDNN/CAM blocks, transit layers, stats pooling and the affine-free dense BatchNorm.
  Its internal 24 kHz to 16 kHz resample matches the reference CUDA torchaudio path (TF32-rounded sinc convolution).
- Flow sampling is 10 cosine-schedule Euler steps with CFG (2.0 for cloning/Base, 1.2 for voice design and editing),
  using a port of torch's CUDA Philox 4x32-10 normal stream. Voice-design text planning reproduces the release's
  temperature/top-k/top-p warpers and CUDA `torch.multinomial` exponential race (Philox draws with fast-log
  exponential scores), and starts flow noise at the generator offset advanced by those planning steps.

## Audition

Full-length clips generated through the server at 24 kHz mono (natural stop unless noted) are all finite and unclipped:

- Base cloning (`Hello world.`, `max_frames=400`): 400 patches / 64.0 s, peak 0.7025 RMS 0.0144; only the first two
  patches contain speech and the rest is silence, matching the reference audio cosine 0.99996.
- Instruct voice design: 6 patches / 0.96 s, peak 0.6093 RMS 0.1376, reference cosine 0.9999.
- Instruct clone: 12 patches / 1.92 s, peak 0.7909 RMS 0.0771, same length as the reference.
- Instruct acoustic edit: 7 patches / 1.12 s, peak 0.7312 RMS 0.2349, reference cosine 0.999847.
- Instruct semantic edit: 8 patches / 1.28 s, peak 0.7033 RMS 0.2054, reference cosine 0.994888.

## Accuracy

`fireredtts3_runtime_test` checks the real packs against committed Python-reference goldens:

- Base (16 kHz fixture, 2 Euler steps, 2 generated patches): prompt latent cosine 0.999994, generated latent cosine
  0.999989, decoded audio cosine 0.999800. Long-horizon 20 patches at 10 Euler steps: latent 0.999990, audio 0.999960.
- Instruct TTS clone: latent cosine 0.999983, audio 0.999948.
- Instruct acoustic edit: latent cosine 0.999977, audio 0.999855. Long-horizon 7 patches at 10 Euler steps: latent
  0.999947, audio 0.999847.
- Instruct semantic edit: generated text tokens exact, latent cosine 0.999994, audio 0.999964.
- Instruct voice design: 51 planning tokens exact; latent cosine 0.999993, audio 0.999836. Long-horizon 20 patches at
  10 Euler steps: latent 0.999941, audio 0.999900.

The residual prompt-latent error (about 1e-5 cosine) comes from 1-ulp BF16 rounding differences between Basalt's
sequential attention and PyTorch's SDPA math reduction over the 18-layer RedAE encoder. Full-length editing and voice
design remain tightly correlated, but the TTS-clone flow amplifies those 1-ulp prompt differences at loud patches 7-8
(full-length clone reference cosine 0.726); when the reference is given Basalt's prompt latents, its generated latents
match Basalt at cosine 0.9999+.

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
`reference_transcript`, `max_frames`, `seed`, `response_format` (`wav` or `pcm`), and `stream`. Output is 24 kHz mono.
Voice-design text planning uses the release's CUDA RNG stream and sampling order, matching its planning tokens exactly.
