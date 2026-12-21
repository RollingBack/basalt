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
- BF16 SDPA emulates PyTorch's math backend: F32 upcast, sqrt(scale) split across Q and K, batched cuBLAS GEMMs,
  and the `softmax_warp_forward` reduction tree. For RedAE/prefill sequences longer than the 64-frame sliding window,
  PyTorch switches to its CUTLASS memory-efficient attention kernel; Basalt keeps the math-backend path there.
  RMSNorm reproduces PyTorch's float32 mean reduction config/order, `rsqrtf`, and host `torch`-equivalent RoPE
  `inv_freq`; the committed fixture prompt latents and backbone prefill/decode steps are bit-exact against PyTorch.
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

Real-speech auditions through the server at 24 kHz mono use a 4.5 s English reference clip
(`One hour of soul, another American female.`), not the 4-tone synthetic fixture in `tests/`. All outputs are finite,
unclipped, have speech-band energy matching the reference (no broadband hiss; quiet-frame RMS ~2.5e-5), and transcribe
with `whisper-cli` (`ggml-small`, English) as:

- Base cloning (`Hello world.`, natural stop): 7 patches / 1.12 s (reference 8 patches / 1.28 s), peak 0.3261, RMS
  0.0498; transcript `Hello World.` (reference `Hello world.`), spectral cosine 0.362.
- Instruct voice design (`A cheerful young female voice.`, `Hello world.`): 6 patches / 0.96 s, peak 0.6080, RMS
  0.1374; transcript `Hello, world.`.
- Instruct clone (`Hi there.`, real reference): 6 patches / 0.96 s, peak 0.3727, RMS 0.0457; transcript `He there.`
  (same as the reference clip), spectral cosine 0.832.
- Instruct acoustic edit (`Speak faster.`, real reference): 29 patches / 4.64 s, peak 0.5150, RMS 0.0518; transcript
  `One hour of soul, another American female.` (same as the reference), spectral cosine 0.992.
- Instruct semantic edit (`Identify the language of the speech.`, real reference): 30 patches / 4.80 s, peak 0.6089,
  RMS 0.0533; transcript `One hour of soul, another American female.` (same as the reference), spectral cosine 0.994.

The synthetic fixture is a 97/220/777/1320 Hz tone sequence, not speech; earlier auditions that fed it as reference
audio produced the reported beep/Duang-only outputs. Real-speech clones/edits now synthesize intelligible speech.

## Accuracy

`fireredtts3_runtime_test` checks the real packs against committed Python-reference goldens:

- Base (16 kHz fixture, 2 Euler steps, 2 generated patches): prompt latents exact (cosine 1.000000), generated latent
  cosine 0.999998, decoded audio cosine 0.999984. Long-horizon 20 patches at 10 Euler steps: latent 0.999992, audio
  0.999996.
- Instruct TTS clone: latent cosine 0.999999, audio 0.999996.
- Instruct acoustic edit: latent cosine 0.999972, audio 0.999705. Long-horizon 7 patches at 10 Euler steps: latent
  0.999975, audio 0.999886.
- Instruct semantic edit: generated text tokens exact, latent cosine 0.999996, audio 0.999948.
- Instruct voice design: 51 planning tokens exact; latent cosine 1.000000, audio 0.999992. Long-horizon 20 patches at
  10 Euler steps: latent 0.999999, audio 0.999945.

Remaining synthetic-fixture residual comes from the speaker encoder's TF32/cuDNN rounding and F32 attention/conv
differences in PatchEncoder/DiT/RedAE decoder. For real-speech reference audio longer than 1.28 s, PyTorch's RedAE
encoder selects CUTLASS memory-efficient attention (`fmha_cutlassF_bf16`) once the 64-frame sliding window activates;
Basalt's math-backend emulation differs by about one BF16 ulp per attention output there, which the flow sampler can
amplify into a different (still intelligible, spectrally matching) speech realization.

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

Concurrent requests synthesize on one thread per slot, each on its own stream and cuBLAS handle; a slot's output is
bit-identical to a serial run (the runtime test checks 2 threads against the serial golden). The card is compute-bound
under one stream, so extra slots add throughput, not multiples: on an RTX 4070 Ti SUPER four long concurrent requests
(144 s of audio) took 66 s wall against 70 s for the same audio served one at a time (2.17 against 2.07 audio-s/s).
`--max-running 4` is enough to hold the card busy; per-request latency grows about in proportion.
