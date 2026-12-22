# CosyVoice2

CosyVoice2-0.5B is a 24 kHz zero-shot speech generation model: a Qwen2-0.5B text LM (24 layers, 896 hidden, 14/2
attention heads) that emits discrete speech tokens, a SANM speech tokenizer (6 transformer blocks with FSMN and
RoPE attention over a whisper-128 log-mel frontend, FSQ with 8 codebook entries of level 3), a CAM++ speaker
encoder (ResNet-2D head plus 52 dense CAM layers over a kaldi-80 fbank frontend), a conformer-conditioned
conditional-flow-matching mel decoder (6 + 4 relative-position conformer layers around a stride-2 upsample, then a
10-step cosine Euler solve with CFG 0.7 over a causal UNet estimator), and a HiFT neural-source-filter vocoder
(SineGen2 source, upsample/resblock decoder, 16-point ISTFT). Basalt serves it through `/v1/audio/speech` under the
`cosyvoice2` architecture.

## Variants and features

- **Zero-shot cloning**: `input` plus `reference_wav_b64` with `reference_transcript` runs the prompt-audio path
  (the prompt is resampled to 16 kHz for the CAM++/SANM frontends and to 24 kHz for the matcha mel conditioning).
- **Preset speakers**: `speaker` selects an spk2info preset by name; the pack carries each preset's prompt text,
  prompt speech tokens, prompt mel and speaker embedding, so no prompt audio is needed.
- Text goes through the release's Qwen2 BPE (`tokenizer.json` at the release root, NFC, qwen2 split). The LM input is
  `[sos, embed_tokens(prompt_text + text), task_id, speech_embedding(prompt_speech_token)]`; generation uses the
  reference `ras_sampling` (nucleus 0.8 with at most 25 candidates, resample when the pick repeats in the last 10
  tokens), `min_len = 2 * len(text)`, `max_len = 20 * len(text)`, stop ids 6561/6562/6563.
- Decode follows the intended full-causal-context semantics (the reference's `inference_bistream` mask). The
  reference's non-streaming `inference_wrapper` builds a 1x1 mask after the first token, which drops the KV cache
  with the installed transformers and makes generation ignore the text after step 0; this port does not reproduce
  that quirk (user decision, 2026-12-22).

## Runtime

- The adapter uses the CUDA network path by default (F32 cuBLAS projections and CUDA kernels), with the CPU reference
  path as fallback. Frontend feature extraction, calibrated sampling/RNG, and pack storage remain on the host. The
  pack format and golden contract are unchanged.
- The SANM and CAM++ ONNX graphs are ported natively (the converter reads ONNX initializers and Constant nodes with
  a small raw-protobuf reader, so the converter itself needs only numpy). The CAM++ average-pool tail follows the
  optimized ONNX Runtime semantics of the golden (a partial ceil-mode window is divided by the full kernel size).
- Sampling and the HiFT noise use a CPU emulation of torch's CUDA Philox 4x32-10 streams (`rng.hpp`), calibrated
  against the golden and verified bit-exact against torch oracle draws: counter `{draw + loop, 0, seq, 0}`, the
  strided element layout with `grid = min(ceil(n/256), 1128)` blocks, Box-Muller pairs for normals and the
  exponential-race argmax for multinomial. `shortcut:` the 1128-block cap is the golden GPU's torch launch cap; on
  another GPU torch picks a different cap, which changes only the large noise draws (tokens and `rand_ini` are
  unaffected at these sizes).
- The CFM noise is the reference's fixed seed-0 buffer, baked into the pack (`bake.cfm_noise`) together with the
  whisper-128 and matcha-80 mel bases and the hann windows, so the engine does not reimplement whisper/librosa
  filterbank construction.

## Accuracy

`cosyvoice2_runtime_test` runs the whole pipeline against the committed Python-reference goldens in
`tests/models/cosyvoice2/golden` (fp32, eager attention, seed 1986, proper-Chinese text, prompt audio and prompt
transcript consistent). The generated speech-token stream is an exact match (174 tokens); the mel is at cosine
1.000000 (maxabs 5.3e-4) and the 24 kHz waveform at cosine 0.9986 (maxabs 0.047). The stage tests
(`cosyvoice2_nn_test`) check the frontend, CAM++, SANM (exact 87 prompt tokens), the LLM (exact tokens plus
hidden/logp within 3.1e-5), the flow encoder/estimator (cosine 1.000000) and the HiFT decode (cosine 1.000000,
audio maxabs 7.5e-6 with the golden source); `cosyvoice2_host_test` checks the resampler, kaldi fbank, whisper mel
and matcha mel frontends at cosine 1.000000. The HiFT source/noise draws are bit-exact against the golden
(`hift_rand_ini` exact, `hift_sine_noise` maxabs 8e-8).

## Convert

```sh
python3 tools/convert/convert.py --checkpoint DIR --out cosyvoice2.basalt
```

`DIR` is the CosyVoice2-0.5B release directory (`cosyvoice2.yaml`, `llm.pt`, `flow.pt`, `hift.pt`, `spk2info.pt`,
`speech_tokenizer_v2.onnx`, `campplus.onnx`, `tokenizer.json`). The converter folds the HiFT weight_norm pairs, drops
the tied `lm_head`, reads the two ONNX models without the onnx package, and bakes the fixed frontend tables from the
golden directory. The pack is about 2.9 GiB of F32 tensors plus the Qwen2 BPE tokenizer.

## Run

```sh
bin/basalt serve --model cosyvoice2.basalt
```

`POST /v1/audio/speech` accepts `input`, `reference_wav_b64`, `reference_transcript`, `speaker` (a preset name),
`max_frames`, `seed`, `response_format` (`wav` or `pcm`), and `stream`. Output is 24 kHz mono. Slow CPU fallback
synthesis may need a larger engine stall limit, for example `--stall-seconds 600`.

## Tests

| Variable | Used by |
|---|---|
| `BASALT_COSYVOICE2_PACK` | `cosyvoice2_nn_test`, `cosyvoice2_runtime_test`, `cosyvoice2_runtime_cuda_test`, `cosyvoice2_cpu_slots_test`, `cosyvoice2_cuda_slots_test`, `cosyvoice2_llm_cuda_test`, `cosyvoice2_cuda_networks_test` (skip with status 77 when unset) |

The CUDA tests also skip with status 77 when no CUDA device is available. `cosyvoice2_cuda_kernels_test` checks the
support kernels and the bounded device-pool cache without a pack; `cosyvoice2_llm_cuda_test` and
`cosyvoice2_cuda_networks_test` compare the GPU networks with the CPU reference on the golden inputs;
`cosyvoice2_runtime_cuda_test` checks the complete CUDA pipeline. `cosyvoice2_nn_test` also covers the CPU work pool
under concurrent slots and transpose-cache reload, while `cosyvoice2_cpu_slots_test` and `cosyvoice2_cuda_slots_test`
run two synthesis slots at once on the fallback and CUDA paths.

```sh
ctest --test-dir build -R cosyvoice2 --output-on-failure
```
