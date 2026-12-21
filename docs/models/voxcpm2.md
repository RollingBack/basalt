# VoxCPM2

VoxCPM2 is a 48 kHz zero-shot speech generation model: a MiniCPM-4-style base LM (28 layers, 2048 hidden), a residual
acoustic LM (8 layers, no RoPE), a local feature encoder and a flow-matching local DiT (12 layers, 1024 hidden) over a
64-dim AudioVAE codec (hop 640 at 16 kHz encode, 1920 at 48 kHz decode) with a 512-level FSQ bottleneck. Basalt serves
it through `/v1/audio/speech` under the `voxcpm2` architecture.

## Variants and features

- **Zero-shot cloning**: `input` plus `reference_wav_b64` with `reference_transcript` runs the continuation path (the
  prompt text and audio condition the generation); `reference_wav_b64` without a transcript, and the reference-only
  isolated-ref mode, are refused. Plain `input` synthesizes with no prompt audio.
- Text goes through the checkpoint's SentencePiece-style BPE: whole spans between special tokens, byte fallback,
  U+2581 word markers, and the release's `mask_multichar_chinese_tokens` split (multi-character CJK vocab entries
  expand to their characters; the table ships as pack metadata).
- Generation is 10 Euler flow-matching steps per 4-frame patch (each patch is 7680 output samples) with CFG 2.0 and a
  learned stop head; `max_frames` caps patches (default 2000), `seed` picks the flow noise stream (default 1986).
- The KV arena holds 8192 positions: prompt rows plus generated patches must fit.

## Runtime

- All MiniCPM4 stacks live in F32 buffers holding BF16-rounded values, reproducing torch's bf16 op semantics (fp32
  accum GEMM plus per-op bf16 rounding), exactly as the FireRedTTS3 runtime does; the AudioVAE is plain F32 with
  channel-major convolution layouts. BF16 SDPA emulates PyTorch's math backend bit-for-bit (the golden machine's
  torch uses it for every attention call).
- Flow noise is a port of torch's CUDA Philox 4x32-10 normal stream, drawn per patch exactly where the reference draws.
- The causal conv1d/convtranspose kernels are direct F32 ports with the reference's left-padding trim; the decoder
  trims the leading `context_len * 4` patches' samples off the decoded wave, as the release does.
- Concurrent requests synthesize on one thread per slot, each on its own stream and cuBLAS handle; a slot's output is
  bit-identical to a serial run.

## Accuracy

`voxcpm2_runtime_test` checks the pack against committed Python-reference goldens (dumped by the release at
SEED 1986). The 32-token golden text encoding is exact. The prefill lm/residual/dit hiddens and the step-0 patch
match the reference bit-for-bit; every generated patch of the zero-shot run (all 46 frames, with their per-frame
hiddens and stop flags) was verified bit-exact against the reference through the frame dumps. The AudioVAE encode
is within cosine 0.99998 of the reference (its golden is a CUDA-vs-CUDA F32 kernel-order difference), the decode
is at cosine 0.999999, and the zero-shot and continuation e2e waves sit at cosine 0.999998 and 0.9997 against
their reference waves (wave goldens are stored BF16). Two concurrent syntheses are bit-identical to a serial run.

## Convert

```sh
python3 tools/convert/convert.py --checkpoint DIR --out voxcpm2.basalt
```

`DIR` is the release directory (`config.json`, `model.safetensors`, `audiovae.safetensors`, `tokenizer.json`). The
converter records the geometry, the special token ids and the CJK-split table in pack metadata and writes the
tokenizer as a whole-span SentencePiece-style BPE.

## Run

```sh
bin/basalt serve --model voxcpm2.basalt
```

`POST /v1/audio/speech` accepts `input`, `reference_wav_b64`, `reference_transcript`, `max_frames`, `seed`,
`response_format` (`wav` or `pcm`), and `stream`. Output is 48 kHz mono.

## Tests

| Variable | Used by |
|---|---|
| `BASALT_VOXCPM2_PACK` | `voxcpm2_runtime_test` (skips with status 77 when unset) |

```sh
ctest --test-dir build -R voxcpm2 --output-on-failure
```
