# Fish Drama 3 on Basalt

This fork runs **Fish Drama 3** speech on [Basalt](https://github.com/jesdga95/basalt), a local inference engine for NVIDIA Blackwell GPUs. A Drama 3 pack holds the Qwen3.5-family backbone, the audio tower, and the DAC codec. The server returns 44.1 kHz mono WAV, or streamed PCM.

Coding agents: read [docs/agents.md](docs/agents.md) first.

## What it does

- Speaks text with a speaker tag `<|speaker:0|>` through `<|speaker:15|>`. Text with no tag uses speaker 0.
- Clones a short reference WAV when the request includes the reference transcript.
- Streams PCM after the first frames, then in larger chunks.
- Still loads the other Basalt packs this tree builds. Speech is only for a `fishdrama3` pack.

## Requirements

- An NVIDIA Blackwell GPU: sm_120 on Linux or Windows x64, or sm_121 on a DGX Spark or RTX Spark. See [platforms](docs/platforms.md).
- An NVIDIA driver of the R580 branch or newer, and CUDA 13. Windows needs `cublas64_13.dll` and `cublasLt64_13.dll` beside `basalt.exe` or on `PATH`.
- To build: CMake 3.30+, and Visual Studio 2022+ on Windows or GCC 13+ and Ninja on Linux.
- Enough VRAM for the backbone, tower, and codec. Fish Drama 3 keeps 5120 MiB free for the speech assets loaded on the first speak request.

## Build

```sh
git clone -b fishdrama3-tts-baseline https://github.com/RollingBack/basalt.git
cd basalt
cmake --workflow --preset release
```

The preset writes `bin/basalt` (`bin\basalt.exe` on Windows). Check the machine with `bin/basalt doctor`, or `.\bin\basalt.exe doctor` in PowerShell. Build details: [building](docs/building.md).

## Pack

There is no public Drama 3 pack download on this branch. Convert a Fish Drama 3 checkpoint and a codec dump:

```sh
python tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --codec-npz CODEC.NPZ --out PACK.basalt
```

`CODEC.NPZ` is a dump of the checkpoint's `codec.pth`: F32 tensors as stored, BF16 tensors as their uint16 view, bools as uint8. Omit `--experts-mxfp8 0-39` to store the experts as NVFP4.

## Serve

```sh
bin/basalt serve --model PACK.basalt --max-context 4096
```

On Windows: `.\bin\basalt.exe serve --model PACK.basalt --max-context 4096`. The console logs `loaded` when the backbone is ready. The tower and codec load on the first speech request. Concurrent speech requests batch across slots with `--max-running N` (default 1); the slot order rotates each round.

```sh
curl -sS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"basalt","input":"<|speaker:0|> Hello.","max_frames":24}' --output speech.wav
```

Stream PCM with `"stream": true` and `"response_format": "pcm"`. A clone request adds `reference_wav_b64` and `reference_transcript`. `max_frames` is 1 to 2048; the default is 600.

## Performance

Measured on an RTX PRO 6000 Blackwell Workstation Edition (96 GB, 600 W power limit, CUDA 13.5 driver) with the NVFP4 pack, `--max-context 4096`, `stream: true`, `response_format: "pcm"`, warm server (first speech request loads the tower and codec):

| Configuration | Request batch | Wall | Throughput | Steady frames/round | GPU | VRAM |
|---|---|---|---|---|---|---|
| `--max-running 4` | 4 requests, 84 s audio | 5.2 s | 16.2 audio-s/s | 4 frames / 10.6 ms (~17 audio-s/s) | 90–98 %, ~400–440 W | 23.3 GB |
| `--max-running 8` | 8 requests, 152 s audio | 7.2 s | 21.0 audio-s/s | 8 frames / 14–16 ms (~22–23 audio-s/s) | 90–98 %, ~400 W | 32.3 GB |

Per-round steady breakdown at `--max-running 4`: tower decode ~3.9 ms, backbone window ~4.4 ms, DAC push/host ~1.0 ms, mix/head ~0.35 ms. At `--max-running 8`: tower ~5.3–7.0 ms, backbone ~5.7–7.0 ms (dense products and most small kernels amortize across the batch).

What is in this branch for speech throughput:

- **Batched tower decode and prefill**: all active slots run one n-token GEMM per layer through a captured CUDA graph (weights read once per frame instead of once per slot); prompt prefill rows from all slots are batched the same way.
- **Attention**: the 512-thread gated attention kernel splits scores and values across warps with two-position unrolling; residual-codebook head GEMV computes only the legal residual codebook rows.
- **SPEAK streaming**: audio frame lines are written with one `fwrite`; the engine's stdout is unbuffered and a `printf` of a 43 KB base64 line blocked ~20 ms per emit chunk.
- **DAC**: dense `conv1d` uses 64×128 shared-memory tiles, `conv_transpose` is tiled per output phase, and `split_qkv` / `rope_abs` are parallelized over elements. Streamed vs whole-utterance GPU output matches at `rel_l2 ≈ 8e-6`.

Notes: the first speech request after server start loads the tower and codec and takes a few seconds; `--max-running 8` improves aggregate throughput about 30 % over 4 at the cost of higher per-request latency. Run clients with as many workers as server slots (e.g. `--workers 8`). Prompt prefill for long chunks and single-request tails are outside the steady frame numbers.

## License

MIT. See [LICENSE](LICENSE). This fork starts from [jesdga95/basalt](https://github.com/jesdga95/basalt). Upstream contributors are listed [there](https://github.com/jesdga95/basalt/graphs/contributors).
