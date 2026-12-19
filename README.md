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

## License

MIT. See [LICENSE](LICENSE). This fork starts from [jesdga95/basalt](https://github.com/jesdga95/basalt). Upstream contributors are listed [there](https://github.com/jesdga95/basalt/graphs/contributors).
