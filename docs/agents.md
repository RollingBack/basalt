# Agents

This file is the checkout, build, run, and test path for the `fishdrama3-tts-baseline` branch of [RollingBack/basalt](https://github.com/RollingBack/basalt). Before changing or benchmarking the tree, read [AGENTS.md](../AGENTS.md) and follow [CONTRIBUTING.md](../CONTRIBUTING.md).

## Checkout and build

```sh
git clone -b fishdrama3-tts-baseline https://github.com/RollingBack/basalt.git
cd basalt
cmake --workflow --preset release
```

The release workflow builds every model, including Fish Drama 3, into `bin/`. It does not build tests. To build tests:

```sh
cmake --preset release -DBUILD_TESTING=ON
cmake --build --preset release
```

On Windows the executable is `bin\basalt.exe`. PowerShell does not accept `&&`; run commands one after another. Check the machine with `.\bin\basalt.exe doctor`.

## Pack

A speech run needs a local `.basalt` pack with the backbone, audio tower, and codec. This branch publishes no pack download.

```sh
python tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --codec-npz CODEC.NPZ --out PACK.basalt
```

`DIR` is a Fish Drama 3 checkpoint (`fish_omni`). `CODEC.NPZ` is a dump of that checkpoint's `codec.pth`. Without `--experts-mxfp8`, the experts are NVFP4.

## Run

```sh
bin/basalt serve --model PACK.basalt --max-context 4096
```

Windows: `.\bin\basalt.exe serve --model PACK.basalt --max-context 4096`. Wait until the console logs `loaded`. The first `POST /v1/audio/speech` loads the tower and codec.

For concurrent production add `--max-running N` (and give the client `N` workers so the slots are actually filled). Measured on an RTX PRO 6000 Blackwell Workstation Edition (96 GB, 600 W, NVFP4 pack, `stream: true`, `response_format: "pcm"`, warm server):

| `--max-running` | Batch | Wall | Throughput | Steady round | VRAM |
|---|---|---|---|---|---|
| 4 | 4 requests / 84 s audio | 5.2 s | 16.2 audio-s/s | ~10.6 ms per 4 frames (~17 audio-s/s) | 23.3 GB |
| 8 | 8 requests / 152 s audio | 7.2 s | 21.0 audio-s/s | ~14–16 ms per 8 frames (~22–23 audio-s/s) | 32.3 GB |

GPU is 90–98 % busy at ~400–440 W in steady state; `--max-running 8` is ~30 % faster in aggregate than 4, with proportionally longer per-request latency. The first speech request after server start is slower (tower/codec load plus DAC warmup, a few seconds).

```sh
curl -sS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"basalt","input":"<|speaker:0|> Hello.","max_frames":24}' --output speech.wav
```

| Field | Meaning |
|---|---|
| `input` | Text to speak. A missing `<|speaker:N|>` tag becomes speaker 0. `N` is 0 to 15. |
| `voice` | Used only when `input` has no speaker tag. A digit selects that speaker. |
| `max_frames` | 1 to 2048. Default 600. |
| `response_format` | `wav` (default) or `pcm`. |
| `stream` | `true` returns `audio/pcm`, 44.1 kHz mono s16le. |
| `reference_wav_b64` | Reference WAV for a clone. |
| `reference_transcript` | Required with `reference_wav_b64`. |
| `references` | Tiny Podcast: ordered array of at least two `{reference_wav_b64, reference_transcript}` objects. |
| `temperature`, `top_p`, `top_k`, `seed` | Optional sampling. |

A non-speech pack answers `/v1/audio/speech` with 501. Other `/v1/audio/*` paths stay unimplemented.

## Tests

Set the pack and fixtures, then run the Fish Drama 3 tests. A missing pack skips a GPU test with status 77.

| Variable | Used by |
|---|---|
| `BASALT_FISHDRAMA3_PACK` | tower, DAC, and TTS tests |
| `BASALT_FISHDRAMA3_DAC_FIXTURE` | `fishdrama3_dac_cuda_test`, directory with `codes.npy` |
| `BASALT_FISHDRAMA3_TTS_FIXTURE` | `fishdrama3_tts_smoke`, directory with `prompt_frames.npy` |

```sh
ctest --test-dir build -R fishdrama3 --output-on-failure
```

On a Windows Visual Studio build, add `-C Release`. `fishdrama3_prompt_test` needs no pack.

Server protocol tests, after `uv sync --group test`:

```sh
.venv/bin/python -m pytest serve/tests/test_speak_protocol.py -q
```

On Windows the interpreter is `.venv\Scripts\python.exe`.

## Scope

Fish Drama 3 code lives in `src/models/fishdrama3/`, `tools/convert/checkpoint_fishdrama3.py`, and the SPEAK path in `src/program/serve/session_speak.cpp` and `serve/handler_audio.py`. The backbone loader is shared with `qwen35`. Do not commit `tmp_*` scripts, smoke logs, or local pack paths.

Do not push or publish without the user's approval.
