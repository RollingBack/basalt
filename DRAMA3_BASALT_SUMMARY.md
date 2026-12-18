# Drama 3 × basalt × Orpheus — 会话总结

2026-12-18 夜。从"试试 SuperAIBox 上的 TTS"开始,一路做到"basalt 原生跑通 Drama 3 的大脑"。

---

## 1. 环境盘点

### 本地 Windows(这台机器)
- **GPU**: NVIDIA RTX PRO 6000 Blackwell Workstation Edition,96GB(sm_120),驱动 621.47 / CUDA 13.5
- **RAM**: 93.4GB
- **工具链**: CUDA 13.0 toolkit(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0`)、VS 2022 BuildTools(MSVC 14.44)与 VS 18(2026)、CMake 3.31、Ninja、uv、Python 3.13
- **WSL2**: Ubuntu,**mirrored 网络模式**(WSL 服务直接以 Windows IP 暴露;netstat 看不到 WSL 监听属正常)

### 各资产位置
| 资产 | 路径 | 说明 |
|---|---|---|
| basalt release | `D:\basalt` | 编译好的引擎(v0.8.0),正serve Qwen4-35B-A3B(=本助手,:8080) |
| **basalt 源码** | `D:\basalt-src` | clone 自 jesdga95/basalt @ e42467d,已带 fishdrama3 魔改,`build/` + `.venv` |
| fish-speech 仓库 | `D:\fish-speech` | Drama 3 的参考实现(torch),M3b 的活文档 |
| Drama 3 原版权重 | `D:\models\fishaudio-drama-3` | FP8 checkpoint,15 shards 38.7GB,62,245 张量 |
| codec 转储 | `D:\models\drama3-codec.npz` | codec.pth(1.87GB,541 张量)经 WSL torch dump |
| **fishdrama3 pack ×2** | `D:\models\drama3-fishdrama3-nvfp4.basalt`(23.8GB)<br>`D:\models\drama3-fishdrama3-mxfp8.basalt`(37.9GB) | 本次转换产物,均验证通过 |
| audio.cpp | `D:\audio.cpp` | 源码 + 今天中午构建的 windows-cuda-release(等 GGUF,流量原因搁置) |
| Orpheus TTS | SuperAIBox `john@10.232.196.140:8080` | 见下 |

### SuperAIBox(远程,Ubuntu 24.04,RTX 4070 Ti SUPER 16GB)
- `~/orpheus-tts-local/`:Orpheus TTS(vLLM 0.35 + SNAC 24kHz),`orpheus.service`(user systemd),模型 `~/models/orpheus-3b-0.1-ft`
- WSL 侧:`~/start-drama3-webui.sh`(fish-speech api_server,PORT 默认 8080)、`~/sglang-omni-deploy/.venv`(torch,codec dump 用)、`~/drama3-server-8081.log`
- 启动命令:`wsl bash -lc 'nohup env PORT=8081 ~/start-drama3-webui.sh >> ~/drama3-server-8081.log 2>&1 &'`(重载 ~5 分钟,9p 读盘税)

---

## 2. 做了什么

### 2.1 Orpheus(SuperAIBox)— 测试 + 四处魔改
服务本身 611 行,简单直接:音色 = 文本前缀 `f"{voice}: {text}"`,SNAC 音频 token → 解码。

**魔改(原件备份 server.py.bak):**
1. 删音色白名单 → 任意名字可用(验证:`smeagol` 出正常的声音)
2. SNAC 越界 token 自动换 seed 重试 ×3(救活 jess/zoe/mia 的确定性 500)
3. `MAX_MODEL_LEN` 2048 → 4096(长文 23s 掐断 → 46s 上限)
4. `build_prompt_ids` 支持空 voice(无 prefix 模式)

**测试结论(同一篇 ~75 词英文长文):**
- 8/9 音色自然读完整文(finish=stop),19-35s,**天然语速差 128-236 wpm**(多角色素材)
- leah 在 1900-2800 token 段结构性故障(7 种配置全灭)→ **分块拼接救援成功**(33.5s 全文)
- 舞台指示 `(whispering, slowly)` 生效(同句 3.6s → 8.0s);`<laugh>/<sigh>` 标签生效
- **单次生成多角色 = 失败**(读完第一句就 EOS)→ 逐句合成 + 字节级拼接可行(`dlg_stitched.wav` 19.6s)
- 中文完全不能用;RTF ~0.94
- 判定:英文有声书(克制表达)合适;中文/克隆/流式需要换模型或微调

### 2.2 Drama 3 on WSL(fish-speech torch,FP8 原版)
- 部署到 `localhost:8081`(fish-speech api_server + awesome_webui),nohup 脱离 shell 生命周期
- 实测:哭腔 demo 8.1s(RTF 0.37)、中文对话 11.7s、**四角色对话单请求 20.8s**、中英混读 8.9s、黄色笑话两则照讲不拒绝
- 性能:29-58 帧/s(短输出 60、长生成 ~29),峰值显存 41.5GiB,加载 5.2 分钟(其中 backbone 4m22s 是 9p 读盘)
- 引擎细节:CUDA graph kv buckets(1024/2048/4096/10240),codec 21.5 帧/s @ 44.1kHz,长文自动分块(1024 token/chunk)
- **现已停**(为 basalt 冒烟腾显存;WSL 里只剩守护进程)

### 2.3 引擎选型调研
Drama 3 运行时生态:SGLang-Omni(官方,Linux)、vLLM-Omni(官方,H100 RTF 0.28/首音频 126ms,48GB+)、audio.cpp(社区 C++,非 llama.cpp,24GB 卡 2.6× 实时)、basalt(本地,需移植)、MLX(Mac)。
结论:fish-speech torch 是参照系;audio.cpp 等 WiFi 下载 GGUF;basalt 移植开工。

### 2.4 basalt 魔改(M1 → M3a)★ 主线
**架构判断**:Drama 3 backbone = Qwen3.5-35B-A3B 初始化(40 层 = 30 GDN + 10 full-attn,hidden 2048,256 专家 top-8 + 1 共享)——与 basalt 的 qwen35moe 栈同构,张量命名逐键一致(`model.language_model.layers.*`)。

**M1 构建**:`D:\basalt-src` clone + VS17 2022 generator + cuda toolset(preset 的 `$env{CUDA_PATH}` 不展开,须命令行传)+ `-DBASALT_MODELS=qwen35moe` → 引擎构建通过(~8 分钟)。VS18×CUDA 集成与 flag_table 是坑,见 §4。

**M2 转换器**:
- 新增 `tools/convert/checkpoint_fishdrama3.py`(~250 行):`FishDrama3Plan(MoePlan)` 复用 qwen35 的 GDN/MoE 规则;专家走 checkpoint_experts 的 fp8b 去量化 → NVFP4(144 对齐 padding)或 MXFP8;音频塔(192 张量)与 codec(541 张量)流式写入独立 section + JSON index;meta 加 `fishdrama3.audio.*` 几何键
- 小修:checkpoint_qwen35.py(vision/interval 守护 ×3)、checkpoint_experts.py(MXFP8 门放行 fp8 源)、convert.py(`--codec-npz` + fish_omni 分派)
- codec.pth → npz(WSL torch dump,bf16 存 u16 视图)
- **产物**:NVFP4 pack 23.8GiB(13 sections,245.8s 转换)+ MXFP8 pack 37.9GiB,verify 全过(kv 几何/音频键/tokenizer 252288 全对)

**M3a C++ 注册**(10 处):
- `registry_table.cpp`:`{"Fish Drama 3", "fishdrama3", "fishdrama3", 40, 2048, 256, "", nullptr}`
- `qwen35/adapter.cpp`:Adapter arch 参数化 + `basalt::models::fishdrama3::make_adapter()`(qwen35moe 同款转发)
- `qwen35/meta.hpp`:`family_arch()` 三架构分派(kv 前缀跟随)、validate/describe 放行、**全零 rope.dimension_sections 守护**(drama3 无 mrope)
- cmake:`models.cmake` 注册名、`model_libs.cmake` INTERFACE stub(`model_fishdrama3 → model_qwen35`)、`programs.cmake` vision 门
- `tools/flags/gen.py` 重生成 flag_table.inc

**M3a 冒烟(验收 ✓)**:
- `basalt doctor` → no problems
- one-shot 生成(prompt = Orpheus 测试文首句):prefill 133ms,**96 tokens / 264ms = 363 tok/s**
- 续写连贯且带 markdown 结构("AI Winter / *Late 1970s…* / *Why it happened:*")——**Qwen 保留度实锤**,语音训练没冲掉文字能力

---

## 3. 做到哪一步了

| 里程碑 | 状态 |
|---|---|
| M1 源码 + 工具链 + 引擎构建 | ✅ |
| M2 转换器 + 双 pack(NVFP4/MXFP8)| ✅ |
| **M3a fishdrama3 注册 + 加载 + 文本生成** | ✅ **363 tok/s,续写连贯** |
| M3a 审计修补(flags / convert 门禁 / audio meta) | ✅ 2026-12-18 续 |
| M3b 音频头 C++ 移植(音频塔 + 逐帧循环 + DAC codec) | ✅ **E2E wav 冒烟通过**(2026-12-18): dense embeddings/hidden 缝 + tower CPU + DAC CPU(rel_l2≈0.003 vs torch) + `fishdrama3_tts_smoke` → `basalt_tts.wav` |
| **M4 serve 路由(/v1/audio/speech + stream + clone)** | ✅ **2026-12-18**: SPEAK 协议 + HTTP wav/PCM + 短参考克隆 |
| audio.cpp GGUF(等 WiFi) | ⬜ 搁置 |
| Orpheus 中文微调(可选) | ⬜ 未立项 |

Drama 3 在 basalt 里已是"**会说话的产品面**"(M4):NVFP4 pack 上 `POST /v1/audio/speech` 出 wav/流式 PCM,SPEAK 线协议带 `A`/`DONE`/`STOP`,DAC encoder 支持短参考克隆。M3b 库路径仍可用(`fishdrama3_tts_smoke` → `basalt_tts.wav`)。

### 3.1 M1–M3a 审计(2026-12-18 续)

已修:
1. **`data/flags.toml` 漏挂 `fishdrama3`**:16 处 `qwen35moe` 列表(含 `--kv`/`--kv-resident`/`--rope-*`/`--spec`/`--draft-log`/`--diag-tree-verify`)未含新架构 → 位图 `0x3ef` 等刻意跳过 bit4;已并入并 `tools/flags/gen.py` 重生 `flag_table.inc`(draft-log=`0x3ff`)
2. **`convert.py` fish_omni 未强制 `--codec-npz`**:缺文件时拖到 `write_sections` 才炸;现提前 `ap.error`
3. **pack audio meta 缺塔几何**:原只有 sample_rate/codebooks/token ids;现补 `dim`/`intermediate_size`/`n_head`/`n_local_heads`/`head_dim`/`rope_base`/`rotary_percent`/`norm_eps`/`vq_backbone_codebooks`/`residual_codebook`(需**重转 pack**才写入;旧 pack 文本冒烟不受影响)

已知未修 / M3b 陷阱:
1. **`core::Json::kJsonArrayKeep = 64`**:`audio_tower.index`(192)与 `codec.index`(541)若走 `parse_json` 会静默截断 → 加载须用 `program::json::Scan`,勿走 meta Json
2. **MXFP8 pack 仍不能加载**(专家几何写死 NVFP4 blob)——总结 §4.4 原样
3. **现有 NVFP4/MXFP8 pack 无新 audio.* 键**——C++ 侧应对旧 pack 回退 Drama3 常量,或重转
4. ~~引擎不读 `audio_tower`/`codec`~~ — M3b/M4 已读(lazy bind on SPEAK / tts_smoke)
5. **`loaded.cpp` 曾把 `o.arch`/`rope_keys` 写死 qwen35moe**(忽略 fishdrama3 前缀)——已改 `family_arch(gg)`
6. **分层约束**(adding-a-model.md):`src/models/fishdrama3/` 不得 `#include models/qwen35/*`;终态应是独立 `model_fishdrama3` 链 `dense`,当前 `fishdrama3_audio` + qwen35 转发是过渡态

---

## 4. 踩过的坑(备忘)

1. **PowerShell → wsl/ssh 引号**:`$HOME`/`$(...)` 被 PS 展开;`pkill -f api_server` 自匹配杀掉自己的 bash(用 `api_server[.]py`);PS `>` 重定向是 UTF-16
2. **basalt preset**:`toolset "cuda=$env{CUDA_PATH}"` 不被这版 CMake 展开 → 命令行显式 `-T "cuda=…"` + `-G "Visual Studio 17 2022"`(VS18 2026 × CUDA 13 集成有问题)
3. **flag_table.inc / builtin_models.inc 由模型列表生成**:加模型必须 `python tools/flags/gen.py` + 重 configure;两模型构建下 `basalt-bench` 传 `--draft-log` 引擎不认(bench 冒烟改用 one-shot CLI)
4. **qwen35 加载器专家几何写死 NVFP4**:`kernels::moe::blob_bytes = (tail_offset+16+143)/144*144`(moe_ffn.cu:180)→ MXFP8 pack 尺寸不匹配被拒;MXFP8 转正需 layout-aware 加载(experts.layout 文本里本就有 blob_bytes)
5. **显存挤兑**:basalt serve(Qwen4)+ WSL drama3(41.5GB)合计吃满卡 → KV "0 MiB available";停 WSL 服务后 4096 上下文顺利。96GB 卡上三巨头(Qwen4 serve / drama3 torch / fishdrama3)不能同开
6. **MemoryError**:转换里 blob 双份累积(93GB 机器只剩 24GB 空闲时)→ 音频 section 全改流式 generator
7. **drama3 config 缺键**:`full_attention_interval`(从 layer_types 推导)、`image/video/vision_*_token_id`(无 vision)——model_kv/mmproj 加了守护
8. **MoePlan 的隐藏契约**:`__init__` 算 blob/pad、`make_kv` 硬编码模块级 ARCH——继承时都要自己接管
9. WSL 服务被 shell 工具 timeout SIGTERM → 常驻服务用 nohup 脱离

---

## 5. 接下来怎么做

### M3b:音频头移植 ✅(2026-12-18 完成并冒烟)
参照实现:`D:\fish-speech\fish_speech\models\text2semantic\fish_omni\`
- dense 缝:`DecodeRequest::embeddings` / `::hidden` + `Options::capture_hidden`;embeddings 路径强制 eager(不进 CUDA graph);`Session::embed_tokens`
- `fishdrama3_audio`:`raw_index` / `audio_meta` / `pack` / `tower_weights` / `tower_cpu` / **`dac_cpu`** / **`voice`**
- DAC:`from_indices` = RVQ lookup → post WindowLimitedTransformer(8L/窗128) → upsample×2 → Decoder×Snake+tanh;weight_norm 加载时折叠;`fishdrama3_dac_cpu_test` vs torch fixture **rel_l2≈0.0027**
- TTS 胶:`voice.cpp` prefill+逐帧(tower greedy)+DAC;入口 `fishdrama3_tts_smoke`(prompt_frames.npy → wav)
- 验收:`BASALT_FISHDRAMA3_PACK=…nvfp4.basalt` → `tts_smoke: ok — 32 frames (length), 65536 samples → …/basalt_tts.wav`
- 未做(属后续):CUDA graph 逐帧、RAS/reference sampling(当前 tower 为 greedy)、mp3/opus

### M4:serve 路由 ✅(2026-12-18)
- 引擎:`SPEAK <max_frames> … @seq` + JSON body(`text` / `reference_wav_b64`);流式 `A <n> <b64_pcm_s16le>` → `DONE`;`STOP` 可打断;缺 `audio_tower`/`codec` 时 `ERR`
- C++:`build_voice_frames`(speaker tags + 可选 ref codes)、`generate_voice` 每 K 帧 emit、`DacCpu::encode_wav` 克隆;CPU DAC/encode 路径打 `progress_beat` 防 60s stall
- Python:`serve/handler_audio.py` → `POST /v1/audio/speech`(wav 或 `stream`→`audio/pcm`);`ProcessEngine.speak`;`fishdrama3` dialect;`test_openai_surface` + `test_speak_protocol`
- 冒烟证据(NVFP4):
  - SPEAK 文本 → `D:/models/drama3-tts-fixture/speak_smoke.wav`
  - SPEAK 短参考克隆 → `…/speak_clone_smoke.wav`
  - HTTP wav → `…/http_speech.wav`(65580 B RIFF)
  - HTTP stream PCM → `…/http_speech_stream.wav`(65536 samples @ 44.1 kHz)
  - HTTP clone → `…/http_speech_clone.wav`
- 仍属后续:与 fish-speech api_server 同题听感 A/B、MXFP8 pack 加载

### 收尾项(按需)
- **MXFP8 pack 转正**:plan_experts 改读 experts.layout 的 blob_bytes + 专家内核按 gu_type 分派(qwen4exp 的 MXFP8 tensor-core tile 现成)→ 质量升级(KLD 0.039 档)
- **audio.cpp**:WiFi 下 `uv run hf download Jmica/Drama-3-GGUF drama-3-backbone-8bit-experts-Q4_K_S.gguf`(24.6GB)或本地转;expressive-medium GGUF 的行中指令/停顿修复值得 A/B
- **WSL drama3 恢复**:`wsl bash -lc 'nohup env PORT=8081 ~/start-drama3-webui.sh >> ~/drama3-server-8081.log 2>&1 &'`
- **Orpheus 中文微调**(可选):SNAC 预处理 + 50-300 句/人,SuperAIBox 可训

### 常用命令速查
```powershell
# basalt 冒烟生成
D:\basalt-src\bin\basalt.exe --model D:/models/drama3-fishdrama3-nvfp4.basalt `
  --tokens-file D:/models/smoke_tokens.txt --max-new 96 --max-context 4096 `
  --seed 7 --temperature 0.7 --top-p 0.9
# 重转换(NVFP4 / 加 --experts-mxfp8 0-39 得 MXFP8)
cd D:\basalt-src; .venv\Scripts\python.exe tools\convert\convert.py `
  --checkpoint D:/models/fishaudio-drama-3 --codec-npz D:/models/drama3-codec.npz --out <PACK>
# 重构建(改 C++/cmake 后)
cmake -B build -G "Visual Studio 17 2022" -A x64 -T "cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" -DBASALT_MODELS="qwen35moe;fishdrama3"
cmake --build build --config Release --parallel
# fishdrama3 TTS(本机 serve)
python -m serve.server --model D:/models/drama3-fishdrama3-nvfp4.basalt `
  --engine-bin D:/basalt-src/bin/basalt.exe --host 127.0.0.1 --port 18765 --max-context 4096 --lazy
# wav
curl http://127.0.0.1:18765/v1/audio/speech -H "Content-Type: application/json" `
  -d '{"model":"basalt","input":"<|speaker:0|> Hello.","max_frames":16}' --output speech.wav
# Orpheus(远程)
curl http://10.232.196.140:8080/v1/audio/speech -H "Content-Type: application/json" -d '{...}'
```

---

## 6. 产出文件索引

- `%TEMP%\opencode\`:tts_<音色>_full.wav ×9、dlg_stitched、leah_chunked、d3_dialogue/d3_chinese/d3_mix/d3_joke*/ctrl_*、tts_persona*、各 req_*.json 与 ps1 脚本
- `D:\models\`:drama3-fishdrama3-{nvfp4,mxfp8}.basalt、drama3-codec.npz、smoke_tokens.txt
- `D:\basalt-src\`:源码树全部魔改 + convert.log/convert2.log/build.log/build2.log + smoke_out.txt
- SuperAIBox:`~/orpheus-tts-local/server.py`(4 处魔改,.bak 原件)、`~/drama3-server-8081.log`
- `E:\misc\`:dump_codec.py、verify_pack.py、tok_smoke.py、decode_smoke.py、poll_drama3.sh
