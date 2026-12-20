// src/models/qwen3tts/runtime.cu - Qwen3-TTS 12Hz inference on CUDA: text prompt, Talker, code predictor,
// 12Hz speech tokenizer decoder.
#include "runtime.hpp"

#include "pack.hpp"

#include "basalt/core/resample.hpp"
#include "basalt/platform/memory.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>


namespace basalt::models::qwen3tts {

#include "kernels.cuh"
#include "host_mel.cuh"
#include "impl.cuh"
#include "synthesize.cuh"

}  // namespace basalt::models::qwen3tts
