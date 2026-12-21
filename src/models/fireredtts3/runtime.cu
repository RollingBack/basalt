// src/models/fireredtts3/runtime.cu - FireRedTTS3 Base/Instruct inference on CUDA: Qwen3-1.7B backbone,
// PatchEncoder, flow DiT, RedAE 24 kHz codec and the CAM++ 512 speaker encoder.
#include "runtime.hpp"

#include "pack.hpp"

#include "basalt/core/resample.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kernels.cuh"
#include "host.cuh"

namespace basalt::models::fireredtts3 {

#include "impl.cuh"
#include "ops.cuh"
#include "synthesize.cuh"

}  // namespace basalt::models::fireredtts3
