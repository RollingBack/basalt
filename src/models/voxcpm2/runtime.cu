// src/models/voxcpm2/runtime.cu - VoxCPM2 inference on CUDA: MiniCPM4 base/residual LM, local encoder,
// unified LocDiT CFM sampler, FSQ and the AudioVAE codec.
#include "runtime.hpp"

#include "pack.hpp"

#include "basalt/core/resample.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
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

namespace basalt::models::voxcpm2 {

#include "impl.cuh"
#include "ops.cuh"
#include "synthesize.cuh"

}  // namespace basalt::models::voxcpm2
