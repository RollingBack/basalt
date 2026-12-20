// src/models/fishdrama3/tower_cuda.cu - Fish Drama 3 audio-codebook tower on CUDA.
#include "basalt/log.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>


namespace basalt::models::fishdrama3 {

#include "tower_kernels.cuh"
#include "tower_impl.cuh"
#include "tower_launch.cuh"

}  // namespace basalt::models::fishdrama3
