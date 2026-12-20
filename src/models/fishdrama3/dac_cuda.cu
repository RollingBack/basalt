// src/models/fishdrama3/dac_cuda.cu - Drama 3 DAC decode on device FP32.
#include "basalt/models/fishdrama3/dac_cuda.hpp"

#include "basalt/core/progress.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>


namespace basalt::models::fishdrama3 {

#include "dac_detail.cuh"
#include "dac_impl.cuh"

}  // namespace basalt::models::fishdrama3
