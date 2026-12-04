#pragma once
#include "utils.h"
#include <cstddef>
#include <vector>

struct CudaTimes {
    float naive_ms;
    float pro_ms;
};

CudaTimes RunCudaSoftMax(const float *host_in, float *host_out_naive, float *host_out_pro, size_t M,
                         size_t N, size_t iterations);
