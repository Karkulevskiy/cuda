#pragma once
#include "utils.h"

CudaTimes RunCudaMatmul(const MatrixView &host_A, const MatrixView &host_B,
                        MatrixView &host_C_naive, MatrixView &host_C_shared,
                        MatrixView &host_C_register, size_t iterations);
