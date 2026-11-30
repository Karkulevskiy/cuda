#pragma once

struct CudaMetrics {
    float naive_ms;
    float pro_ms;
};

void RunCudaSoftMax(float *host_in, float *host_out, size_t M, size_t N);
