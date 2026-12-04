#include "omp_.h"
#include <cmath>
#include <cstdlib>
#include <omp.h>

void OmpSoftMax(const float *in, float *out, size_t row_size) {
    float probs_sum = 0;

    for (size_t i = 0; i < row_size; ++i) {
        auto prob = expf(in[i]);
        out[i] = prob;
        probs_sum += prob;
    }

    float inv_probs_sum = 1.f / probs_sum;
    for (size_t i = 0; i < row_size; ++i) {
        out[i] = out[i] * inv_probs_sum;
    }
}

void OmpVectorizationSoftMax(const float *in, float *out, size_t row_size) {
    float probs_sum = 0;

#pragma omp simd reduction(+ : probs_sum)
    for (size_t i = 0; i < row_size; ++i) {
        auto prob = expf(in[i]);
        out[i] = prob;
        probs_sum += prob;
    }

    float inv_probs_sum = 1.f / probs_sum;

#pragma omp simd
    for (size_t i = 0; i < row_size; ++i) {
        out[i] = out[i] * inv_probs_sum;
    }
}
