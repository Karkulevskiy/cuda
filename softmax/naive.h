#pragma once
#include <cstddef>

void NaiveSoftMax(float *in, float *out, size_t row_size);
float RecordNaive(const float *in, float *out, size_t M, size_t N, size_t iterations);