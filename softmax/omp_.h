#pragma once
#include "matrix.h"
#include "utils.h"
#include <cstddef>
#include <omp.h>

template <typename SoftMaxFunc>
double RecordOmp(SoftMaxFunc softmax_fn, const Matrix &in, Matrix &out, int threads,
                 size_t iterations) {
    size_t rows = in.M;
    size_t cols = in.N;

    // warmup
    for (size_t j = 0; j < 3; ++j) {
#pragma omp parallel for num_threads(threads)
        for (size_t i = 0; i < rows; ++i) {
            softmax_fn(&in(i, 0), &out(i, 0), cols);
        }
    }

    double start = omp_get_wtime();
    for (size_t iter = 0; iter < iterations; ++iter) {
#pragma omp parallel for num_threads(threads)
        for (size_t i = 0; i < rows; ++i) {
            softmax_fn(&in(i, 0), &out(i, 0), cols);
        }
    }
    double stop = omp_get_wtime();

    return ((stop - start) / static_cast<double>(iterations)) * 1000.0;
}

void OmpSoftMax(const float *in, float *out, size_t row_size);
void OmpVectorizationSoftMax(const float *in, float *out, size_t row_size);
