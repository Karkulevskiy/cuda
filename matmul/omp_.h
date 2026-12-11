#pragma once
#include "matrix.h"
#include <algorithm>
#include <cstddef>
#include <omp.h>

template <typename MatmulFunc>
double RecordOmp(MatmulFunc matmul_fn, const Matrix &A, const Matrix &B,
                 Matrix &out, int threads, size_t iterations) {
    const size_t warmup = iterations < 3 ? iterations : 3;
    for (size_t j = 0; j < warmup; ++j) {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        matmul_fn(A, B, out, threads);
    }

    double total_ms = 0.0;
    for (size_t iter = 0; iter < iterations; ++iter) {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        double start = omp_get_wtime();
        matmul_fn(A, B, out, threads);
        double stop = omp_get_wtime();
        total_ms += (stop - start) * 1000.0;
    }

    return total_ms / static_cast<double>(iterations);
}

void OMPMatmul(const Matrix &A, const Matrix &B, Matrix &C, int threads);
void OMPMatmulVectorization(const Matrix &A, const Matrix &B, Matrix &C, int threads);
