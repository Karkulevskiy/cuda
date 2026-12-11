#include "naive.h"
#include <algorithm>
#include <chrono>

void NaiveCPUMatmul(const Matrix &A, const Matrix &B, Matrix &C) {
    for (size_t i = 0; i < C.S; ++i) {
        for (size_t j = 0; j < C.S; ++j) {
            float ij = A(i, j);
            for (size_t k = 0; k < C.S; ++k) {
                C(i, k) += ij * B(j, k);
            }
        }
    }
}

float RecordNaive(const Matrix &A, const Matrix &B, Matrix &C, size_t iterations) {
    const size_t warmup = iterations < 3 ? iterations : 3;
    for (size_t i = 0; i < warmup; ++i) {
        std::fill(C.data.begin(), C.data.end(), 0.0f);
        NaiveCPUMatmul(A, B, C);
    }

    double total_ms = 0.0;
    for (size_t it = 0; it < iterations; ++it) {
        std::fill(C.data.begin(), C.data.end(), 0.0f);
        const auto start = std::chrono::high_resolution_clock::now();
        NaiveCPUMatmul(A, B, C);
        const auto stop = std::chrono::high_resolution_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(stop - start).count();
    }

    return static_cast<float>(total_ms / static_cast<double>(iterations));
}
