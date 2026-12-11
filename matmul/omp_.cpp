#include "omp_.h"

void OMPMatmul(const Matrix &A, const Matrix &B, Matrix &C, int threads) {
#pragma omp parallel for num_threads(threads)
    for (size_t i = 0; i < C.S; ++i) {
        for (size_t j = 0; j < C.S; ++j) {
            float ij = A(i, j);
            for (size_t k = 0; k < C.S; ++k) {
                C(i, k) += ij * B(j, k);
            }
        }
    }
}

void OMPMatmulVectorization(const Matrix &A, const Matrix &B, Matrix &C, int threads) {
#pragma omp parallel for num_threads(threads)
    for (size_t i = 0; i < C.S; ++i) {
        for (size_t j = 0; j < C.S; ++j) {
            float ij = A(i, j);
#pragma omp simd
            for (size_t k = 0; k < C.S; ++k) {
                C(i, k) += ij * B(j, k);
            }
        }
    }
}
