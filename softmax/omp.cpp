#include "matrix.h"
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <omp.h>
#include <vector>

void OmpSoftMax(float *in, float *out, size_t row_size) {
    float probs_sum = 0;

    for (size_t i = 0; i < row_size; ++i) {
        auto prob = std::exp(in[i]);
        out[i] = prob;
        probs_sum += prob;
    }

    for (size_t i = 0; i < row_size; ++i) {
        out[i] = out[i] / probs_sum;
    }
}

void OmpVectorizationSoftMax(float *in, float *out, size_t row_size) {
    float probs_sum = 0;

#pragma omp simd reduction(+ : probs_sum)
    for (size_t i = 0; i < row_size; ++i) {
        auto prob = std::exp(in[i]);
        out[i] = prob;
        probs_sum += prob;
    }
#pragma omp simd
    for (size_t i = 0; i < row_size; ++i) {
        out[i] = out[i] / probs_sum;
    }
}

int main() {
    auto s = std::vector<size_t>{128, 256, 512, 1024, 2048, 4096, 8192};
    for (auto threads : {1, 2, 4}) {
        for (size_t N : s) {

            size_t M = 1024;
            auto empty = Empty(M, N);
            auto matrix = GetMatrix(M, N);
#pragma omp parallel for num_threads(threads)
            for (size_t i = 0; i < M; ++i) {
                OmpSoftMax(&matrix(i, 0), &empty(i, 0), N);
            }
#pragma omp parallel for num_threads(threads)
            for (size_t i = 0; i < M; ++i) {
                OmpVectorizationSoftMax(&matrix(i, 0), &empty(i, 0), N);
            }

            empty = Empty(N, M);
            matrix = GetMatrix(N, M);
#pragma omp parallel for num_threads(threads)
            for (size_t i = 0; i < N; ++i) {
                OmpSoftMax(&matrix(i, 0), &empty(i, 0), N);
            }
#pragma omp parallel for num_threads(threads)
            for (size_t i = 0; i < N; ++i) {
                OmpVectorizationSoftMax(&matrix(i, 0), &empty(i, 0), N);
            }
        }
    }
}
