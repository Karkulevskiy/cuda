#include "naive.h"
#include "matrix.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <vector>

void NaiveSoftMax(const float *in, float *out, size_t row_size) {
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

float RecordNaive(const float *in, float *out, size_t M, size_t N, size_t iterations) {
    // warmup
    for (size_t i = 0; i < 3; ++i) {
        for (size_t r = 0; r < M; ++r) {
            NaiveSoftMax(in + r * N, out + r * N, N);
        }
    }

    const auto start = std::chrono::high_resolution_clock::now();
    for (size_t it = 0; it < iterations; ++it) {
        for (size_t r = 0; r < M; ++r) {
            NaiveSoftMax(in + r * N, out + r * N, N);
        }
    }
    const auto stop = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    return total_ms / static_cast<double>(iterations);
}
