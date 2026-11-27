#pragma once
#include <random>
#include <vector>

struct Matrix {
    size_t M;
    size_t N;
    std::vector<float> data;

    float &operator()(size_t i, size_t j) { return data[i * N + j]; }
    const float &operator()(size_t i, size_t j) const { return data[i * N + j]; }

    float *raw() { return data.data(); }
    const float *raw() const { return data.data(); }
};

Matrix GetMatrix(size_t M, size_t N);

Matrix Empty(size_t M, size_t N);
