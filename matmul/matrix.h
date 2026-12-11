#pragma once
#include <cstddef>
#include <vector>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
struct MatrixView {
    size_t S;
    float *data;

    HD float &operator()(size_t i, size_t j) { return data[i * S + j]; }

    HD const float &operator()(size_t i, size_t j) const { return data[i * S + j]; }
};

struct Matrix {
    size_t S;
    std::vector<float> data;

    float &operator()(size_t i, size_t j) { return data[i * S + j]; }
    const float &operator()(size_t i, size_t j) const { return data[i * S + j]; }

    float *raw() { return data.data(); }
    const float *raw() const { return data.data(); }
};

Matrix GetMatrix(size_t S);
Matrix Empty(size_t S);
