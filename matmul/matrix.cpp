#include "matrix.h"
#include <random>

Matrix GetMatrix(size_t S) {
    static std::mt19937 gen(std::random_device{}());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Matrix m{S, std::vector<float>(S * S)};
    for (float &val : m.data) {
        val = dist(gen);
    }
    return m;
}

Matrix Empty(size_t S) { return Matrix{S, std::vector<float>(S * S, 0.0f)}; }
