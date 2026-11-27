#include "matrix.h"
#include <random>
#include <vector>
// "2. Наборы размеров

// 2.1. Softmax (матрица [M x N]).

//   Для графиков с фиксированным M = 1024.
//       1024 x 128
//       1024 x 256
//       1024 x 512
//       1024 x 1024
//       1024 x 2048
//       1024 x 4096
//       1024 x 8192

//   Для графиков с фиксированным N = 1024.
//       128 x 1024
//       256 x 1024
//       512 x 1024
//       1024 x 1024
//       2048 x 1024
//       4096 x 1024
//       8192 x 1024

Matrix GetMatrix(size_t M, size_t N) {
    static std::mt19937 gen(std::random_device{}());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    Matrix m{M, N, std::vector<float>(M * N)};
    for (float &val : m.data) {
        val = dist(gen);
    }
    return m;
}

Matrix Empty(size_t M, size_t N) { return Matrix{M, N, std::vector<float>(M * N)}; }
