#include "cuda_.h"
#include "matrix.h"
#include "utils.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err = call;                                                                    \
        if (err != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(err));                                                 \
            std::exit(EXIT_FAILURE);                                                               \
        }                                                                                          \
    } while (0)

static constexpr size_t TILE_SIZE_4 = 4;
static constexpr size_t TILE_SIZE_16 = 16;
static constexpr size_t TILE_SIZE_64 = 64;

__global__ void CudaNaiveMatmul(const MatrixView &A, const MatrixView &B, MatrixView &C) {
    auto col = blockDim.x * blockIdx.x + threadIdx.x;
    auto row = blockDim.y * blockIdx.y + threadIdx.y;
    if (row >= C.S || col >= C.S) {
        return;
    }

    float sum = 0.f;
    for (size_t k = 0; k < C.S; ++k) {
        // TODO: coascaled + broadcast
        sum += A(row, k) * B(k, col);
    }
    C(row, col) = sum;
}

__global__ void CudaSharedMatmul(const MatrixView &A, const MatrixView &B, MatrixView &C) {
    __shared__ float tile_A[TILE_SIZE_16][TILE_SIZE_16];
    __shared__ float tile_B[TILE_SIZE_16][TILE_SIZE_16];

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;

    size_t row = TILE_SIZE_16 * blockIdx.y + ty;
    size_t col = TILE_SIZE_16 * blockIdx.x + tx;

    float sum = 0.f;
    auto tiles = (C.S + TILE_SIZE_16 - 1) / TILE_SIZE_16;
    for (size_t t = 0; t < tiles; ++t) {
        auto col_a = t * TILE_SIZE_16 + tx;
        if (col_a < C.S && row < C.S) {
            tile_A[ty][tx] = A(row, col_a);
        } else {
            tile_A[ty][tx] = 0.f;
        }

        auto b_row = t * TILE_SIZE_16 + ty;
        if (b_row < C.S && col < C.S) {
            tile_B[ty][tx] = B(b_row, col);
        } else {
            tile_B[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (size_t k = 0; k < TILE_SIZE_16; ++k) {
            // TODO: shared memory bandwidth bound
            sum += tile_A[ty][k] * tile_B[k][tx];
        }

        __syncthreads();
    }

    if (row < C.S && col < C.S) {
        C(row, col) = sum;
    }
}

__global__ void CudaRegisterBlockMatmul(const MatrixView &A, const MatrixView &B, MatrixView &C) {
    __shared__ float tile_A[TILE_SIZE_64][TILE_SIZE_16];
    __shared__ float tile_B[TILE_SIZE_16][TILE_SIZE_64];

    const size_t row_in_64 = threadIdx.y * TILE_SIZE_4;
    const size_t col_in_64 = threadIdx.x * TILE_SIZE_4;

    const size_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const size_t num_threads = 256;
    const size_t block_size = TILE_SIZE_64 * TILE_SIZE_16;

    float acc[TILE_SIZE_4][TILE_SIZE_4] = {0.f};
    float reg_A[TILE_SIZE_4];
    float reg_B[TILE_SIZE_4];

    const auto num_tiles = (C.S + TILE_SIZE_16 - 1) / TILE_SIZE_16;
    for (auto t = 0; t < num_tiles; ++t) {
        for (auto i = tid; i < block_size; i += num_threads) {
            auto r = i / TILE_SIZE_16;
            auto c = i % TILE_SIZE_16;

            auto glob_r = blockIdx.y * TILE_SIZE_64 + r;
            auto glob_c = t * TILE_SIZE_16 + c;

            if (glob_r < C.S && glob_c < C.S) {
                tile_A[r][c] = A(glob_r, glob_c);
            } else {
                tile_A[r][c] = 0.f;
            }
        }

        for (auto i = tid; i < block_size; i += num_threads) {
            auto r = i / TILE_SIZE_64;
            auto c = i % TILE_SIZE_64;

            auto glob_r = t * TILE_SIZE_16 + r;
            auto glob_c = blockIdx.x * TILE_SIZE_64 + c;

            if (glob_r < C.S && glob_c < C.S) {
                tile_B[r][c] = B(glob_r, glob_c);
            } else {
                tile_B[r][c] = 0.f;
            }
        }

        __syncthreads();

        for (auto k = 0; k < TILE_SIZE_16; ++k) {
            for (auto m = 0; m < TILE_SIZE_4; ++m) {
                reg_A[m] = tile_A[row_in_64 + m][k];
            }

            for (auto n = 0; n < TILE_SIZE_4; ++n) {
                reg_B[n] = tile_B[k][col_in_64 + n];
            }

            for (auto m = 0; m < TILE_SIZE_4; ++m) {
                for (auto n = 0; n < TILE_SIZE_4; ++n) {
                    acc[m][n] += reg_A[m] * reg_B[n];
                }
            }
        }

        __syncthreads();
    }

    for (auto m = 0; m < TILE_SIZE_4; ++m) {
        auto glob_r = blockIdx.y * TILE_SIZE_64 + row_in_64 + m;
        if (glob_r >= C.S) {
            continue;
        }

        for (auto n = 0; n < TILE_SIZE_4; ++n) {
            auto glob_c = blockIdx.x * TILE_SIZE_64 + col_in_64 + n;
            if (glob_c < C.S) {
                C(glob_r, glob_c) = acc[m][n];
            }
        }
    }
}

template <typename KernelFunc>
float RecordKernel(KernelFunc launch_kernel, size_t iterations) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Прогрев
    for (size_t i = 0; i < 3; ++i) {
        launch_kernel();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Замер
    CUDA_CHECK(cudaEventRecord(start));
    for (size_t i = 0; i < iterations; ++i) {
        launch_kernel();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_ms / static_cast<float>(iterations);
}

CudaTimes RunCudaMatmul(const MatrixView &host_A, const MatrixView &host_B,
                        MatrixView &host_C_naive, MatrixView &host_C_shared,
                        MatrixView &host_C_register, size_t iterations) {
    size_t bytes = sizeof(float) * host_A.S * host_A.S;

    float *device_A = nullptr;
    float *device_B = nullptr;
    float *device_C = nullptr;

    CUDA_CHECK(cudaMalloc(&device_A, bytes));
    CUDA_CHECK(cudaMalloc(&device_B, bytes));
    CUDA_CHECK(cudaMalloc(&device_C, bytes));

    CUDA_CHECK(cudaMemcpy(device_A, host_A.data, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_B, host_B.data, bytes, cudaMemcpyHostToDevice));

    MatrixView dev_A{host_A.S, device_A};
    MatrixView dev_B{host_A.S, device_B};
    MatrixView dev_C{host_A.S, device_C};

    const dim3 block(16, 16);
    const dim3 grid_naive((host_A.S + block.x - 1) / block.x, (host_A.S + block.y - 1) / block.y);
    const dim3 grid_shared((host_A.S + TILE_SIZE_16 - 1) / TILE_SIZE_16,
                           (host_A.S + TILE_SIZE_16 - 1) / TILE_SIZE_16);
    const dim3 grid_register((host_A.S + TILE_SIZE_64 - 1) / TILE_SIZE_64,
                             (host_A.S + TILE_SIZE_64 - 1) / TILE_SIZE_64);

    auto naive_run = [&]() { CudaNaiveMatmul<<<grid_naive, block>>>(dev_A, dev_B, dev_C); };
    auto shared_run = [&]() { CudaSharedMatmul<<<grid_shared, block>>>(dev_A, dev_B, dev_C); };
    auto register_run = [&]() {
        CudaRegisterBlockMatmul<<<grid_register, block>>>(dev_A, dev_B, dev_C);
    };

    float naive_ms = RecordKernel(naive_run, iterations);
    CUDA_CHECK(cudaMemcpy(host_C_naive.data, device_C, bytes, cudaMemcpyDeviceToHost));

    float shared_ms = RecordKernel(shared_run, iterations);
    CUDA_CHECK(cudaMemcpy(host_C_shared.data, device_C, bytes, cudaMemcpyDeviceToHost));

    float register_ms =
        RecordKernel(register_run, iterations);
    CUDA_CHECK(cudaMemcpy(host_C_register.data, device_C, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
    CUDA_CHECK(cudaFree(device_C));

    return CudaTimes{.naive_ms = naive_ms, .shared_ms = shared_ms, .register_ms = register_ms};
}
