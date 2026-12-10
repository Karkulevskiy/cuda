#include "cuda_.h"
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

__global__ void CudaSoftMaxPro(const float *in, float *out, size_t M, size_t N) {
    __shared__ float probs_sum_arr[256];
    float probs_sum = 0;
    const float *row_in = in + blockIdx.x * N;
    float *row_out = out + blockIdx.x * N;

    for (size_t i = threadIdx.x; i < N; i += blockDim.x) {
        auto prob = __expf(row_in[i]);
        row_out[i] = prob;
        probs_sum += prob;
    }

    probs_sum_arr[threadIdx.x] = probs_sum;
    __syncthreads();

    for (auto stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            probs_sum_arr[threadIdx.x] += probs_sum_arr[threadIdx.x + stride];
        }

        __syncthreads();
    }

    float inv_probs_sum = 1.f / probs_sum_arr[0];
    for (size_t i = threadIdx.x; i < N; i += blockDim.x) {
        row_out[i] = row_out[i] * inv_probs_sum;
    }
}

__global__ void CudaSoftMaxNaive(const float *in, float *out, size_t M, size_t N) {
    size_t row_idx = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
    if (row_idx >= M) {
        return;
    }

    float probs_sum = 0;
    const float *row_in = in + row_idx * N;
    float *row_out = out + row_idx * N;

    for (size_t i = 0; i < N; ++i) {
        auto prob = __expf(row_in[i]);
        row_out[i] = prob;
        probs_sum += prob;
    }

    float inv_probs_sum = 1.f / probs_sum;
    for (size_t i = 0; i < N; ++i) {
        row_out[i] = row_out[i] * inv_probs_sum;
    }
}

template <typename KernelFunc>
float RecordKernel(KernelFunc launch_kernel, float *device_out, float *host_out, size_t bytes,
                   size_t iterations) {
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
    CUDA_CHECK(cudaMemcpy(host_out, device_out, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_ms / static_cast<float>(iterations);
}

CudaTimes RunCudaSoftMax(const float *host_in, float *host_out_naive, float *host_out_pro, size_t M,
                         size_t N, size_t iterations) {
    size_t bytes = sizeof(float) * M * N;

    float *device_in, *device_out;
    CUDA_CHECK(cudaMalloc(&device_in, bytes));
    CUDA_CHECK(cudaMalloc(&device_out, bytes));

    CUDA_CHECK(cudaMemcpy(device_in, host_in, bytes, cudaMemcpyHostToDevice));

    auto naive_run = [&]() {
        int threads = 256;
        int blocks = (M + threads - 1) / threads;
        CudaSoftMaxNaive<<<blocks, threads>>>(device_in, device_out, M, N);
    };

    auto pro_run = [&]() { CudaSoftMaxPro<<<M, 256>>>(device_in, device_out, M, N); };

    auto naive_ms = RecordKernel(naive_run, device_out, host_out_naive, bytes, iterations);
    auto pro_ms = RecordKernel(pro_run, device_out, host_out_pro, bytes, iterations);

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));

    return CudaTimes{.naive_ms = naive_ms, .pro_ms = pro_ms};
}
