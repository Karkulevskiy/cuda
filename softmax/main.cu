#include "cuda_soft_max.hpp"
#include <cstddef>

__global__ void CudaSoftMaxPro(float *in, float *out, size_t M, size_t N) {
    __shared__ float probs_sum_arr[256];
    float probs_sum = 0;
    float *row_in = in + blockIdx.x * N;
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

__global__ void CudaSoftMaxNaive(float *in, float *out, size_t M, size_t N) {
    int row_idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (row_idx >= M) {
        return;
    }

    float probs_sum = 0;
    float *row_in = in + row_idx * N;
    float *row_out = out + row_idx * N;

    for (size_t i = 0; i < N; ++i) {
        auto prob = expf(row_in[i]);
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
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Прогрев
    launch_kernel();
    cudaDeviceSynchronize();

    // Замер
    cudaEventRecord(start);
    for (size_t i = 0; i < iterations; ++i) {
        launch_kernel();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, start, stop);
    cudaMemcpy(host_out, device_out, bytes, cudaMemcpyDeviceToHost);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return total_ms / static_cast<float>(iterations);
}

CudaMetrics RunCudaSoftMax(float *host_in, float *host_out_naive, float *host_out_pro, size_t M,
                           size_t N, size_t iterations) {
    size_t bytes = sizeof(float) * M * N;

    float *device_in, *device_out;
    cudaMalloc(&device_in, bytes);
    cudaMalloc(&device_out, bytes);

    cudaMemcpy(device_in, host_in, bytes, cudaMemcpyHostToDevice);

    auto naive_run = [&]() {
        int threads = 256;
        int blocks = (M + threads - 1) / threads;
        CudaSoftMaxNaive<<<blocks, threads>>>(device_in, device_out, M, N);
    };

    auto pro_run = [&]() { CudaSoftMaxPro<<<M, 256>>>(device_in, device_out, M, N); };

    auto naive_ms = RecordKernel(naive_run, device_out, host_out_naive, bytes, iterations);
    auto pro_ms = RecordKernel(pro_run, device_out, host_out_pro, bytes, iterations);

    cudaFree(device_in);
    cudaFree(device_out);

    return CudaMetrics{.naive_ms = naive_ms, .pro_ms = pro_ms};
}
