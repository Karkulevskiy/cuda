
__global__ void CudaSoftMaxV2(float *in, float *out, size_t M, size_t N) {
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

    for (size_t i = 0; i < N; ++i) {
        row_out[i] = row_out[i] / probs_sum;
    }
}

__global__ void CudaSoftMax(float *in, float *out, size_t M, size_t N) {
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

    for (size_t i = 0; i < N; ++i) {
        row_out[i] = row_out[i] / probs_sum;
    }
}

void RunCudaSoftMax(float *host_in, float *host_out, size_t M, size_t N) {
    size_t bytes = sizeof(float) * M * N;

    float *device_in, *device_out;
    cudaMalloc(&device_in, bytes);
    cudaMalloc(&device_out, bytes);

    cudaMemcpy(device_in, host_in, M * N, cudaMemcpyHostToDevice);
    cudaMemcpy(device_out, host_out, M * N, cudaMemcpyHostToDevice);

    // int threads = 256;
    // int blocks = (M + threads - 1) / threads;
    // CudaSoftMax<<<blocks, threads>>>(device_in, device_out, M, N);

    int threads = N;
    int blocks = (M + threads - 1) / threads;
    CudaSoftMaxV2<<<blocks, threads>>>(device_in, device_out, M, N);

    cudaDeviceSynchronize();

    cudaMemcpy(host_out, device_out, M * N, cudaMemcpyDeviceToHost);

    cudaFree(device_in);
    cudaFree(device_out);
}
