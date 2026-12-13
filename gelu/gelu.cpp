#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "kernel_operator.h"

namespace {

constexpr uint32_t BLOCK_DIM = 8;
constexpr uint32_t TILE_LENGTH = 256;
constexpr uint32_t MAX_BLOCK_LENGTH = 8192;
constexpr float SQRT_2_PI = 0.7978845608028654f;
constexpr float TANH_COEF = 0.044715f;
constexpr double FLOPS_PER_ELEMENT = 8.0;
constexpr double BYTES_PER_ELEMENT = 8.0;

struct Metrics {
    double timeMs = 0.0;
    double gflops = 0.0;
    double gbps = 0.0;
};

struct Errors {
    float maxAbs = 0.0f;
    float maxRel = 0.0f;
};

__aicore__ inline void GeluTanh(const AscendC::LocalTensor<float> &x,
                                const AscendC::LocalTensor<float> &y,
                                const AscendC::LocalTensor<float> &s, uint32_t len) {
    AscendC::Mul(s, x, x, len);
    AscendC::Mul(s, s, x, len);
    AscendC::Muls(s, s, TANH_COEF, len);
    AscendC::Add(s, s, x, len);

    AscendC::Muls(s, s, -2.0f * SQRT_2_PI, len);

    AscendC::Exp(s, s, len);

    AscendC::Adds(s, s, 1.0f, len);

    AscendC::Div(y, x, s, len);
}

} // namespace

__global__ __vector__ void gelu_builtin(__gm__ float *x, __gm__ float *y, uint32_t totalLength,
                                        uint32_t blockLength) {
    AscendC::InitSocState();
    uint32_t start = AscendC::GetBlockIdx() * blockLength;
    if (start >= totalLength) {
        return;
    }

    uint32_t len = totalLength - start;
    if (len > blockLength) {
        len = blockLength;
    }

    AscendC::GlobalTensor<float> xGm;
    AscendC::GlobalTensor<float> yGm;
    xGm.SetGlobalBuffer(x, totalLength);
    yGm.SetGlobalBuffer(y, totalLength);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<float> xLocal = ubAllocator.Alloc<float, MAX_BLOCK_LENGTH>();
    AscendC::LocalTensor<float> yLocal = ubAllocator.Alloc<float, MAX_BLOCK_LENGTH>();

    // для встроенного AscendC::Gelu
    AscendC::LocalTensor<uint8_t> tmpBuffer =
        ubAllocator.Alloc<uint8_t, MAX_BLOCK_LENGTH * sizeof(float) * 2>();

    AscendC::DataCopy(xLocal, xGm[start], len);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Gelu(yLocal, xLocal, tmpBuffer, len);

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(yGm[start], yLocal, len);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__global__ __vector__ void gelu_naive(__gm__ float *x, __gm__ float *y, uint32_t totalLength,
                                      uint32_t blockLength) {
    AscendC::InitSocState();
    uint32_t start = AscendC::GetBlockIdx() * blockLength;
    if (start >= totalLength) {
        return;
    }

    uint32_t len = totalLength - start;
    if (len > blockLength) {
        len = blockLength;
    }

    AscendC::GlobalTensor<float> xGm;
    AscendC::GlobalTensor<float> yGm;
    xGm.SetGlobalBuffer(x, totalLength);
    yGm.SetGlobalBuffer(y, totalLength);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<float> xLocal = ubAllocator.Alloc<float, MAX_BLOCK_LENGTH>();
    AscendC::LocalTensor<float> yLocal = ubAllocator.Alloc<float, MAX_BLOCK_LENGTH>();
    AscendC::LocalTensor<float> scratch = ubAllocator.Alloc<float, MAX_BLOCK_LENGTH>();

    AscendC::DataCopy(xLocal, xGm[start], len);
    AscendC::PipeBarrier<PIPE_ALL>();
    GeluTanh(xLocal, yLocal, scratch, len);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(yGm[start], yLocal, len);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__global__ __vector__ void gelu_ub_tile(__gm__ float *x, __gm__ float *y, uint32_t totalLength,
                                        uint32_t blockLength) {
    AscendC::InitSocState();
    uint32_t start = AscendC::GetBlockIdx() * blockLength;
    if (start >= totalLength) {
        return;
    }

    uint32_t len = totalLength - start;
    if (len > blockLength) {
        len = blockLength;
    }

    AscendC::GlobalTensor<float> xGm;
    AscendC::GlobalTensor<float> yGm;
    xGm.SetGlobalBuffer(x, totalLength);
    yGm.SetGlobalBuffer(y, totalLength);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<float> xLocal = ubAllocator.Alloc<float, TILE_LENGTH>();
    AscendC::LocalTensor<float> yLocal = ubAllocator.Alloc<float, TILE_LENGTH>();
    AscendC::LocalTensor<float> scratch = ubAllocator.Alloc<float, TILE_LENGTH>();

    for (uint32_t offset = 0; offset < len; offset += TILE_LENGTH) {
        uint32_t tileLength = len - offset;
        if (tileLength > TILE_LENGTH) {
            tileLength = TILE_LENGTH;
        }

        AscendC::DataCopy(xLocal, xGm[start + offset], tileLength);
        AscendC::PipeBarrier<PIPE_ALL>();
        GeluTanh(xLocal, yLocal, scratch, tileLength);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(yGm[start + offset], yLocal, tileLength);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

namespace {

void FillInput(std::vector<float> &x) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (auto &v : x) {
        v = dist(rng);
    }
}

Errors CalcErrors(const std::vector<float> &ref, const std::vector<float> &out) {
    Errors e;
    for (size_t i = 0; i < ref.size(); ++i) {
        float absErr = std::fabs(out[i] - ref[i]);
        float denom = std::fabs(ref[i]);
        float relErr = denom > 1e-6f ? absErr / denom : absErr;
        if (absErr > e.maxAbs) {
            e.maxAbs = absErr;
        }
        if (relErr > e.maxRel) {
            e.maxRel = relErr;
        }
    }
    return e;
}

enum class KernelKind { Naive, UbTile, Builtin };

class GeluRunner {
  public:
    explicit GeluRunner(aclrtStream stream) : stream_(stream) {}

    void SetBuffers(float *xDev, float *yDev) {
        xDev_ = xDev;
        yDev_ = yDev;
    }

    void Launch(KernelKind kind, uint32_t totalLength, uint32_t blockLength) {
        switch (kind) {
        case KernelKind::Naive:
            gelu_naive<<<BLOCK_DIM, 0, stream_>>>(xDev_, yDev_, totalLength, blockLength);
            break;
        case KernelKind::UbTile:
            gelu_ub_tile<<<BLOCK_DIM, 0, stream_>>>(xDev_, yDev_, totalLength, blockLength);
            break;
        case KernelKind::Builtin:
            gelu_builtin<<<BLOCK_DIM, 0, stream_>>>(xDev_, yDev_, totalLength, blockLength);
            break;
        }
    }

    Metrics Measure(KernelKind kind, uint32_t totalLength, uint32_t blockLength, uint32_t warmup,
                    uint32_t iterations) {
        for (uint32_t i = 0; i < warmup; ++i) {
            Launch(kind, totalLength, blockLength);
        }
        aclrtSynchronizeStream(stream_);

        auto begin = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iterations; ++i) {
            Launch(kind, totalLength, blockLength);
        }
        aclrtSynchronizeStream(stream_);
        auto end = std::chrono::steady_clock::now();

        double timeMs = std::chrono::duration<double, std::milli>(end - begin).count() / iterations;
        Metrics m;
        m.timeMs = timeMs;
        m.gflops = FLOPS_PER_ELEMENT * totalLength / (timeMs * 1e6);
        m.gbps = BYTES_PER_ELEMENT * totalLength / (timeMs * 1e6);
        return m;
    }

  private:
    aclrtStream stream_;
    float *xDev_ = nullptr;
    float *yDev_ = nullptr;
};

} // namespace

int main() {
    const std::vector<uint32_t> sizes{64, 128, 256, 512, 1024, 2048, 4096, 8192};
    constexpr uint32_t WARMUP = 3;
    constexpr uint32_t ITERATIONS = 30;

    std::ofstream errorsCsv("gelu_errors.csv");
    std::ofstream metricsCsv("gelu_metrics.csv");
    errorsCsv << "method,N,max_abs_err,max_rel_err\n";
    metricsCsv << "method,N,time_ms,gflops,gbps,speedup\n";

    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::fprintf(stderr, "aclInit failed\n");
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtSetDevice failed\n");
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtCreateStream failed\n");
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }

    GeluRunner runner(stream);

    for (uint32_t n : sizes) {
        size_t bytes = static_cast<size_t>(n) * sizeof(float);
        std::vector<float> xHost(n);
        FillInput(xHost);

        float *xDev = nullptr;
        float *yNaiveDev = nullptr;
        float *yUbDev = nullptr;
        float *yGoldenDev = nullptr;

        if (aclrtMalloc(reinterpret_cast<void **>(&xDev), bytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
            ACL_SUCCESS) {
            std::fprintf(stderr, "xDev failed\n");
            break;
        }

        if (aclrtMalloc(reinterpret_cast<void **>(&yNaiveDev), bytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
            ACL_SUCCESS) {
            std::fprintf(stderr, "yNaiveDev failed\n");
            break;
        }

        if (aclrtMalloc(reinterpret_cast<void **>(&yUbDev), bytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
            ACL_SUCCESS) {
            std::fprintf(stderr, "yUbDev failed\n");
            break;
        }

        if (aclrtMemcpy(xDev, bytes, xHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
            ACL_SUCCESS) {
            std::fprintf(stderr, "H2D failed\n");
            break;
        }

        if (aclrtMalloc(reinterpret_cast<void **>(&yGoldenDev), bytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
            ACL_SUCCESS) {
            std::fprintf(stderr, "yGoldenDev failed\n");
            break;
        }

        uint32_t blockLength = (n + BLOCK_DIM - 1) / BLOCK_DIM;

        runner.SetBuffers(xDev, yNaiveDev);
        Metrics naive = runner.Measure(KernelKind::Naive, n, blockLength, WARMUP, ITERATIONS);

        runner.SetBuffers(xDev, yUbDev);
        Metrics ub = runner.Measure(KernelKind::UbTile, n, blockLength, WARMUP, ITERATIONS);

        runner.SetBuffers(xDev, yGoldenDev);
        Metrics builtin = runner.Measure(KernelKind::Builtin, n, blockLength, WARMUP, ITERATIONS);

        std::vector<float> yNaive(n);
        std::vector<float> yUb(n);
        std::vector<float> golden(n);

        aclrtMemcpy(yNaive.data(), bytes, yNaiveDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(yUb.data(), bytes, yUbDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(golden.data(), bytes, yGoldenDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

        Errors naiveErr = CalcErrors(golden, yNaive);
        Errors ubErr = CalcErrors(golden, yUb);

        float naiveSpeedup = 1.0f;
        float ubSpeedup = static_cast<float>(naive.timeMs / ub.timeMs);
        float builtinSpeedup = static_cast<float>(naive.timeMs / builtin.timeMs);

        errorsCsv << "gelu_naive," << n << "," << naiveErr.maxAbs << "," << naiveErr.maxRel << "\n";
        errorsCsv << "gelu_ub," << n << "," << ubErr.maxAbs << "," << ubErr.maxRel << "\n";

        metricsCsv << "gelu_naive," << n << "," << naive.timeMs << "," << naive.gflops << ","
                   << naive.gbps << "," << naiveSpeedup << "\n";
        metricsCsv << "gelu_ub," << n << "," << ub.timeMs << "," << ub.gflops << "," << ub.gbps
                   << "," << ubSpeedup << "\n";
        metricsCsv << "gelu_builtin," << n << "," << builtin.timeMs << "," << builtin.gflops << ","
                   << builtin.gbps << "," << builtinSpeedup << "\n";

        errorsCsv.flush();
        metricsCsv.flush();

        std::printf("N=%u naive=%.3f ub=%.3f builtin=%.3f ms | err naive=%g ub=%g\n", n,
                    naive.timeMs, ub.timeMs, builtin.timeMs, naiveErr.maxAbs, ubErr.maxAbs);

        aclrtFree(xDev);
        aclrtFree(yNaiveDev);
        aclrtFree(yUbDev);
        aclrtFree(yGoldenDev);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
