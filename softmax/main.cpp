#include "cuda_.h"
#include "matrix.h"
#include "naive.h"
#include "omp_.h"
#include "utils.h"
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <omp.h>
#include <vector>

int main() {
    std::ofstream err_csv("softmax_errors.csv");
    err_csv << "group,method,threads,M,N,max_abs_err,max_rel_err\n";

    std::ofstream csv("softmax_metrics.csv");
    csv << "group,method,threads,M,N,time_ms,speedup,gflops,gbps\n";

    const std::vector<size_t> sizes{128, 256, 512, 1024, 2048, 4096, 8192};
    const size_t iterations = 100;
    volatile float sink = 0.0f;

    auto run_benchmark = [&](const std::string &group, size_t rows, size_t cols) {
        auto matrix = GetMatrix(rows, cols);
        auto ref = Empty(rows, cols);
        auto out_omp = Empty(rows, cols);
        auto out_simd = Empty(rows, cols);
        auto out_cuda_nv = Empty(rows, cols);
        auto out_cuda_pr = Empty(rows, cols);

        auto writeError = [&](const std::string &method, int threads, const Matrix &target) {
            ErrorMetrics err = CalcErrors(ref, target);
            err_csv << group << "," << method << "," << threads << "," << rows << "," << cols << ","
                    << err.max_abs << "," << err.max_rel << "\n";
        };

        const double naive_ms = RecordNaive(matrix.raw(), ref.raw(), rows, cols, iterations);
        WriteMetrics(csv, group, "naive", 1, rows, cols, naive_ms, naive_ms);
        sink += ref(0, 0);

        int max_threads = omp_get_max_threads();
        double omp_1_thread = 0.;
        double omp_1_thread_simd = 0.;
        for (int threads = 1; threads <= max_threads; ++threads) {
            const double ms1 = RecordOmp(OmpSoftMax, matrix, out_omp, threads, iterations);

            if (threads == 1) {
                omp_1_thread = ms1;
            }

            WriteMetrics(csv, group, "omp", threads, rows, cols, ms1, omp_1_thread);
            writeError("omp", threads, out_omp);
            sink += out_omp(0, 0);

            const double ms2 =
                RecordOmp(OmpVectorizationSoftMax, matrix, out_simd, threads, iterations);

            if (threads == 1) {
                omp_1_thread_simd = ms2;
            }

            WriteMetrics(csv, group, "omp_simd", threads, rows, cols, ms2, omp_1_thread_simd);
            writeError("omp_simd", threads, out_simd);
            sink += out_simd(0, 0);
        }

        auto cuda_metrics = RunCudaSoftMax(matrix.raw(), out_cuda_nv.raw(), out_cuda_pr.raw(), rows,
                                           cols, iterations);

        WriteMetrics(csv, group, "cuda_naive", 0, rows, cols, cuda_metrics.naive_ms, naive_ms);
        WriteMetrics(csv, group, "cuda_stride", 0, rows, cols, cuda_metrics.pro_ms, naive_ms);

        writeError("cuda_naive", 0, out_cuda_nv);
        writeError("cuda_stride", 0, out_cuda_pr);
    };

    for (size_t N : sizes) {
        run_benchmark("Fixed_M=1024", 1024, N);
    }

    for (size_t M : sizes) {
        run_benchmark("Fixed_N=1024", M, 1024);
    }

    return 0;
}
