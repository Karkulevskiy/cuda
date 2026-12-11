#include "cuda_.h"
#include "matrix.h"
#include "naive.h"
#include "omp_.h"
#include "utils.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <omp.h>
#include <vector>

int main() {
    std::ofstream err_csv("matmul_errors.csv");
    err_csv << "group,method,threads,M,N,max_abs_err,max_rel_err\n";

    std::ofstream csv("matmul_metrics.csv");
    csv << "group,method,threads,M,N,time_ms,speedup,gflops,gbps\n";

    const std::vector<size_t> sizes{64, 128, 256, 512, 1024, 2048, 4096, 8192};
    const std::vector<size_t> scaling_sizes{128, 1024, 4096};
    const size_t max_iterations = 100;
    const double naive_budget_ms = 3000.0;
    volatile float sink = 0.0f;

    auto run_benchmark = [&](const std::string &group, size_t n) {
        auto matrix_a = GetMatrix(n);
        auto matrix_b = GetMatrix(n);
        auto ref = Empty(n);
        auto out_omp = Empty(n);
        auto out_simd = Empty(n);
        auto out_cuda_naive = Empty(n);
        auto out_cuda_shared = Empty(n);
        auto out_cuda_register = Empty(n);

        const double probe_ms = RecordNaive(matrix_a, matrix_b, ref, 1);
        size_t iterations = static_cast<size_t>(naive_budget_ms / probe_ms);
        if (iterations < 1) {
            iterations = 1;
        }
        if (iterations > max_iterations) {
            iterations = max_iterations;
        }

        auto writeError = [&](const std::string &method, int threads,
                              const Matrix &target) {
            ErrorMetrics err = CalcErrors(ref, target);
            err_csv << group << "," << method << "," << threads << "," << n << ","
                    << n << "," << err.max_abs << "," << err.max_rel << "\n";
        };

        const double naive_ms =
            RecordNaive(matrix_a, matrix_b, ref, iterations);
        WriteMetrics(csv, group, "naive", 1, n, n, naive_ms, naive_ms);
        sink += ref(0, 0);

        size_t omp_iterations = iterations > 20 ? 20 : iterations;

        int max_threads = omp_get_max_threads();
        bool full_sweep = std::find(scaling_sizes.begin(), scaling_sizes.end(), n) !=
                          scaling_sizes.end();

        std::vector<int> thread_list;
        if (full_sweep) {
            for (int t = 1; t <= max_threads; ++t) {
                thread_list.push_back(t);
            }
        } else {
            for (int t : {1, 2, 4, max_threads}) {
                if (t < 1 || t > max_threads) {
                    continue;
                }
                bool dup = false;
                for (int x : thread_list) {
                    if (x == t) {
                        dup = true;
                    }
                }
                if (!dup) {
                    thread_list.push_back(t);
                }
            }
        }

        double omp_1_thread = 0.;
        double omp_1_thread_simd = 0.;
        for (int threads : thread_list) {
            const double ms1 = RecordOmp(OMPMatmul, matrix_a, matrix_b, out_omp,
                                         threads, omp_iterations);
            if (threads == 1) {
                omp_1_thread = ms1;
            }
            WriteMetrics(csv, group, "omp", threads, n, n, ms1, omp_1_thread);
            writeError("omp", threads, out_omp);
            sink += out_omp(0, 0);

            const double ms2 = RecordOmp(OMPMatmulVectorization, matrix_a,
                                         matrix_b, out_simd, threads, omp_iterations);
            if (threads == 1) {
                omp_1_thread_simd = ms2;
            }
            WriteMetrics(csv, group, "omp_simd", threads, n, n, ms2,
                         omp_1_thread_simd);
            writeError("omp_simd", threads, out_simd);
            sink += out_simd(0, 0);
        }

        MatrixView host_A{matrix_a.S, matrix_a.raw()};
        MatrixView host_B{matrix_b.S, matrix_b.raw()};
        MatrixView host_C_naive{out_cuda_naive.S, out_cuda_naive.raw()};
        MatrixView host_C_shared{out_cuda_shared.S, out_cuda_shared.raw()};
        MatrixView host_C_register{out_cuda_register.S, out_cuda_register.raw()};

        auto cuda_metrics = RunCudaMatmul(host_A, host_B, host_C_naive,
                                          host_C_shared, host_C_register,
                                          iterations);

        WriteMetrics(csv, group, "cuda_naive", 0, n, n,
                     cuda_metrics.naive_ms, naive_ms);
        WriteMetrics(csv, group, "cuda_shared", 0, n, n,
                     cuda_metrics.shared_ms, naive_ms);
        WriteMetrics(csv, group, "cuda_register", 0, n, n,
                     cuda_metrics.register_ms, naive_ms);

        writeError("cuda_naive", 0, out_cuda_naive);
        writeError("cuda_shared", 0, out_cuda_shared);
        writeError("cuda_register", 0, out_cuda_register);

        csv.flush();
        err_csv.flush();
        std::cout << "done N=" << n << " (naive " << naive_ms << " ms)\n";
    };

    for (size_t n : sizes) {
        run_benchmark("Matmul", n);
    }

    return 0;
}
