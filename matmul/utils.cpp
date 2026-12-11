#include "utils.h"
#include "matrix.h"
#include <cmath>
#include <iostream>
#include <string>

void WriteMetrics(std::ostream &out, const std::string &group, const std::string &method,
                  int threads, size_t M, size_t N, double time_ms, double base_time_ms) {
    double time_sec = time_ms / 1000.0;

    double speedup = base_time_ms / time_ms;

    double kdim = static_cast<double>(N);
    double flops = 2.0 * static_cast<double>(M) * kdim * kdim;
    double gflops = flops / (time_sec * 1e9);

    double bytes = (static_cast<double>(M) * kdim + kdim * kdim +
                    static_cast<double>(M) * static_cast<double>(N)) *
                   4.0;
    double bandwidth_gbs = bytes / (time_sec * 1e9);

    out << group << "," << method << "," << threads << "," << M << "," << N << "," << time_ms << ","
        << speedup << "," << gflops << "," << bandwidth_gbs << "\n";
}

ErrorMetrics CalcErrors(const Matrix &ref, const Matrix &target) {
    float max_abs = 0.0f;
    float max_rel = 0.0f;

    for (size_t i = 0; i < ref.data.size(); ++i) {
        float diff = std::fabs(ref.data[i] - target.data[i]);
        if (diff > max_abs) {
            max_abs = diff;
        }

        float denom = std::max(std::fabs(ref.data[i]), 1e-12f);
        float rel = diff / denom;
        if (rel > max_rel) {
            max_rel = rel;
        }
    }

    return ErrorMetrics{max_abs, max_rel};
}
