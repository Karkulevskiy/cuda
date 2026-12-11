#pragma once
#include "matrix.h"
#include <string>

struct ErrorMetrics {
    float max_abs;
    float max_rel;
};

ErrorMetrics CalcErrors(const Matrix &ref, const Matrix &target);

void WriteMetrics(std::ostream &out, const std::string &group, const std::string &method,
                  int threads, size_t M, size_t N, double time_ms, double base_time_ms);

struct CudaTimes {
    float naive_ms;
    float shared_ms;
    float register_ms;
};
