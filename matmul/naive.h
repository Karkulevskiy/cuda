#pragma once
#include "matrix.h"
#include <cstddef>

void NaiveCPUMatmul(const Matrix &A, const Matrix &B, Matrix &C);
float RecordNaive(const Matrix &A, const Matrix &B, Matrix &C, size_t iterations);
