#pragma once

#include "econ_types.hpp"
#include <cstdint>

namespace econ {

double dot(const double* a, const double* b, int32_t n) noexcept;

void mat_vec(const double* M, const double* v,
             int32_t rows, int32_t cols, double* out) noexcept;

void mat_mul(const double* A, const double* B,
             int32_t m, int32_t k, int32_t n, double* C) noexcept;

void maha_dist_batch(const double* D, const double* Sinv,
                     int32_t count, int32_t dim, double* out) noexcept;

Status solve_linear(const double* M, const double* b,
                    int32_t n, double* x, double* scratch) noexcept;

} // namespace econ
