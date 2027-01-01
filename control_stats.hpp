#pragma once

#include "econ_types.hpp"
#include <cstdint>

namespace econ {

Status lyapunov_discrete(const double* A, int32_t n, int32_t max_iter,
                         double tol, double cap, double* P, double* scratch) noexcept;

void covariance_matrix(const double* rows, int32_t n, int32_t d,
                       double shrink, double floor_val, double scale, int32_t ddof,
                       double* out_S, double* mu) noexcept;

} // namespace econ
