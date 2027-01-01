#ifndef ECON_ABI_H
#define ECON_ABI_H

#include <cstdint>

#if defined(__EMSCRIPTEN__)
  #include <emscripten/emscripten.h>
  #define ECON_EXPORT EMSCRIPTEN_KEEPALIVE
#else
  #define ECON_EXPORT
#endif

// Exact C ABI matching V12.08.6 / wasm/econ_math_legacy.wasm (all 9 domain exports).
// All pointers are byte offsets into WASM linear memory when compiled to wasm32.
extern "C" {

ECON_EXPORT double dot_f64(const double* a, const double* b, int32_t n);

ECON_EXPORT void mat_vec_f64(
    const double* M, const double* v, int32_t rows, int32_t cols, double* out);

ECON_EXPORT void mat_mul_f64(
    const double* A, const double* B, int32_t m, int32_t k, int32_t n, double* C);

ECON_EXPORT void maha_dist_batch_f64(
    const double* D, const double* Sinv, int32_t count, int32_t dim, double* out);

// Returns 1 on success, 0 on singular or invalid input.
// scratch length: n * (n + 1) doubles.
ECON_EXPORT int32_t solve_f64(
    const double* M, const double* b, int32_t n, double* x, double* scratch);

// Solves A^T P A - P = -I via doubling iteration.
// Returns 1 on convergence, 0 if unstable/divergent/invalid input.
// scratch length: 4 * n * n doubles.
ECON_EXPORT int32_t lyap_f64(
    const double* A, int32_t n, int32_t maxIter, double tol, double cap,
    double* P, double* scratch);

// Computes shrunk covariance matrix outS (d * d) and mean vector mu (d).
// Caller provides separate outS and mu buffers (matching legacy ABI).
ECON_EXPORT void cov_matrix_f64(
    const double* rows, int32_t n, int32_t d,
    double shrink, double floor_val, double scale, int32_t ddof,
    double* outS, double* mu);

// Banking Monte Carlo (12-month horizon, n trials).
// f:       8 * nb doubles SoA [D, R, S, E, L, bad, dead, risk]
// x:       nb * nb doubles row-major interbank exposure matrix X
// p:       5 doubles [shock, lgd, minCar, lolrCar, rebuild]
// scratch: 8 * nb + nb * nb doubles
// out:     2 + nb int32 [any, sys, each_0 .. each_{nb-1}]
ECON_EXPORT void mc_bank_run(
    int32_t nb, int32_t n, uint32_t seed, double panic0,
    const double* f, const double* x, const double* p,
    double* scratch, int32_t* out);

// Food Monte Carlo (12-month horizon, n trials).
// p:   8 doubles [stock, price, ban, bad, cut, yield, clim, fert]
// out: 2 doubles [short_sum, price_sum]
ECON_EXPORT void mc_food_run(
    int32_t n, uint32_t seed, const double* p, double* out);

} // extern "C"

#endif // ECON_ABI_H
