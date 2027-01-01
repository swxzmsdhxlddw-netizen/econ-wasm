#include "econ_abi.h"

#include "control_stats.hpp"
#include "linalg.hpp"
#include "mc_sim.hpp"

extern "C" {

ECON_EXPORT int32_t econ_abi_version(void) {
    return ECON_ABI_VERSION;
}

ECON_EXPORT double dot_f64(const double* a, const double* b, int32_t n) {
    return econ::dot(a, b, n);
}

ECON_EXPORT void mat_vec_f64(
    const double* M, const double* v, int32_t rows, int32_t cols, double* out) {
    econ::mat_vec(M, v, rows, cols, out);
}

ECON_EXPORT void mat_mul_f64(
    const double* A, const double* B, int32_t m, int32_t k, int32_t n, double* C) {
    econ::mat_mul(A, B, m, k, n, C);
}

ECON_EXPORT void maha_dist_batch_f64(
    const double* D, const double* Sinv, int32_t count, int32_t dim, double* out) {
    econ::maha_dist_batch(D, Sinv, count, dim, out);
}

ECON_EXPORT int32_t solve_f64(
    const double* M, const double* b, int32_t n, double* x, double* scratch) {
    return econ::solve_linear(M, b, n, x, scratch) == econ::Status::Ok ? 1 : 0;
}

ECON_EXPORT int32_t lyap_f64(
    const double* A, int32_t n, int32_t maxIter, double tol, double cap,
    double* P, double* scratch) {
    return econ::lyapunov_discrete(A, n, maxIter, tol, cap, P, scratch) == econ::Status::Ok ? 1 : 0;
}

ECON_EXPORT void cov_matrix_f64(
    const double* rows, int32_t n, int32_t d,
    double shrink, double floor_val, double scale, int32_t ddof,
    double* outS, double* mu) {
    econ::covariance_matrix(rows, n, d, shrink, floor_val, scale, ddof, outS, mu);
}

ECON_EXPORT void mc_bank_run(
    int32_t nb, int32_t n, uint32_t seed, double panic0,
    const double* f, const double* x, const double* p,
    double* scratch, int32_t* out) {
    if (!out || nb <= 0 || nb > econ::kMaxBanks || !f || !x || !p || !scratch) return;
    econ::simulate_banks(nb, n, seed, panic0, f, x, econ::BankParams::from_raw(p), scratch, out);
}

ECON_EXPORT void mc_food_run(
    int32_t n, uint32_t seed, const double* p, double* out) {
    if (!out) return;
    if (n <= 0 || !p) {
        out[0] = 0.0;
        out[1] = 0.0;
        return;
    }
    econ::simulate_food(n, seed, econ::FoodParams::from_raw(p), out);
}

} // extern "C"
