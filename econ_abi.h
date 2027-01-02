#pragma once

#include <stdint.h>

#define ECON_ABI_VERSION 2

#ifndef ECON_EXPORT
#  if defined(__EMSCRIPTEN__)
#    include <emscripten/emscripten.h>
#    define ECON_EXPORT EMSCRIPTEN_KEEPALIVE
#  elif defined(__GNUC__) || defined(__clang__)
#    define ECON_EXPORT __attribute__((visibility("default")))
#  else
#    define ECON_EXPORT
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

ECON_EXPORT int32_t econ_abi_version(void);

ECON_EXPORT double dot_f64(const double* a, const double* b, int32_t n);

ECON_EXPORT void mat_vec_f64(
    const double* M, const double* v, int32_t rows, int32_t cols, double* out);

ECON_EXPORT void mat_mul_f64(
    const double* A, const double* B, int32_t m, int32_t k, int32_t n, double* C);

ECON_EXPORT void maha_dist_batch_f64(
    const double* D, const double* Sinv, int32_t count, int32_t dim, double* out);

ECON_EXPORT int32_t solve_f64(
    const double* M, const double* b, int32_t n, double* x, double* scratch);

ECON_EXPORT int32_t lyap_f64(
    const double* A, int32_t n, int32_t maxIter, double tol, double cap,
    double* P, double* scratch);

ECON_EXPORT void cov_matrix_f64(
    const double* rows, int32_t n, int32_t d,
    double shrink, double floor_val, double scale, int32_t ddof,
    double* outS, double* mu);

/* fields_soa: 8*nb doubles -> D, R, S, E, L, bad, dead, risk
 * interbank_X: nb*nb doubles
 * params: 5 doubles -> shock, lgd, minCar, lolrCar, rebuild
 * scratch: 8*nb + nb*nb doubles
 * out: 2 + nb int32 -> any_fail, sys_fail(>=3), per_bank[nb] */
ECON_EXPORT void mc_bank_run(
    int32_t nb, int32_t n, uint32_t seed, double panic0,
    const double* f, const double* x, const double* p,
    double* scratch, int32_t* out);

/* params: 8 doubles -> stock, price, ban, bad, cut, yield, clim, fert
 * out: 2 doubles -> short_sum, price_sum */
ECON_EXPORT void mc_food_run(
    int32_t n, uint32_t seed, const double* p, double* out);

/* x0: 9 doubles -> pi, g, u, r, s, t, debt, L, d
 * env: 20 doubles ->
 *   [0] oil, [1] rev, [2] t0, [3] spread, [4] tr(0/1), [5] proc(0/1),
 *   [6] debtRule(0/1), [7] gdp, [8] disc, [9] target_pi, [10] target_u, [11] target_g,
 *   [12] w_pi, [13] w_u, [14] w_g, [15] aS, [16] aR, [17] aT, [18] kR, [19] gKeep
 * env2: 2 doubles -> [0] uKeep, [1] okun
 * phase: H doubles
 * outSeq: nBlk * 3 doubles -> best [dr, ds, dt] per block
 * outCost: 1 double -> best total cost
 * return: 1 if found, 0 otherwise */
ECON_EXPORT int32_t mpc_solve_f64(
    int32_t H, int32_t blk,
    const double* x0, const double* env, const double* env2, const double* phase,
    double* outSeq, double* outCost);

#ifdef __cplusplus
}
#endif
