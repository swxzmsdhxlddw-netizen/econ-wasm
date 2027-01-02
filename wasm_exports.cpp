#include "econ_abi.h"

#include "control_stats.hpp"
#include "linalg.hpp"
#include "mc_sim.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

namespace {

inline double mpc_clamp(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct MpcState {
    double pi, g, u, r, s, t, debt, L, d;
    int32_t k;
};

struct MpcEnv {
    double oil, rev, t0, spread;
    bool tr, proc, debtRule;
    double gdp, disc, target_pi, target_u, target_g;
    double w_pi, w_u, w_g;
    double aS, aR, aT, kR, gKeep, uKeep, okun;
    const double* phase;
    int32_t H;
};

constexpr double kUNatural = 0.045;
constexpr double kUKeepDefault = 0.78;

inline double pc_shift_of(double L) {
    return -(1.0 - kUKeepDefault) * 0.0003 * (L - 40.0);
}

inline double unemp_step(double u, double g, double noise, double keep, double okun) {
    const double ok = g < 0.0 ? 0.18 : 0.12;
    return mpc_clamp(kUNatural + keep * (u - kUNatural) - okun * ok * g + noise, 0.02, 0.22);
}

inline void mpc_transmit(MpcState& x, const MpcEnv& env) {
    x.g = mpc_clamp(x.g + env.aS * (x.s - 80.0) - env.aR * (x.r - 5.0) - env.aT * (x.t - 0.1), -0.12, 0.12);
    x.pi = mpc_clamp(x.pi - env.kR * (x.r - 5.0), -0.02, 0.16);
}

inline void mpc_step(MpcState& x, double ar, double as, double at, const MpcEnv& env) {
    x.r = mpc_clamp(x.r + ar, 0.5, 12.0);
    x.s = mpc_clamp(x.s + as, 40.0, 140.0);
    x.t = mpc_clamp(x.t + at, 0.05, 0.18);
    const double want = mpc_clamp(
        5.0 + (x.pi - 0.025) * 22.0 + (x.g > 0.06 ? 0.35 : 0.0) - (x.g < -0.025 ? 0.55 : 0.0),
        0.5, 12.0);
    x.pi = mpc_clamp(
        x.pi + (env.oil - 70.0) * 0.000035 + (x.s - 80.0) * 0.000025 + 0.22 * (want - x.r) * 0.0008,
        -0.02, 0.16);
    const double ph = (x.k >= 0 && x.k < env.H && env.phase) ? env.phase[x.k] : 0.0;
    x.k++;
    x.g = mpc_clamp(x.g * env.gKeep + ph, -0.12, 0.12);
    if (env.proc) x.L += (x.s * 0.5 - x.L) / 12.0;
    x.u = unemp_step(x.u, x.g, x.d + (env.proc ? pc_shift_of(x.L) : 0.0), env.uKeep, env.okun);
    x.d *= 0.85;
    const double denom = env.t0 != 0.0 ? env.t0 : 0.1;
    const double nextDebt = x.debt * (1.0 + env.spread / 1200.0) + x.s - env.rev * (0.5 + 0.5 * x.t / denom);
    x.debt = nextDebt > 0.0 ? nextDebt : 0.0;
    if (env.tr) mpc_transmit(x, env);
}

inline double mpc_cost(const MpcState& x, double ar, double as, double at, const MpcEnv& env) {
    const double d = !env.debtRule
        ? ((x.debt > 20000.0 ? x.debt - 20000.0 : 0.0) / 5000.0)
        : (2.0 * ((x.debt / (12.0 * (env.gdp > 1.0 ? env.gdp : 1.0)) > 1.5)
            ? (x.debt / (12.0 * (env.gdp > 1.0 ? env.gdp : 1.0)) - 1.5)
            : 0.0));
    const double dpi = (x.pi - env.target_pi) * 100.0;
    const double du = (x.u - env.target_u) * 100.0;
    const double dg = (x.g - env.target_g) * 100.0;
    const double dr = ar / 0.25;
    return env.w_pi * dpi * dpi + env.w_u * du * du + env.w_g * dg * dg + d * d
         + 0.3 * dr * dr * 0.2 + 0.05 * (std::fabs(as) / 4.0 + std::fabs(at) / 0.005);
}

struct MpcAct { double r, s, t; };

static constexpr MpcAct kMpcActs[27] = {
    {-0.25, -4.0, -0.005}, {-0.25, -4.0, 0.0}, {-0.25, -4.0, 0.005},
    {-0.25,  0.0, -0.005}, {-0.25,  0.0, 0.0}, {-0.25,  0.0, 0.005},
    {-0.25,  4.0, -0.005}, {-0.25,  4.0, 0.0}, {-0.25,  4.0, 0.005},
    { 0.0,  -4.0, -0.005}, { 0.0,  -4.0, 0.0}, { 0.0,  -4.0, 0.005},
    { 0.0,   0.0, -0.005}, { 0.0,   0.0, 0.0}, { 0.0,   0.0, 0.005},
    { 0.0,   4.0, -0.005}, { 0.0,   4.0, 0.0}, { 0.0,   4.0, 0.005},
    { 0.25, -4.0, -0.005}, { 0.25, -4.0, 0.0}, { 0.25, -4.0, 0.005},
    { 0.25,  0.0, -0.005}, { 0.25,  0.0, 0.0}, { 0.25,  0.0, 0.005},
    { 0.25,  4.0, -0.005}, { 0.25,  4.0, 0.0}, { 0.25,  4.0, 0.005},
};

struct MpcSolver {
    const MpcEnv& env;
    const double* discs;
    int32_t blk;
    int32_t nBlk;
    int32_t curIdx[16];
    int32_t bestIdx[16];
    double best;
    bool found;

    void dfs(int32_t d, int32_t k, double cost, const MpcState& x0) {
        if (cost >= best) return;
        if (k == env.H) {
            best = cost;
            found = true;
            for (int32_t i = 0; i < nBlk; i++) bestIdx[i] = curIdx[i];
            return;
        }
        const int32_t steps = (k + blk <= env.H) ? blk : (env.H - k);
        for (int32_t idx = 0; idx < 27; idx++) {
            const MpcAct& a = kMpcActs[idx];
            MpcState y = x0;
            double c = cost;
            for (int32_t j = 0; j < steps; j++) {
                mpc_step(y, a.r, a.s, a.t, env);
                c += discs[k + j] * mpc_cost(y, a.r, a.s, a.t, env);
                if (c >= best) break;
            }
            if (c >= best || !std::isfinite(c)) continue;
            curIdx[d] = idx;
            dfs(d + 1, k + steps, c, y);
        }
    }
};

} // namespace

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

ECON_EXPORT int32_t mpc_solve_f64(
    int32_t H, int32_t blk,
    const double* x0, const double* envRaw, const double* env2Raw, const double* phase,
    double* outSeq, double* outCost) {
    if (!x0 || !envRaw || !env2Raw || !outSeq || !outCost || H <= 0 || H > 64 || blk <= 0) {
        return 0;
    }
    const int32_t nBlk = (H + blk - 1) / blk;
    if (nBlk <= 0 || nBlk > 16) return 0;

    MpcEnv env{};
    env.oil       = envRaw[0];
    env.rev       = envRaw[1];
    env.t0        = envRaw[2];
    env.spread    = envRaw[3];
    env.tr        = envRaw[4] != 0.0;
    env.proc      = envRaw[5] != 0.0;
    env.debtRule  = envRaw[6] != 0.0;
    env.gdp       = envRaw[7];
    env.disc      = envRaw[8];
    env.target_pi = envRaw[9];
    env.target_u  = envRaw[10];
    env.target_g  = envRaw[11];
    env.w_pi      = envRaw[12];
    env.w_u       = envRaw[13];
    env.w_g       = envRaw[14];
    env.aS        = envRaw[15];
    env.aR        = envRaw[16];
    env.aT        = envRaw[17];
    env.kR        = envRaw[18];
    env.gKeep     = envRaw[19];
    env.uKeep     = env2Raw[0];
    env.okun      = env2Raw[1];
    env.phase     = phase;
    env.H         = H;

    double discs[64];
    double dpow = 1.0;
    for (int32_t i = 0; i < H; i++) {
        discs[i] = dpow;
        dpow *= env.disc;
    }

    MpcState initState{
        x0[0], x0[1], x0[2], x0[3], x0[4], x0[5], x0[6], x0[7], x0[8], 0
    };

    MpcSolver solver{env, discs, blk, nBlk, {}, {}, std::numeric_limits<double>::infinity(), false};
    solver.dfs(0, 0, 0.0, initState);

    if (!solver.found) {
        for (int32_t i = 0; i < nBlk; i++) {
            outSeq[i * 3 + 0] = 0.0;
            outSeq[i * 3 + 1] = 0.0;
            outSeq[i * 3 + 2] = 0.0;
        }
        *outCost = 0.0;
        return 0;
    }
    for (int32_t i = 0; i < nBlk; i++) {
        const MpcAct& a = kMpcActs[solver.bestIdx[i]];
        outSeq[i * 3 + 0] = a.r;
        outSeq[i * 3 + 1] = a.s;
        outSeq[i * 3 + 2] = a.t;
    }
    *outCost = solver.best;
    return 1;
}

} // extern "C"
