#include "econ_abi.h"

#include "control_stats.hpp"
#include "linalg.hpp"
#include "mc_sim.hpp"

#include <cmath>
#include <limits>

namespace {

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct MpcState {
    double pi, g, u, r, s, t, debt, L, d;
    int32_t k;
};

struct MpcEnv {
    double oil, rev, t0, spread;
    bool tr, proc, debt_rule_on;
    double gdp12, aS, aR, aT, kR, gKeep, uKeep, okun, uNatural;
};

inline void mpc_step_c(
    MpcState& x, double a0, double a1, double a2,
    const MpcEnv& e, const double* phase, int32_t H) {
    x.r = clamp_d(x.r + a0, 0.5, 12.0);
    x.s = clamp_d(x.s + a1, 40.0, 140.0);
    x.t = clamp_d(x.t + a2, 0.05, 0.18);

    const double want = clamp_d(
        5.0 + (x.pi - 0.025) * 22.0 + (x.g > 0.06 ? 0.35 : 0.0) - (x.g < -0.025 ? 0.55 : 0.0),
        0.5, 12.0);
    x.pi = clamp_d(
        x.pi + (e.oil - 70.0) * 0.000035 + (x.s - 80.0) * 0.000025 + 0.22 * (want - x.r) * 0.0008,
        -0.02, 0.16);

    const double ph = (x.k >= 0 && x.k < H) ? phase[x.k] : 0.0;
    x.k++;
    x.g = clamp_d(x.g * e.gKeep + ph, -0.12, 0.12);

    if (e.proc) {
        x.L += (x.s * 0.5 - x.L) / 12.0;
    }
    const double pc_shift = e.proc ? (-(1.0 - e.uKeep) * 0.0003 * (x.L - 40.0)) : 0.0;
    const double noise = x.d + pc_shift;
    const double u_next = e.uNatural + e.uKeep * (x.u - e.uNatural)
        - e.okun * (x.g < 0.0 ? 0.18 : 0.12) * x.g + noise;
    x.u = clamp_d(u_next, 0.02, 0.22);
    x.d *= 0.85;

    const double next_debt = x.debt * (1.0 + e.spread / 1200.0)
        + x.s - e.rev * (0.5 + 0.5 * x.t / e.t0);
    x.debt = next_debt > 0.0 ? next_debt : 0.0;

    if (e.tr) {
        x.g = clamp_d(
            x.g + e.aS * (x.s - 80.0) - e.aR * (x.r - 5.0) - e.aT * (x.t - 0.1),
            -0.12, 0.12);
        x.pi = clamp_d(x.pi - e.kR * (x.r - 5.0), -0.02, 0.16);
    }
}

inline double mpc_cost_c(
    const MpcState& x, double a0, double a1, double a2,
    const MpcEnv& e, const double* w) {
    double d_pen = 0.0;
    if (!e.debt_rule_on) {
        const double over = x.debt - 20000.0;
        d_pen = (over > 0.0 ? over : 0.0) / 5000.0;
    } else {
        const double over = x.debt / e.gdp12 - 1.5;
        d_pen = 2.0 * (over > 0.0 ? over : 0.0);
    }
    const double pi_e = (x.pi - w[3]) * 100.0;
    const double u_e = (x.u - w[4]) * 100.0;
    const double g_e = (x.g - w[5]) * 100.0;
    const double a0_e = a0 / 0.25;
    return w[0] * pi_e * pi_e
         + w[1] * u_e * u_e
         + w[2] * g_e * g_e
         + d_pen * d_pen
         + 0.3 * (a0_e * a0_e) * 0.2
         + 0.05 * (std::fabs(a1) / 4.0 + std::fabs(a2) / 0.005);
}

struct MpcSearchCtx {
    int32_t H;
    int32_t blk;
    int32_t n_blk;
    int32_t n_acts;
    const MpcEnv* env;
    const double* phase;
    const double* discs;
    const double* weights;
    const double* acts;
    MpcState pool[9];
    int32_t cur[8];
    int32_t best_seq[8];
    double best;
    bool found;

    void dfs(int32_t d, int32_t k, double cost) {
        if (cost >= best) return;
        if (k >= H) {
            best = cost;
            found = true;
            for (int32_t i = 0; i < n_blk; ++i) best_seq[i] = cur[i];
            return;
        }
        const MpcState& x0 = pool[d];
        MpcState& y = pool[d + 1];
        const int32_t steps = (k + blk <= H) ? blk : (H - k);
        for (int32_t idx = 0; idx < n_acts; ++idx) {
            const double a0 = acts[idx * 3];
            const double a1 = acts[idx * 3 + 1];
            const double a2 = acts[idx * 3 + 2];
            y = x0;
            double c = cost;
            for (int32_t j = 0; j < steps; ++j) {
                mpc_step_c(y, a0, a1, a2, *env, phase, H);
                c += discs[k + j] * mpc_cost_c(y, a0, a1, a2, *env, weights);
                if (c >= best) break;
            }
            if (c >= best || !std::isfinite(c)) continue;
            cur[d] = idx;
            dfs(d + 1, k + steps, c);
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
    const double* x0, const double* env,
    const double* phase, const double* discs,
    const double* weights,
    const double* acts, int32_t n_acts,
    int32_t* out_best_idx, double* out_best_cost) {
    if (!x0 || !env || !phase || !discs || !weights || !acts || !out_best_idx || !out_best_cost) {
        return 0;
    }
    if (H <= 0 || H > 32 || blk <= 0 || n_acts <= 0) {
        return 0;
    }
    const int32_t n_blk = (H + blk - 1) / blk;
    if (n_blk > 8) return 0;

    MpcEnv e{};
    e.oil = env[0];
    e.rev = env[1];
    e.t0 = env[2] != 0.0 ? env[2] : 0.1;
    e.spread = env[3];
    e.tr = env[4] != 0.0;
    e.proc = env[5] != 0.0;
    e.debt_rule_on = env[6] != 0.0;
    e.gdp12 = env[7] > 1.0 ? env[7] : 1.0;
    e.aS = env[8];
    e.aR = env[9];
    e.aT = env[10];
    e.kR = env[11];
    e.gKeep = env[12];
    e.uKeep = env[13];
    e.okun = env[14];
    e.uNatural = env[15];

    MpcSearchCtx ctx{};
    ctx.H = H;
    ctx.blk = blk;
    ctx.n_blk = n_blk;
    ctx.n_acts = n_acts;
    ctx.env = &e;
    ctx.phase = phase;
    ctx.discs = discs;
    ctx.weights = weights;
    ctx.acts = acts;
    ctx.best = std::numeric_limits<double>::infinity();
    ctx.found = false;

    ctx.pool[0] = MpcState{
        x0[0], x0[1], x0[2], x0[3], x0[4], x0[5], x0[6], x0[7], x0[8],
        static_cast<int32_t>(x0[9])
    };
    ctx.dfs(0, 0, 0.0);

    if (!ctx.found) {
        for (int32_t i = 0; i < n_blk; ++i) out_best_idx[i] = 0;
        *out_best_cost = 0.0;
        return 0;
    }
    for (int32_t i = 0; i < n_blk; ++i) out_best_idx[i] = ctx.best_seq[i];
    *out_best_cost = ctx.best;
    return 1;
}

} // extern "C"
