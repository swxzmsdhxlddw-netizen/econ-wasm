#include <cmath>
#include <cstdint>
#include <algorithm>
#include "econ_abi.h"

namespace {

constexpr int kNumActs = 27;
constexpr int kMaxH = 24;
constexpr int kMaxBlk = 8;

constexpr double kActs[kNumActs][3] = {
    {-0.25, -4.0, -0.005}, {-0.25, -4.0,  0.0}, {-0.25, -4.0,  0.005},
    {-0.25,  0.0, -0.005}, {-0.25,  0.0,  0.0}, {-0.25,  0.0,  0.005},
    {-0.25,  4.0, -0.005}, {-0.25,  4.0,  0.0}, {-0.25,  4.0,  0.005},
    { 0.0,  -4.0, -0.005}, { 0.0,  -4.0,  0.0}, { 0.0,  -4.0,  0.005},
    { 0.0,   0.0, -0.005}, { 0.0,   0.0,  0.0}, { 0.0,   0.0,  0.005},
    { 0.0,   4.0, -0.005}, { 0.0,   4.0,  0.0}, { 0.0,   4.0,  0.005},
    { 0.25, -4.0, -0.005}, { 0.25, -4.0,  0.0}, { 0.25, -4.0,  0.005},
    { 0.25,  0.0, -0.005}, { 0.25,  0.0,  0.0}, { 0.25,  0.0,  0.005},
    { 0.25,  4.0, -0.005}, { 0.25,  4.0,  0.0}, { 0.25,  4.0,  0.005},
};

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct MpcState {
    double pi, g, u, r, s, t, debt, L, d;
    int k;
};

struct MpcParams {
    double oil, rev, t0, spread;
    bool tr, proc, debt_rule;
    double gdp, disc;
    double uN, uKeep, okun, gKeep;
    double piTarget, gTarget;
    double aS, aR, aT, kR;
    double wPi, wU, wG;
};

inline double unemp_step(double u, double g, double noise, const MpcParams& p) {
    double slope = (g < 0.0) ? 0.18 : 0.12;
    return clamp_d(p.uN + p.uKeep * (u - p.uN) - p.okun * slope * g + noise, 0.02, 0.22);
}

inline void mpc_step(MpcState& x, const double a[3], const double* phase, int H, const MpcParams& p) {
    x.r = clamp_d(x.r + a[0], 0.5, 12.0);
    x.s = clamp_d(x.s + a[1], 40.0, 140.0);
    x.t = clamp_d(x.t + a[2], 0.05, 0.18);

    double want = clamp_d(5.0 + (x.pi - 0.025) * 22.0 + (x.g > 0.06 ? 0.35 : 0.0) - (x.g < -0.025 ? 0.55 : 0.0), 0.5, 12.0);
    x.pi = clamp_d(x.pi + (p.oil - 70.0) * 0.000035 + (x.s - 80.0) * 0.000025 + 0.22 * (want - x.r) * 0.0008, -0.02, 0.16);

    double ph = (x.k >= 0 && x.k < H) ? phase[x.k] : 0.0;
    x.k++;
    x.g = clamp_d(x.g * p.gKeep + ph, -0.12, 0.12);

    if (p.proc) {
        x.L += (x.s * 0.5 - x.L) / 12.0;
    }
    double pcShift = p.proc ? (-(1.0 - p.uKeep) * 0.0003 * (x.L - 40.0)) : 0.0;
    x.u = unemp_step(x.u, x.g, x.d + pcShift, p);
    x.d *= 0.85;

    double revScale = (p.t0 > 0.0) ? (0.5 + 0.5 * x.t / p.t0) : 0.5;
    x.debt = std::max(0.0, x.debt * (1.0 + p.spread / 1200.0) + x.s - p.rev * revScale);

    if (p.tr) {
        x.g = clamp_d(x.g + p.aS * (x.s - 80.0) - p.aR * (x.r - 5.0) - p.aT * (x.t - 0.1), -0.12, 0.12);
        x.pi = clamp_d(x.pi - p.kR * (x.r - 5.0), -0.02, 0.16);
    }
}

inline double mpc_cost(const MpcState& x, const double a[3], const MpcParams& p) {
    double d = p.debt_rule
        ? 2.0 * std::max(0.0, x.debt / std::max(1.0, 12.0 * p.gdp) - 1.5)
        : std::max(0.0, x.debt - 20000.0) / 5000.0;

    double dpi = (x.pi - p.piTarget) * 100.0;
    double du  = (x.u  - p.uN) * 100.0;
    double dg  = (x.g  - p.gTarget) * 100.0;
    double dr  = a[0] / 0.25;
    return p.wPi * dpi * dpi
         + p.wU  * du  * du
         + p.wG  * dg  * dg
         + d * d
         + 0.3 * dr * dr * 0.2
         + 0.05 * (std::fabs(a[1]) / 4.0 + std::fabs(a[2]) / 0.005);
}

void dfs(
    int d, int k, double cost,
    int H, int blk, int nBlk,
    const double* phase, const double* discs, const MpcParams& p,
    MpcState pool[kMaxBlk + 1],
    int32_t cur[kMaxBlk], int32_t bestSeq[kMaxBlk],
    double& best, bool& found
) {
    if (cost >= best) return;
    if (k >= H) {
        best = cost;
        found = true;
        for (int i = 0; i < nBlk; ++i) bestSeq[i] = cur[i];
        return;
    }

    const MpcState& x0 = pool[d];
    MpcState& y = pool[d + 1];
    int steps = std::min(blk, H - k);

    for (int idx = 0; idx < kNumActs; ++idx) {
        const double* a = kActs[idx];
        y = x0;
        double c = cost;
        for (int j = 0; j < steps; ++j) {
            mpc_step(y, a, phase, H, p);
            c += discs[k + j] * mpc_cost(y, a, p);
            if (c >= best) break;
        }
        if (c >= best || !std::isfinite(c)) continue;
        cur[d] = idx;
        dfs(d + 1, k + steps, c, H, blk, nBlk, phase, discs, p, pool, cur, bestSeq, best, found);
    }
}

} // namespace

// state_in:      9 doubles [pi, g, u, r, s, t, debt, L, d]
// phase_in:      H doubles [env.phase[0..H-1]]
// params_in:    22 doubles [oil, rev, t0, spread, tr, proc, debt_rule, gdp, disc,
//                           uN, uKeep, okun, gKeep, piTarget, gTarget,
//                           aS, aR, aT, kR, wPi, wU, wG]
// best_seq_out: nBlk int32_t action indices in [0..26]
// best_cost_out: 1 double
extern "C" int32_t mpc_solve_f64(
    int32_t H,
    int32_t blk,
    const double* state_in,
    const double* phase_in,
    const double* params_in,
    int32_t* best_seq_out,
    double* best_cost_out
) {
    if (!state_in || !phase_in || !params_in || !best_seq_out || !best_cost_out) return 0;
    if (H <= 0 || H > kMaxH || blk <= 0) return 0;
    int nBlk = (H + blk - 1) / blk;
    if (nBlk <= 0 || nBlk > kMaxBlk) return 0;

    MpcParams p{};
    p.oil       = params_in[0];
    p.rev       = params_in[1];
    p.t0        = params_in[2];
    p.spread    = params_in[3];
    p.tr        = params_in[4] != 0.0;
    p.proc      = params_in[5] != 0.0;
    p.debt_rule = params_in[6] != 0.0;
    p.gdp       = params_in[7];
    p.disc      = params_in[8];
    p.uN        = params_in[9];
    p.uKeep     = params_in[10];
    p.okun      = params_in[11];
    p.gKeep     = params_in[12];
    p.piTarget  = params_in[13];
    p.gTarget   = params_in[14];
    p.aS        = params_in[15];
    p.aR        = params_in[16];
    p.aT        = params_in[17];
    p.kR        = params_in[18];
    p.wPi       = params_in[19];
    p.wU        = params_in[20];
    p.wG        = params_in[21];

    double discs[kMaxH];
    double pw = 1.0;
    for (int i = 0; i < H; ++i) {
        discs[i] = pw;
        pw *= p.disc;
    }

    MpcState pool[kMaxBlk + 1]{};
    pool[0] = {
        state_in[0], state_in[1], state_in[2], state_in[3],
        state_in[4], state_in[5], state_in[6], state_in[7],
        state_in[8], 0
    };

    int32_t cur[kMaxBlk]{};
    int32_t bestSeq[kMaxBlk]{};
    double best = HUGE_VAL;
    bool found = false;

    dfs(0, 0, 0.0, H, blk, nBlk, phase_in, discs, p, pool, cur, bestSeq, best, found);

    if (!found) {
        for (int i = 0; i < nBlk; ++i) best_seq_out[i] = 13; // [0, 0, 0]
        *best_cost_out = 0.0;
        return 0;
    }
    for (int i = 0; i < nBlk; ++i) best_seq_out[i] = bestSeq[i];
    *best_cost_out = best;
    return 1;
}
