#include "econ_abi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__clang__) || defined(__GNUC__)
  #define ECON_RESTRICT __restrict__
#else
  #define ECON_RESTRICT
#endif

// ============================================================================
// econ_math.cpp — Structured C++17 Core (All 9 WASM Exports)
//
// Layers:
//   1. econ::rng    — Deterministic Mulberry32 PRNG (explicit state, no globals)
//   2. econ::linalg — Pure linear algebra & covariance kernels
//   3. econ::mc     — Bank contagion & food security Monte Carlo engines
//   4. extern "C"   — Thin C ABI export layer (100% signature-compatible)
// ============================================================================

namespace econ {

inline constexpr std::size_t idx2d(int32_t r, int32_t c, int32_t stride) noexcept {
    return static_cast<std::size_t>(r) * static_cast<std::size_t>(stride) +
           static_cast<std::size_t>(c);
}

// ----------------------------------------------------------------------------
// 1. Deterministic PRNG
// ----------------------------------------------------------------------------
namespace rng {

struct Mulberry32 {
    uint32_t state;
    explicit Mulberry32(uint32_t seed) noexcept : state(seed) {}

    inline double next() noexcept {
        state = state + 0x6D2B79F5u;
        uint32_t t = (state ^ (state >> 15)) * (1u | state);
        t ^= t + (t ^ (t >> 7)) * (61u | t);
        return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
    }
};

} // namespace rng

// ----------------------------------------------------------------------------
// 2. Linear Algebra & Statistics Kernels
// ----------------------------------------------------------------------------
namespace linalg {

constexpr int32_t kMaxLyapDim = 64;
constexpr int32_t kDefaultLyapMaxIter = 30;
constexpr double kDefaultLyapTol = 1e-9;
constexpr double kDefaultLyapCap = 1e7;
constexpr double kPivotMinAbs = 1e-12;

inline double dot(const double* ECON_RESTRICT a,
                  const double* ECON_RESTRICT b,
                  int32_t n) noexcept {
    if (!a || !b || n <= 0) return 0.0;
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void mat_vec(const double* ECON_RESTRICT M,
                    const double* ECON_RESTRICT v,
                    int32_t rows,
                    int32_t cols,
                    double* ECON_RESTRICT out) noexcept {
    if (!M || !v || !out || rows <= 0 || cols <= 0) return;
    for (int32_t i = 0; i < rows; ++i) {
        const double* row = M + idx2d(i, 0, cols);
        double sum = 0.0;
        for (int32_t j = 0; j < cols; ++j) {
            sum += row[j] * v[j];
        }
        out[i] = sum;
    }
}

// Cache-friendly i-p-j matrix multiplication: C = A * B
inline void mat_mul(const double* ECON_RESTRICT A,
                    const double* ECON_RESTRICT B,
                    int32_t m,
                    int32_t k,
                    int32_t n,
                    double* ECON_RESTRICT C) noexcept {
    if (!A || !B || !C || m <= 0 || k <= 0 || n <= 0) return;
    const std::size_t out_len =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    std::fill(C, C + out_len, 0.0);
    for (int32_t i = 0; i < m; ++i) {
        const double* a_row = A + idx2d(i, 0, k);
        double* c_row = C + idx2d(i, 0, n);
        for (int32_t p = 0; p < k; ++p) {
            const double a = a_row[p];
            if (a == 0.0) continue;
            const double* b_row = B + idx2d(p, 0, n);
            for (int32_t j = 0; j < n; ++j) {
                c_row[j] += a * b_row[j];
            }
        }
    }
}

// Cache-friendly transposed-left multiplication: C = A^T * B
// A is (k x m), B is (k x n), C is (m x n).
inline void mat_mul_trans_left(const double* ECON_RESTRICT A,
                               const double* ECON_RESTRICT B,
                               int32_t m,
                               int32_t k,
                               int32_t n,
                               double* ECON_RESTRICT C) noexcept {
    const std::size_t out_len =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    std::fill(C, C + out_len, 0.0);
    for (int32_t p = 0; p < k; ++p) {
        const double* a_row = A + idx2d(p, 0, m);
        const double* b_row = B + idx2d(p, 0, n);
        for (int32_t i = 0; i < m; ++i) {
            const double a = a_row[i];
            if (a == 0.0) continue;
            double* c_row = C + idx2d(i, 0, n);
            for (int32_t j = 0; j < n; ++j) {
                c_row[j] += a * b_row[j];
            }
        }
    }
}

inline void maha_dist_batch(const double* ECON_RESTRICT D,
                            const double* ECON_RESTRICT Sinv,
                            int32_t count,
                            int32_t dim,
                            double* ECON_RESTRICT out) noexcept {
    if (!D || !Sinv || !out || count <= 0 || dim <= 0) return;
    for (int32_t t = 0; t < count; ++t) {
        const double* d = D + idx2d(t, 0, dim);
        double q = 0.0;
        for (int32_t i = 0; i < dim; ++i) {
            const double* srow = Sinv + idx2d(i, 0, dim);
            double r = 0.0;
            for (int32_t j = 0; j < dim; ++j) {
                r += srow[j] * d[j];
            }
            q += d[i] * r;
        }
        out[t] = (q > 0.0 && std::isfinite(q)) ? std::sqrt(q) : 0.0;
    }
}

inline int32_t solve_linear(const double* ECON_RESTRICT M,
                            const double* ECON_RESTRICT b,
                            int32_t n,
                            double* ECON_RESTRICT x,
                            double* ECON_RESTRICT scratch) noexcept {
    if (n <= 0 || !M || !b || !x || !scratch) return 0;

    const int32_t w = n + 1;
    double* a = scratch;
    for (int32_t i = 0; i < n; ++i) {
        const double* m_row = M + idx2d(i, 0, n);
        double* a_row = a + idx2d(i, 0, w);
        std::copy(m_row, m_row + n, a_row);
        a_row[n] = b[i];
    }

    for (int32_t c = 0; c < n; ++c) {
        int32_t p = c;
        double mx = std::abs(a[idx2d(c, c, w)]);
        for (int32_t r = c + 1; r < n; ++r) {
            const double z = std::abs(a[idx2d(r, c, w)]);
            if (z > mx) {
                mx = z;
                p = r;
            }
        }
        if (!std::isfinite(mx) || mx < kPivotMinAbs) return 0;
        if (p != c) {
            double* row_c = a + idx2d(c, 0, w);
            double* row_p = a + idx2d(p, 0, w);
            for (int32_t j = c; j <= n; ++j) {
                std::swap(row_c[j], row_p[j]);
            }
        }
        const double* row_c = a + idx2d(c, 0, w);
        const double piv = row_c[c];
        for (int32_t r = 0; r < n; ++r) {
            if (r == c) continue;
            double* row_r = a + idx2d(r, 0, w);
            const double f = row_r[c] / piv;
            if (f == 0.0) continue;
            row_r[c] = 0.0;
            for (int32_t j = c + 1; j <= n; ++j) {
                row_r[j] -= f * row_c[j];
            }
        }
    }

    for (int32_t i = 0; i < n; ++i) {
        const double xi = a[idx2d(i, n, w)] / a[idx2d(i, i, w)];
        if (!std::isfinite(xi)) return 0;
        x[i] = xi;
    }
    return 1;
}

inline double frobenius_norm(const double* ECON_RESTRICT M, std::size_t len) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        sum += M[i] * M[i];
    }
    return std::sqrt(sum);
}

inline int32_t solve_lyapunov(const double* ECON_RESTRICT A,
                              int32_t n,
                              int32_t maxIter,
                              double tol,
                              double cap,
                              double* ECON_RESTRICT P,
                              double* ECON_RESTRICT scratch) noexcept {
    if (n <= 0 || n > kMaxLyapDim || !A || !P || !scratch) return 0;
    if (maxIter <= 0) maxIter = kDefaultLyapMaxIter;
    if (!(tol > 0.0)) tol = kDefaultLyapTol;
    if (!(cap > 0.0)) cap = kDefaultLyapCap;

    const std::size_t n2 =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    double* M = scratch;
    double* Q = M + n2;
    double* T = Q + n2;

    std::fill(P, P + n2, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        P[idx2d(i, i, n)] = 1.0;
    }
    std::copy(A, A + n2, M);

    for (int32_t it = 0; it < maxIter; ++it) {
        mat_mul(P, M, n, n, n, Q);
        mat_mul_trans_left(M, Q, n, n, n, T);
        for (std::size_t i = 0; i < n2; ++i) {
            P[i] += T[i];
        }

        mat_mul(M, M, n, n, n, Q);
        std::copy(Q, Q + n2, M);

        const double mn = frobenius_norm(M, n2);
        const double pn = frobenius_norm(P, n2);
        if (!std::isfinite(mn) || !std::isfinite(pn) || pn > cap) return 0;
        if (mn < tol) return 1;
    }
    return 0;
}

inline void covariance_matrix(const double* ECON_RESTRICT rows,
                              int32_t n,
                              int32_t d,
                              double shrink,
                              double floor_val,
                              double scale,
                              int32_t ddof,
                              double* ECON_RESTRICT outS,
                              double* ECON_RESTRICT mu) noexcept {
    if (n <= 0 || d <= 0 || !rows || !outS || !mu) return;

    std::fill(mu, mu + d, 0.0);
    for (int32_t t = 0; t < n; ++t) {
        const double* row = rows + idx2d(t, 0, d);
        for (int32_t i = 0; i < d; ++i) {
            mu[i] += row[i];
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for (int32_t i = 0; i < d; ++i) {
        mu[i] *= inv_n;
    }

    const double den = static_cast<double>(std::max<int32_t>(1, n - ddof));
    const double f2 = floor_val * floor_val;
    const double keep_offdiag = 1.0 - shrink;

    for (int32_t i = 0; i < d; ++i) {
        const double mu_i = mu[i];
        for (int32_t j = i; j < d; ++j) {
            const double mu_j = mu[j];
            double v = 0.0;
            for (int32_t t = 0; t < n; ++t) {
                const double* row = rows + idx2d(t, 0, d);
                v += (row[i] - mu_i) * (row[j] - mu_j);
            }
            v /= den;
            v = scale * ((i == j) ? (v + f2) : (v * keep_offdiag));
            outS[idx2d(i, j, d)] = v;
            outS[idx2d(j, i, d)] = v;
        }
    }
}

} // namespace linalg

// ----------------------------------------------------------------------------
// 3. Monte Carlo Engines (Bank Contagion & Food Security)
// ----------------------------------------------------------------------------
namespace mc {

constexpr int32_t kMaxBanks = 64;
constexpr int32_t kSimMonths = 12;

constexpr double kReserveReqRatio = 0.08;
constexpr double kInterbankReserveBuf = 0.10;
constexpr double kInterbankPanicCap = 0.40;
constexpr double kFireSaleBaseCut = 0.04;
constexpr double kFireSalePanicSlope = 0.20;
constexpr double kFireSaleExternalityScale = 1.0 / 120000.0;
constexpr double kPanicRunThreshold = 0.50;
constexpr double kRunWithdrawRatio = 0.15;
constexpr double kPanicDefaultAdd = 0.25;
constexpr double kPanicDecay = 0.70;
constexpr double kCriticalCar = 0.02;
constexpr double kMonthlyNplDrift = 0.0015;
constexpr double kMonthlyWriteoffRatio = 0.125;

inline int32_t ctz64(uint64_t mask) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_ctzll(mask);
#else
    int32_t c = 0;
    while ((mask & 1ULL) == 0ULL) {
        mask >>= 1;
        ++c;
    }
    return c;
#endif
}

inline double car_cached(double s_i, double e_i, double l_i, double lent_i) noexcept {
    const double denom = std::max(1.0, l_i + 0.2 * lent_i + 0.1 * s_i);
    return e_i / denom;
}

// Copy-on-write interbank exposure matrix view (eliminates unused x_ro parameter)
struct InterbankMatrix {
    const double* src;
    double* buf;
    int32_t nb;
    bool dirty = false;

    inline double* ensure_mutable() noexcept {
        if (!dirty) {
            const std::size_t bytes =
                static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb) * sizeof(double);
            std::memcpy(buf, src, bytes);
            dirty = true;
        }
        return buf;
    }
};

struct BankStateView {
    double* ECON_RESTRICT D;
    double* ECON_RESTRICT R;
    double* ECON_RESTRICT S;
    double* ECON_RESTRICT E;
    double* ECON_RESTRICT L;
    double* ECON_RESTRICT bad;
    double* ECON_RESTRICT dead;
    double* ECON_RESTRICT risk;
    double* ECON_RESTRICT lent;
    int32_t nb;

    inline double car(int32_t i) const noexcept {
        return car_cached(S[i], E[i], L[i], lent[i]);
    }
};

struct BankParams {
    double shock;
    double lgd;
    double one_m_lgd;
    double minCar;
    double lolrCar;
    double rebuild;
};

inline void bk_liquidity(BankStateView& st,
                         InterbankMatrix& xmat,
                         int32_t i,
                         double panic,
                         const BankParams& params) noexcept {
    const int32_t nb = st.nb;
    double need = st.D[i] * kReserveReqRatio - st.R[i];
    if (need <= 0.0) return;

    // 1. Interbank borrowing
    if (panic < kInterbankPanicCap && st.car(i) >= params.minCar) {
        for (int32_t j = 0; j < nb && need > 0.0; ++j) {
            if (j == i || st.dead[j] != 0.0) continue;
            const double avail = std::max(0.0, st.R[j] - st.D[j] * kInterbankReserveBuf);
            if (avail <= 0.0) continue;
            const double q = std::min(need, avail);
            st.R[j] -= q;
            st.R[i] += q;
            double* xbuf = xmat.ensure_mutable();
            xbuf[idx2d(j, i, nb)] += q;
            st.lent[j] += q;
            need -= q;
        }
    }

    // 2. Security fire-sale with market externality haircut
    if (need > 0.0 && st.S[i] > 0.0) {
        const double cut = kFireSaleBaseCut + kFireSalePanicSlope * panic;
        const double inv = 1.0 / (1.0 - cut);
        const double sell = std::min(st.S[i], need * inv);
        st.S[i] -= sell;
        st.R[i] += sell * (1.0 - cut);
        st.E[i] -= sell * cut;
        need -= sell * (1.0 - cut);

        const double hair = cut * sell * kFireSaleExternalityScale;
        for (int32_t j = 0; j < nb; ++j) {
            if (j == i || st.dead[j] != 0.0) continue;
            const double h = std::min(st.S[j], st.S[j] * hair);
            st.S[j] -= h;
            st.E[j] -= h;
        }
    }

    // 3. Lender of last resort
    if (need > 0.0 && st.car(i) >= params.lolrCar) {
        st.R[i] += need;
        st.D[i] += need;
    }
}

inline void bk_cascade(BankStateView& st,
                       InterbankMatrix& xmat,
                       double& panic,
                       const BankParams& params,
                       int32_t* ECON_RESTRICT queue,
                       int32_t qhead,
                       int32_t qtail,
                       uint64_t& failed_mask,
                       int32_t& fCount) noexcept {
    if (qhead >= qtail) return;
    const int32_t nb = st.nb;

    double total = 0.0;
    for (int32_t i = 0; i < nb; ++i) {
        total += std::max(0.0, st.D[i]);
    }
    if (total < 1.0) total = 1.0;

    uint64_t queued_mask = 0;
    for (int32_t k = qhead; k < qtail; ++k) {
        queued_mask |= (1ULL << queue[k]);
    }

    while (qhead < qtail) {
        const int32_t f = queue[qhead++];
        const uint64_t fbit = 1ULL << f;
        queued_mask &= ~fbit;
        if (st.dead[f] != 0.0) continue;

        st.dead[f] = params.rebuild;
        if (!(failed_mask & fbit)) {
            failed_mask |= fbit;
            ++fCount;
        }
        panic = std::min(1.0, panic + kPanicDefaultAdd + st.D[f] / total);

        double* xbuf = xmat.ensure_mutable();
        for (int32_t i = 0; i < nb; ++i) {
            if (st.dead[i] != 0.0) continue;
            const double l_if = xbuf[idx2d(i, f, nb)];
            const double o_fi = xbuf[idx2d(f, i, nb)];
            st.E[i] -= l_if * params.lgd;
            st.R[i] += l_if * params.one_m_lgd;
            st.R[i] -= o_fi;
            xbuf[idx2d(i, f, nb)] = 0.0;
            xbuf[idx2d(f, i, nb)] = 0.0;
            if (l_if != 0.0) {
                double s = 0.0;
                const double* row = xbuf + idx2d(i, 0, nb);
                for (int32_t j = 0; j < nb; ++j) {
                    s += row[j];
                }
                st.lent[i] = s;
            }
        }
        st.lent[f] = 0.0;

        for (int32_t i = 0; i < nb; ++i) {
            if (st.dead[i] != 0.0) continue;
            const uint64_t ibit = 1ULL << i;
            if (queued_mask & ibit) continue;

            if (panic >= kPanicRunThreshold && st.car(i) < params.minCar) {
                const double out_amt = st.D[i] * kRunWithdrawRatio;
                st.D[i] -= out_amt;
                st.R[i] -= out_amt;
            }
            if (st.D[i] * kReserveReqRatio > st.R[i]) {
                bk_liquidity(st, xmat, i, panic, params);
            }
            if (st.E[i] <= 0.0 || st.R[i] < 0.0 || st.car(i) < kCriticalCar) {
                queue[qtail++] = i;
                queued_mask |= ibit;
            }
        }
    }
}

inline void run_bank_mc(int32_t nb,
                        int32_t n,
                        uint32_t seed,
                        double panic0,
                        const double* f,
                        const double* x,
                        const double* p,
                        double* scratch,
                        int32_t* out) noexcept {
    if (!out || nb <= 0 || nb > kMaxBanks || !f || !x || !p || !scratch) return;
    std::fill(out, out + 2 + nb, 0);
    if (n <= 0) return;

    const BankParams params{
        p[0],          // shock
        p[1],          // lgd
        1.0 - p[1],    // one_m_lgd
        p[2],          // minCar
        p[3],          // lolrCar
        p[4]           // rebuild
    };
    const double d_nb = static_cast<double>(nb);

    // Precompute initial interbank lent row sums once across all trials.
    double lent0[kMaxBanks];
    for (int32_t i = 0; i < nb; ++i) {
        double s = 0.0;
        const double* row = x + idx2d(i, 0, nb);
        for (int32_t j = 0; j < nb; ++j) {
            s += row[j];
        }
        lent0[i] = s;
    }

    double* D    = scratch;
    double* R    = D + nb;
    double* S    = R + nb;
    double* E    = S + nb;
    double* L    = E + nb;
    double* bad  = L + nb;
    double* dead = bad + nb;
    double* risk = dead + nb;
    double* Xbuf = risk + nb;

    const std::size_t f_bytes  = static_cast<std::size_t>(8) * static_cast<std::size_t>(nb) * sizeof(double);
    const std::size_t nb_bytes = static_cast<std::size_t>(nb) * sizeof(double);

    rng::Mulberry32 prng(seed);
    int32_t queue[kMaxBanks];
    double lent[kMaxBanks];

    for (int32_t r = 0; r < n; ++r) {
        std::memcpy(D, f, f_bytes);
        std::memcpy(lent, lent0, nb_bytes);

        BankStateView st{D, R, S, E, L, bad, dead, risk, lent, nb};
        InterbankMatrix xmat{x, Xbuf, nb, false};
        uint64_t failed_mask = 0;
        double panic = panic0;
        int32_t fCount = 0;

        for (int32_t m = 0; m < kSimMonths; ++m) {
            if (prng.next() < params.shock) {
                const int32_t idx = static_cast<int32_t>(prng.next() * d_nb);
                if (st.dead[idx] == 0.0) {
                    st.bad[idx] += st.L[idx] * (0.05 + prng.next() * 0.10);
                }
            }

            int32_t qtail = 0;
            for (int32_t i = 0; i < nb; ++i) {
                if (st.dead[i] != 0.0) continue;
                st.bad[i] += st.L[i] * kMonthlyNplDrift * st.risk[i];
                const double off = st.bad[i] * kMonthlyWriteoffRatio;
                st.bad[i] -= off;
                st.L[i]   -= off;
                st.E[i]   -= off * params.lgd;
                st.R[i]   += off * params.one_m_lgd;

                if (st.D[i] * kReserveReqRatio > st.R[i]) {
                    bk_liquidity(st, xmat, i, panic, params);
                }
                if (st.E[i] <= 0.0 || st.R[i] < 0.0 || st.car(i) < kCriticalCar) {
                    queue[qtail++] = i;
                }
            }

            if (qtail > 0) {
                bk_cascade(st, xmat, panic, params, queue, 0, qtail, failed_mask, fCount);
            }
            panic *= kPanicDecay;
        }

        if (fCount > 0) {
            out[0] += 1;
            if (fCount >= 3) out[1] += 1;
            uint64_t mask = failed_mask;
            while (mask) {
                const int32_t idx = ctz64(mask);
                out[2 + idx] += 1;
                mask &= mask - 1;
            }
        }
    }
}

inline void run_food_mc(int32_t n,
                        uint32_t seed,
                        const double* p,
                        double* out) noexcept {
    if (!out) return;
    out[0] = 0.0;
    out[1] = 0.0;
    if (n <= 0 || !p) return;

    const double stock0 = p[0];
    const double price0 = p[1];
    const double ban0   = p[2];
    const double bad0   = p[3];
    const double cut0   = p[4];
    const double yield0 = p[5];
    const double clim0  = (std::isfinite(p[6]) && p[6] > 0.0) ? p[6] : 1.0;
    const double fert   = p[7];

    const double base = yield0 / std::max(0.5, clim0);
    rng::Mulberry32 prng(seed);
    double short_sum = 0.0;
    double price_sum = 0.0;

    for (int32_t r = 0; r < n; ++r) {
        double stock = stock0;
        double price = price0;
        int32_t ban = static_cast<int32_t>(ban0);
        int32_t bad = static_cast<int32_t>(bad0);
        double cut = cut0;
        int32_t hit = 0;

        for (int32_t m = 0; m < kSimMonths; ++m) {
            if (!bad && prng.next() < 0.01) {
                bad = 12;
                cut = 0.08 + prng.next() * 0.15;
            }
            if (!ban && prng.next() < 0.008) {
                ban = 8 + static_cast<int32_t>(prng.next() * 7.0);
            }
            const double y = base * (bad ? (1.0 - cut) : 1.0);
            const double home = 0.4 * y;
            const double buy = std::min(
                0.75 * (ban ? 0.6 : 1.0),
                std::max(0.0, 1.0 - home) + std::max(0.0, 1.5 - stock) * 0.1);
            stock += home + buy - 1.0;
            const double gap = std::max(0.0, -stock);
            if (gap > 0.0) hit = 1;
            stock = std::min(3.0, std::max(0.0, stock));

            const double y_clamped = std::min(1.3, std::max(0.5, y));
            const double target = 0.4 * (0.6 + 0.4 * fert) / y_clamped
                                + 0.6 * (ban ? 1.45 : 1.0)
                                + 3.0 * gap;
            price = std::min(3.0, std::max(0.6, price + 0.2 * (target - price)));
            if (ban > 0) --ban;
            if (bad > 0) --bad;
        }
        short_sum += static_cast<double>(hit);
        price_sum += price;
    }

    out[0] = short_sum;
    out[1] = price_sum;
}

} // namespace mc

} // namespace econ

// ============================================================================
// 4. Thin C ABI Export Layer (exact 9-function contract)
// ============================================================================
extern "C" {

ECON_EXPORT double dot_f64(const double* a, const double* b, int32_t n) {
    return econ::linalg::dot(a, b, n);
}

ECON_EXPORT void mat_vec_f64(
    const double* M, const double* v, int32_t rows, int32_t cols, double* out) {
    econ::linalg::mat_vec(M, v, rows, cols, out);
}

ECON_EXPORT void mat_mul_f64(
    const double* A, const double* B, int32_t m, int32_t k, int32_t n, double* C) {
    econ::linalg::mat_mul(A, B, m, k, n, C);
}

ECON_EXPORT void maha_dist_batch_f64(
    const double* D, const double* Sinv, int32_t count, int32_t dim, double* out) {
    econ::linalg::maha_dist_batch(D, Sinv, count, dim, out);
}

ECON_EXPORT int32_t solve_f64(
    const double* M, const double* b, int32_t n, double* x, double* scratch) {
    return econ::linalg::solve_linear(M, b, n, x, scratch);
}

ECON_EXPORT int32_t lyap_f64(
    const double* A, int32_t n, int32_t maxIter, double tol, double cap,
    double* P, double* scratch) {
    return econ::linalg::solve_lyapunov(A, n, maxIter, tol, cap, P, scratch);
}

ECON_EXPORT void cov_matrix_f64(
    const double* rows, int32_t n, int32_t d,
    double shrink, double floor_val, double scale, int32_t ddof,
    double* outS, double* mu) {
    econ::linalg::covariance_matrix(rows, n, d, shrink, floor_val, scale, ddof, outS, mu);
}

ECON_EXPORT void mc_bank_run(
    int32_t nb, int32_t n, uint32_t seed, double panic0,
    const double* f, const double* x, const double* p,
    double* scratch, int32_t* out) {
    econ::mc::run_bank_mc(nb, n, seed, panic0, f, x, p, scratch, out);
}

ECON_EXPORT void mc_food_run(
    int32_t n, uint32_t seed, const double* p, double* out) {
    econ::mc::run_food_mc(n, seed, p, out);
}

} // extern "C"
