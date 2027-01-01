#include "econ_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

struct Mulberry32 {
    uint32_t state;
    explicit Mulberry32(uint32_t seed) : state(seed) {}
    inline double next() {
        state = state + 0x6D2B79F5u;
        uint32_t t = (state ^ (state >> 15)) * (1u | state);
        t ^= t + (t ^ (t >> 7)) * (61u | t);
        return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
    }
};

inline double bk_car_cached(double s_i, double e_i, double l_i, double lent_i) {
    const double denom = std::max(1.0, l_i + 0.2 * lent_i + 0.1 * s_i);
    return e_i / denom;
}

inline void ensure_x_copy(const double* x_src, double* x_buf, int32_t nb,
                          bool& x_dirty, const double*& x_ro) {
    if (!x_dirty) {
        std::memcpy(x_buf, x_src, static_cast<size_t>(nb * nb) * sizeof(double));
        x_dirty = true;
        x_ro = x_buf;
    }
}

inline void bk_liquidity_opt(
    double* __restrict__ D, double* __restrict__ R, double* __restrict__ S,
    double* __restrict__ E, const double* __restrict__ L,
    const double* __restrict__ dead, double* __restrict__ lent,
    const double* x_src, double* x_buf, bool& x_dirty, const double*& x_ro,
    int32_t nb, int32_t i, double panic, double minCar, double lolrCar) {
    double need = D[i] * 0.08 - R[i];
    if (need <= 0.0) return;

    if (panic < 0.4 && bk_car_cached(S[i], E[i], L[i], lent[i]) >= minCar) {
        for (int32_t j = 0; j < nb && need > 0.0; ++j) {
            if (j == i || dead[j] != 0.0) continue;
            const double avail = std::max(0.0, R[j] - D[j] * 0.1);
            if (avail <= 0.0) continue;
            const double q = std::min(need, avail);
            R[j] -= q;
            R[i] += q;
            ensure_x_copy(x_src, x_buf, nb, x_dirty, x_ro);
            x_buf[j * nb + i] += q;
            lent[j] += q;
            need -= q;
        }
    }

    if (need > 0.0 && S[i] > 0.0) {
        const double cut = 0.04 + 0.2 * panic;
        const double inv = 1.0 / (1.0 - cut);
        const double sell = std::min(S[i], need * inv);
        S[i] -= sell;
        R[i] += sell * (1.0 - cut);
        E[i] -= sell * cut;
        need -= sell * (1.0 - cut);
        const double hair = cut * sell * (1.0 / 120000.0);
        for (int32_t j = 0; j < nb; ++j) {
            if (j == i || dead[j] != 0.0) continue;
            const double h = std::min(S[j], S[j] * hair);
            S[j] -= h;
            E[j] -= h;
        }
    }

    if (need > 0.0 && bk_car_cached(S[i], E[i], L[i], lent[i]) >= lolrCar) {
        R[i] += need;
        D[i] += need;
    }
}

inline void bk_cascade_opt(
    double* __restrict__ D, double* __restrict__ R, double* __restrict__ S,
    double* __restrict__ E, const double* __restrict__ L,
    double* __restrict__ dead, double* __restrict__ lent,
    const double* x_src, double* x_buf, bool& x_dirty, const double*& x_ro,
    int32_t nb, double& panic,
    double lgd, double minCar, double lolrCar, double rebuild,
    int32_t* __restrict__ queue, int32_t qhead, int32_t qtail,
    uint64_t& failed_mask, int32_t& fCount) {
    // Fast exit: 99%+ of months have zero failures in queue.
    if (qhead >= qtail) return;

    double total = 0.0;
    for (int32_t i = 0; i < nb; ++i) total += std::max(0.0, D[i]);
    if (total < 1.0) total = 1.0;

    uint64_t queued_mask = 0;
    for (int32_t k = qhead; k < qtail; ++k) queued_mask |= (1ULL << queue[k]);

    while (qhead < qtail) {
        const int32_t f = queue[qhead++];
        queued_mask &= ~(1ULL << f);
        if (dead[f] != 0.0) continue;
        dead[f] = rebuild;
        const uint64_t fbit = 1ULL << f;
        if (!(failed_mask & fbit)) {
            failed_mask |= fbit;
            ++fCount;
        }
        panic = std::min(1.0, panic + 0.25 + D[f] / total);

        ensure_x_copy(x_src, x_buf, nb, x_dirty, x_ro);
        const double one_m_lgd = 1.0 - lgd;
        for (int32_t i = 0; i < nb; ++i) {
            if (dead[i] != 0.0) continue;
            const double l_if = x_buf[i * nb + f];
            const double o_fi = x_buf[f * nb + i];
            E[i] -= l_if * lgd;
            R[i] += l_if * one_m_lgd;
            R[i] -= o_fi;
            x_buf[i * nb + f] = 0.0;
            x_buf[f * nb + i] = 0.0;
            if (l_if != 0.0) {
                double s = 0.0;
                const double* row = x_buf + i * nb;
                for (int32_t j = 0; j < nb; ++j) s += row[j];
                lent[i] = s;
            }
        }
        lent[f] = 0.0;

        for (int32_t i = 0; i < nb; ++i) {
            if (dead[i] != 0.0) continue;
            const uint64_t ibit = 1ULL << i;
            if (queued_mask & ibit) continue;
            if (panic >= 0.5 && bk_car_cached(S[i], E[i], L[i], lent[i]) < minCar) {
                const double out_amt = D[i] * 0.15;
                D[i] -= out_amt;
                R[i] -= out_amt;
            }
            if (D[i] * 0.08 > R[i]) {
                bk_liquidity_opt(D, R, S, E, L, dead, lent,
                                 x_src, x_buf, x_dirty, x_ro,
                                 nb, i, panic, minCar, lolrCar);
            }
            if (E[i] <= 0.0 || R[i] < 0.0 || bk_car_cached(S[i], E[i], L[i], lent[i]) < 0.02) {
                queue[qtail++] = i;
                queued_mask |= ibit;
            }
        }
    }
}

} // namespace

extern "C" {

ECON_EXPORT double dot_f64(const double* a, const double* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

ECON_EXPORT void mat_vec_f64(
    const double* M, const double* v, int32_t rows, int32_t cols, double* out) {
    for (int32_t i = 0; i < rows; ++i) {
        double s = 0.0;
        const double* row = M + i * cols;
        for (int32_t j = 0; j < cols; ++j) s += row[j] * v[j];
        out[i] = s;
    }
}

ECON_EXPORT void mat_mul_f64(
    const double* A, const double* B, int32_t m, int32_t k, int32_t n, double* C) {
    std::fill(C, C + m * n, 0.0);
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t p = 0; p < k; ++p) {
            const double a = A[i * k + p];
            if (a == 0.0) continue;
            const double* b_row = B + p * n;
            double* c_row = C + i * n;
            for (int32_t j = 0; j < n; ++j) c_row[j] += a * b_row[j];
        }
    }
}

ECON_EXPORT void maha_dist_batch_f64(
    const double* D, const double* Sinv, int32_t count, int32_t dim, double* out) {
    for (int32_t t = 0; t < count; ++t) {
        double q = 0.0;
        const double* d = D + t * dim;
        for (int32_t i = 0; i < dim; ++i) {
            double r = 0.0;
            const double* srow = Sinv + i * dim;
            for (int32_t j = 0; j < dim; ++j) r += srow[j] * d[j];
            q += d[i] * r;
        }
        out[t] = (q > 0.0) ? std::sqrt(q) : 0.0;
    }
}

ECON_EXPORT int32_t solve_f64(
    const double* M, const double* b, int32_t n, double* x, double* scratch) {
    if (n <= 0 || !M || !b || !x || !scratch) return 0;
    const int32_t w = n + 1;
    double* a = scratch;
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) a[i * w + j] = M[i * n + j];
        a[i * w + n] = b[i];
    }
    for (int32_t c = 0; c < n; ++c) {
        int32_t p = c;
        double mx = std::abs(a[c * w + c]);
        for (int32_t r = c + 1; r < n; ++r) {
            const double z = std::abs(a[r * w + c]);
            if (z > mx) { mx = z; p = r; }
        }
        if (!std::isfinite(mx) || mx < 1e-12) return 0;
        if (p != c) {
            for (int32_t j = c; j <= n; ++j) std::swap(a[c * w + j], a[p * w + j]);
        }
        const double piv = a[c * w + c];
        for (int32_t r = 0; r < n; ++r) {
            if (r == c) continue;
            const double f = a[r * w + c] / piv;
            for (int32_t j = c; j <= n; ++j) a[r * w + j] -= f * a[c * w + j];
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        x[i] = a[i * w + n] / a[i * w + i];
        if (!std::isfinite(x[i])) return 0;
    }
    return 1;
}

ECON_EXPORT int32_t lyap_f64(
    const double* A, int32_t n, int32_t maxIter, double tol, double cap,
    double* P, double* scratch) {
    if (n <= 0 || n > 64 || !A || !P || !scratch) return 0;
    if (maxIter <= 0) maxIter = 30;
    if (!(tol > 0.0)) tol = 1e-9;
    if (!(cap > 0.0)) cap = 1e7;

    const int32_t n2 = n * n;
    double* M = scratch;
    double* Q = M + n2;
    double* T = Q + n2;

    std::fill(P, P + n2, 0.0);
    for (int32_t i = 0; i < n; ++i) P[i * n + i] = 1.0;
    std::copy(A, A + n2, M);

    for (int32_t it = 0; it < maxIter; ++it) {
        std::fill(Q, Q + n2, 0.0);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t k = 0; k < n; ++k) {
                const double pv = P[i * n + k];
                if (pv == 0.0) continue;
                for (int32_t j = 0; j < n; ++j) Q[i * n + j] += pv * M[k * n + j];
            }
        std::fill(T, T + n2, 0.0);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t k = 0; k < n; ++k) {
                const double mv = M[k * n + i];
                if (mv == 0.0) continue;
                for (int32_t j = 0; j < n; ++j) T[i * n + j] += mv * Q[k * n + j];
            }
        for (int32_t i = 0; i < n2; ++i) P[i] += T[i];

        std::fill(Q, Q + n2, 0.0);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t k = 0; k < n; ++k) {
                const double mv = M[i * n + k];
                if (mv == 0.0) continue;
                for (int32_t j = 0; j < n; ++j) Q[i * n + j] += mv * M[k * n + j];
            }
        std::copy(Q, Q + n2, M);

        double mn = 0.0, pn = 0.0;
        for (int32_t i = 0; i < n2; ++i) {
            mn += M[i] * M[i];
            pn += P[i] * P[i];
        }
        mn = std::sqrt(mn);
        pn = std::sqrt(pn);
        if (!std::isfinite(mn) || !std::isfinite(pn) || pn > cap) return 0;
        if (mn < tol) return 1;
    }
    return 0;
}

ECON_EXPORT void cov_matrix_f64(
    const double* rows, int32_t n, int32_t d,
    double shrink, double floor_val, double scale, int32_t ddof,
    double* outS, double* mu) {
    if (n <= 0 || d <= 0 || !rows || !outS || !mu) return;
    std::fill(mu, mu + d, 0.0);
    for (int32_t t = 0; t < n; ++t) {
        const double* row = rows + t * d;
        for (int32_t i = 0; i < d; ++i) mu[i] += row[i];
    }
    for (int32_t i = 0; i < d; ++i) mu[i] /= static_cast<double>(n);

    const double den = static_cast<double>(std::max(1, n - ddof));
    const double f2 = floor_val * floor_val;
    for (int32_t i = 0; i < d; ++i) {
        for (int32_t j = i; j < d; ++j) {
            double v = 0.0;
            for (int32_t t = 0; t < n; ++t) {
                const double* row = rows + t * d;
                v += (row[i] - mu[i]) * (row[j] - mu[j]);
            }
            v /= den;
            v = scale * ((i == j) ? (v + f2) : (v * (1.0 - shrink)));
            outS[i * d + j] = v;
            outS[j * d + i] = v;
        }
    }
}

ECON_EXPORT void mc_bank_run(
    int32_t nb, int32_t n, uint32_t seed, double panic0,
    const double* f, const double* x, const double* p,
    double* scratch, int32_t* out) {
    if (!out || nb <= 0 || nb > 64 || !f || !x || !p || !scratch) return;
    std::fill(out, out + 2 + nb, 0);
    if (n <= 0) return;

    const double shock     = p[0];
    const double lgd       = p[1];
    const double one_m_lgd = 1.0 - lgd;
    const double minCar    = p[2];
    const double lolrCar   = p[3];
    const double rebuild   = p[4];
    const double d_nb      = static_cast<double>(nb);

    // Precompute initial interbank lent row sums once for all n trials.
    double lent0[64];
    for (int32_t i = 0; i < nb; ++i) {
        double s = 0.0;
        const double* row = x + i * nb;
        for (int32_t j = 0; j < nb; ++j) s += row[j];
        lent0[i] = s;
    }

    double* __restrict__ D    = scratch;
    double* __restrict__ R    = D + nb;
    double* __restrict__ S    = R + nb;
    double* __restrict__ E    = S + nb;
    double* __restrict__ L    = E + nb;
    double* __restrict__ bad  = L + nb;
    double* __restrict__ dead = bad + nb;
    double* __restrict__ risk = dead + nb;
    double* __restrict__ Xbuf = risk + nb;

    const size_t f_bytes = static_cast<size_t>(8 * nb) * sizeof(double);
    const size_t nb_bytes = static_cast<size_t>(nb) * sizeof(double);

    Mulberry32 rng(seed);
    int32_t queue[64];
    double lent[64];

    for (int32_t r = 0; r < n; ++r) {
        std::memcpy(D, f, f_bytes);
        std::memcpy(lent, lent0, nb_bytes);

        bool x_dirty = false;
        const double* x_ro = x;
        uint64_t failed_mask = 0;
        double panic = panic0;
        int32_t fCount = 0;

        for (int32_t m = 0; m < 12; ++m) {
            if (rng.next() < shock) {
                const int32_t idx = static_cast<int32_t>(rng.next() * d_nb);
                if (dead[idx] == 0.0) {
                    bad[idx] += L[idx] * (0.05 + rng.next() * 0.1);
                }
            }
            int32_t qtail = 0;
            for (int32_t i = 0; i < nb; ++i) {
                if (dead[i] != 0.0) continue;
                bad[i] += L[i] * 0.0015 * risk[i];
                const double off = bad[i] * 0.125;
                bad[i] -= off;
                L[i]   -= off;
                E[i]   -= off * lgd;
                R[i]   += off * one_m_lgd;
                if (D[i] * 0.08 > R[i]) {
                    bk_liquidity_opt(D, R, S, E, L, dead, lent,
                                     x, Xbuf, x_dirty, x_ro,
                                     nb, i, panic, minCar, lolrCar);
                }
                if (E[i] <= 0.0 || R[i] < 0.0 || bk_car_cached(S[i], E[i], L[i], lent[i]) < 0.02) {
                    queue[qtail++] = i;
                }
            }
            if (qtail > 0) {
                bk_cascade_opt(D, R, S, E, L, dead, lent,
                               x, Xbuf, x_dirty, x_ro,
                               nb, panic, lgd, minCar, lolrCar, rebuild,
                               queue, 0, qtail, failed_mask, fCount);
            }
            panic *= 0.7;
        }

        if (fCount > 0) {
            out[0] += 1;
            if (fCount >= 3) out[1] += 1;
            uint64_t mask = failed_mask;
            while (mask) {
                const int32_t idx = __builtin_ctzll(mask);
                out[2 + idx] += 1;
                mask &= mask - 1;
            }
        }
    }
}

ECON_EXPORT void mc_food_run(
    int32_t n, uint32_t seed, const double* p, double* out) {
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
    Mulberry32 rng(seed);
    double short_sum = 0.0;
    double price_sum = 0.0;

    for (int32_t r = 0; r < n; ++r) {
        double stock = stock0;
        double price = price0;
        int32_t ban = static_cast<int32_t>(ban0);
        int32_t bad = static_cast<int32_t>(bad0);
        double cut = cut0;
        int32_t hit = 0;

        for (int32_t m = 0; m < 12; ++m) {
            if (!bad && rng.next() < 0.01) {
                bad = 12;
                cut = 0.08 + rng.next() * 0.15;
            }
            if (!ban && rng.next() < 0.008) {
                ban = 8 + static_cast<int32_t>(rng.next() * 7.0);
            }
            const double y = base * (bad ? (1.0 - cut) : 1.0);
            const double home = 0.4 * y;
            const double buy = std::min(0.75 * (ban ? 0.6 : 1.0),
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

} // extern "C"
