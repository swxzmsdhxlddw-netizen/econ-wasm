#include "control_stats.hpp"

#include <algorithm>
#include <cmath>

namespace econ {

Status lyapunov_discrete(const double* A, int32_t n, int32_t max_iter,
                         double tol, double cap, double* P, double* scratch) noexcept {
    if (n <= 0 || n > kMaxLyapDim || !A || !P || !scratch) return Status::InvalidArg;
    if (max_iter <= 0) max_iter = 30;
    if (!(tol > 0.0)) tol = 1e-9;
    if (!(cap > 0.0)) cap = 1e7;

    const int32_t n2 = n * n;
    double* M = scratch;
    double* Q = M + n2;
    double* T = Q + n2;

    std::fill(P, P + n2, 0.0);
    for (int32_t i = 0; i < n; ++i) P[i * n + i] = 1.0;
    std::copy(A, A + n2, M);

    // Smith doubling iteration for discrete Lyapunov equation: P = A^T P A + I.
    for (int32_t it = 0; it < max_iter; ++it) {
        std::fill(Q, Q + n2, 0.0);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t k = 0; k < n; ++k) {
                const double pv = P[i * n + k];
                if (pv == 0.0) continue;
                for (int32_t j = 0; j < n; ++j) Q[i * n + j] += pv * M[k * n + j];
            }
        }
        std::fill(T, T + n2, 0.0);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t k = 0; k < n; ++k) {
                const double mv = M[k * n + i];
                if (mv == 0.0) continue;
                for (int32_t j = 0; j < n; ++j) T[i * n + j] += mv * Q[k * n + j];
            }
        }
        for (int32_t i = 0; i < n2; ++i) P[i] += T[i];

        std::fill(Q, Q + n2, 0.0);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t k = 0; k < n; ++k) {
                const double mv = M[i * n + k];
                if (mv == 0.0) continue;
                for (int32_t j = 0; j < n; ++j) Q[i * n + j] += mv * M[k * n + j];
            }
        }
        std::copy(Q, Q + n2, M);

        double mn = 0.0;
        double pn = 0.0;
        for (int32_t i = 0; i < n2; ++i) {
            mn += M[i] * M[i];
            pn += P[i] * P[i];
        }
        mn = std::sqrt(mn);
        pn = std::sqrt(pn);
        if (!std::isfinite(mn) || !std::isfinite(pn) || pn > cap) {
            return Status::NotConverged;
        }
        if (mn < tol) return Status::Ok;
    }
    return Status::NotConverged;
}

void covariance_matrix(const double* rows, int32_t n, int32_t d,
                       double shrink, double floor_val, double scale, int32_t ddof,
                       double* out_S, double* mu) noexcept {
    if (n <= 0 || d <= 0 || !rows || !out_S || !mu) return;
    std::fill(mu, mu + d, 0.0);
    for (int32_t t = 0; t < n; ++t) {
        const double* row = rows + static_cast<size_t>(t) * d;
        for (int32_t i = 0; i < d; ++i) mu[i] += row[i];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for (int32_t i = 0; i < d; ++i) mu[i] *= inv_n;

    const double den = static_cast<double>(std::max(1, n - ddof));
    const double f2 = floor_val * floor_val;
    for (int32_t i = 0; i < d; ++i) {
        for (int32_t j = i; j < d; ++j) {
            double v = 0.0;
            for (int32_t t = 0; t < n; ++t) {
                const double* row = rows + static_cast<size_t>(t) * d;
                v += (row[i] - mu[i]) * (row[j] - mu[j]);
            }
            v /= den;
            v = scale * ((i == j) ? (v + f2) : (v * (1.0 - shrink)));
            out_S[i * d + j] = v;
            out_S[j * d + i] = v;
        }
    }
}

} // namespace econ
