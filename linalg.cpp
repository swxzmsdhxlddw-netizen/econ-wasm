#include "linalg.hpp"

#include <algorithm>
#include <cmath>

namespace econ {

double dot(const double* a, const double* b, int32_t n) noexcept {
    if (!a || !b || n <= 0) return 0.0;
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void mat_vec(const double* M, const double* v,
             int32_t rows, int32_t cols, double* out) noexcept {
    if (!M || !v || !out || rows <= 0 || cols <= 0) return;
    for (int32_t i = 0; i < rows; ++i) {
        double s = 0.0;
        const double* row = M + static_cast<size_t>(i) * cols;
        for (int32_t j = 0; j < cols; ++j) s += row[j] * v[j];
        out[i] = s;
    }
}

void mat_mul(const double* A, const double* B,
             int32_t m, int32_t k, int32_t n, double* C) noexcept {
    if (!A || !B || !C || m <= 0 || k <= 0 || n <= 0) return;
    std::fill(C, C + static_cast<size_t>(m) * n, 0.0);
    for (int32_t i = 0; i < m; ++i) {
        double* c_row = C + static_cast<size_t>(i) * n;
        const double* a_row = A + static_cast<size_t>(i) * k;
        for (int32_t p = 0; p < k; ++p) {
            const double a = a_row[p];
            if (a == 0.0) continue;
            const double* b_row = B + static_cast<size_t>(p) * n;
            for (int32_t j = 0; j < n; ++j) c_row[j] += a * b_row[j];
        }
    }
}

void maha_dist_batch(const double* D, const double* Sinv,
                     int32_t count, int32_t dim, double* out) noexcept {
    if (!D || !Sinv || !out || count <= 0 || dim <= 0) return;
    for (int32_t t = 0; t < count; ++t) {
        double q = 0.0;
        const double* d = D + static_cast<size_t>(t) * dim;
        for (int32_t i = 0; i < dim; ++i) {
            double r = 0.0;
            const double* srow = Sinv + static_cast<size_t>(i) * dim;
            for (int32_t j = 0; j < dim; ++j) r += srow[j] * d[j];
            q += d[i] * r;
        }
        out[t] = (q > 0.0) ? std::sqrt(q) : 0.0;
    }
}

Status solve_linear(const double* M, const double* b,
                    int32_t n, double* x, double* scratch) noexcept {
    if (n <= 0 || !M || !b || !x || !scratch) return Status::InvalidArg;
    const int32_t w = n + 1;
    double* a = scratch;

    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) a[i * w + j] = M[i * n + j];
        a[i * w + n] = b[i];
    }

    // Gauss-Jordan elimination with partial pivoting.
    for (int32_t c = 0; c < n; ++c) {
        int32_t p = c;
        double mx = std::abs(a[c * w + c]);
        for (int32_t r = c + 1; r < n; ++r) {
            const double z = std::abs(a[r * w + c]);
            if (z > mx) {
                mx = z;
                p = r;
            }
        }
        if (!std::isfinite(mx) || mx < 1e-12) return Status::Singular;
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
        if (!std::isfinite(x[i])) return Status::Singular;
    }
    return Status::Ok;
}

} // namespace econ
