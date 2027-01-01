// econ_math.cpp — Pure zero-import C++ numerical kernels matching MATH_CORE & ECON_WASM ABI
// Local native test:  g++ -O3 -std=c++17 econ_math.cpp -DECON_NATIVE_TEST -lm -o econ_math_test && ./econ_math_test
// Browser WASM build: see build_wasm.sh

#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" {

// 8-byte aligned dot product
double dot_f64(const double* a, const double* b, int n) {
    if (!a || !b || n <= 0) return 0.0;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// out[rows] = M[rows * cols] * v[cols]
void mat_vec_f64(const double* M, const double* v, int rows, int cols, double* out) {
    if (!M || !v || !out || rows <= 0 || cols <= 0) return;
    for (int i = 0; i < rows; ++i) {
        out[i] = dot_f64(M + static_cast<size_t>(i) * cols, v, cols);
    }
}

// out[m * n] = A[m * k] * B[k * n]
void mat_mul_f64(const double* A, const double* B, int m, int k, int n, double* out) {
    if (!A || !B || !out || m <= 0 || k <= 0 || n <= 0) return;
    const size_t total = static_cast<size_t>(m) * n;
    for (size_t i = 0; i < total; ++i) out[i] = 0.0;

    for (int i = 0; i < m; ++i) {
        const double* aRow = A + static_cast<size_t>(i) * k;
        double* cRow = out + static_cast<size_t>(i) * n;
        for (int p = 0; p < k; ++p) {
            const double a = aRow[p];
            if (a == 0.0) continue;
            const double* bRow = B + static_cast<size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                cRow[j] += a * bRow[j];
            }
        }
    }
}

// Batch Mahalanobis distance: out[t] = sqrt(max(0, D[t]^T * Sinv * D[t]))
void maha_dist_batch_f64(const double* D, const double* Sinv, int count, int dim, double* out) {
    if (!D || !Sinv || !out || count <= 0 || dim <= 0) return;
    for (int t = 0; t < count; ++t) {
        const double* row = D + static_cast<size_t>(t) * dim;
        double s = 0.0;
        for (int i = 0; i < dim; ++i) {
            double q = dot_f64(Sinv + static_cast<size_t>(i) * dim, row, dim);
            s += row[i] * q;
        }
        out[t] = s > 0.0 ? std::sqrt(s) : 0.0;
    }
}

// Optional: Gaussian elimination with partial pivoting (matches MATH_CORE.solveF64)
// Returns 1 on success, 0 if singular/invalid. Caller provides scratch buffer of n*(n+1) doubles.
int solve_f64(const double* M, const double* b, int n, double* out, double* scratch) {
    if (!M || !b || !out || !scratch || n <= 0) return 0;
    const int w = n + 1;
    for (int i = 0; i < n; ++i) {
        const double* mr = M + static_cast<size_t>(i) * n;
        double* ar = scratch + static_cast<size_t>(i) * w;
        for (int j = 0; j < n; ++j) ar[j] = mr[j];
        ar[n] = b[i];
    }
    for (int c = 0; c < n; ++c) {
        int p = c;
        double mx = std::fabs(scratch[static_cast<size_t>(c) * w + c]);
        for (int r = c + 1; r < n; ++r) {
            const double v = std::fabs(scratch[static_cast<size_t>(r) * w + c]);
            if (v > mx) { mx = v; p = r; }
        }
        if (!std::isfinite(mx) || mx < 1e-12) return 0;
        if (p != c) {
            double* co = scratch + static_cast<size_t>(c) * w;
            double* po = scratch + static_cast<size_t>(p) * w;
            for (int k = c; k <= n; ++k) {
                const double tmp = co[k];
                co[k] = po[k];
                po[k] = tmp;
            }
        }
        double* co = scratch + static_cast<size_t>(c) * w;
        const double piv = co[c];
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            double* ro = scratch + static_cast<size_t>(r) * w;
            const double f = ro[c] / piv;
            for (int k = c; k <= n; ++k) ro[k] -= f * co[k];
        }
    }
    for (int i = 0; i < n; ++i) {
        const double val = scratch[static_cast<size_t>(i) * w + n] /
                           scratch[static_cast<size_t>(i) * w + i];
        if (!std::isfinite(val)) return 0;
        out[i] = val;
    }
    return 1;
}

} // extern "C"

#ifdef ECON_NATIVE_TEST
#include <cstdio>
#include <vector>

static double lcg(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) / static_cast<double>(1ULL << 53) * 2.0 - 1.0;
}

int main() {
    uint64_t seed = 42;
    const int n = 8, count = 5;
    std::vector<double> A(n * n), B(n * n), C(n * n), v(n), mv(n);
    std::vector<double> Sinv(n * n), D(count * n), md(count);
    std::vector<double> x(n), scratch(n * (n + 1));

    for (auto& e : A) e = lcg(seed);
    for (auto& e : B) e = lcg(seed);
    for (auto& e : v) e = lcg(seed);
    for (int i = 0; i < n; ++i) A[i * n + i] += 4.0; // diagonally dominant
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            Sinv[i * n + j] = (i == j ? 2.0 : 0.1 / (1 + std::abs(i - j)));
    for (auto& e : D) e = lcg(seed);

    double dot = dot_f64(v.data(), v.data(), n);
    mat_vec_f64(A.data(), v.data(), n, n, mv.data());
    mat_mul_f64(A.data(), B.data(), n, n, n, C.data());
    maha_dist_batch_f64(D.data(), Sinv.data(), count, n, md.data());
    int ok = solve_f64(A.data(), v.data(), n, x.data(), scratch.data());

    // Print JSON so Node.js can verify exact agreement with MATH_CORE JS
    std::printf("{\"dot\":%.17g,\"mv\":[", dot);
    for (int i = 0; i < n; ++i) std::printf("%s%.17g", i ? "," : "", mv[i]);
    std::printf("],\"C_sum\":%.17g,\"md\":[", [&](){
        double s=0; for(double e:C) s+=e; return s;
    }());
    for (int i = 0; i < count; ++i) std::printf("%s%.17g", i ? "," : "", md[i]);
    std::printf("],\"solve_ok\":%d,\"x\":[", ok);
    for (int i = 0; i < n; ++i) std::printf("%s%.17g", i ? "," : "", x[i]);
    std::printf("]}\n");
    return 0;
}
#endif