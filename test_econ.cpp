#include "econ_abi.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

static bool is_close(double a, double b, double eps = 1e-12) {
    return std::fabs(a - b) <= eps * (1.0 + std::fmax(std::fabs(a), std::fabs(b)));
}

static bool arr_close(const std::vector<double>& a,
                      const std::vector<double>& b,
                      double eps = 1e-12) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!is_close(a[i], b[i], eps)) return false;
    }
    return true;
}

#define CHECK(cond, name)                                                   \
    do {                                                                    \
        if (cond) {                                                         \
            ++g_passed;                                                     \
        } else {                                                            \
            ++g_failed;                                                     \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", name, __LINE__);  \
        }                                                                   \
    } while (0)

int main() {
    // 1. dot_f64
    std::vector<double> a(20), b(20);
    double ref_dot = 0.0;
    for (int i = 0; i < 20; ++i) {
        a[i] = i + 1;
        b[i] = 20 - i;
        ref_dot += a[i] * b[i];
    }
    const double w_dot = dot_f64(a.data(), b.data(), 20);
    CHECK(is_close(w_dot, ref_dot), "dot_f64 20-elem");
    CHECK(dot_f64(a.data(), b.data(), 0) == 0.0, "dot_f64 zero len");
    CHECK(dot_f64(nullptr, b.data(), 5) == 0.0, "dot_f64 null guard");

    // 2. mat_vec_f64
    const int mvR = 4, mvC = 5;
    std::vector<double> M(mvR * mvC), v(mvC), ref_mv(mvR, 0.0), out_mv(mvR, 0.0);
    for (int i = 0; i < mvR * mvC; ++i) M[i] = i * 0.5 - 3.0;
    for (int j = 0; j < mvC; ++j) v[j] = j + 1.25;
    for (int i = 0; i < mvR; ++i)
        for (int j = 0; j < mvC; ++j)
            ref_mv[i] += M[i * mvC + j] * v[j];
    mat_vec_f64(M.data(), v.data(), mvR, mvC, out_mv.data());
    CHECK(arr_close(out_mv, ref_mv), "mat_vec_f64 4x5");

    // 3. mat_mul_f64
    const int mmM = 4, mmK = 5, mmN = 3;
    std::vector<double> A(mmM * mmK), B(mmK * mmN), ref_mm(mmM * mmN, 0.0), out_mm(mmM * mmN, 0.0);
    for (int i = 0; i < mmM * mmK; ++i) A[i] = i * 0.3 - 1.0;
    for (int i = 0; i < mmK * mmN; ++i) B[i] = i * 0.2 + 0.5;
    for (int i = 0; i < mmM; ++i)
        for (int p = 0; p < mmK; ++p)
            for (int j = 0; j < mmN; ++j)
                ref_mm[i * mmN + j] += A[i * mmK + p] * B[p * mmN + j];
    mat_mul_f64(A.data(), B.data(), mmM, mmK, mmN, out_mm.data());
    CHECK(arr_close(out_mm, ref_mm), "mat_mul_f64 4x5x3");

    // 4. maha_dist_batch_f64
    const int mdC = 3, mdD = 4;
    const std::vector<double> X = {
        1, -0.5, 0.2, 0.8,
        -0.4, 1.2, 0.3, -0.6,
        0.5, 0.1, -1.0, 0.4
    };
    const std::vector<double> Sinv = {
        2, 0.2, 0, 0,
        0.2, 1.5, 0.1, 0,
        0, 0.1, 1.8, 0.2,
        0, 0, 0.2, 1.4
    };
    std::vector<double> ref_md(mdC, 0.0), out_md(mdC, 0.0);
    for (int t = 0; t < mdC; ++t) {
        double s = 0.0;
        const int bo = t * mdD;
        for (int i = 0; i < mdD; ++i) {
            double q = 0.0;
            for (int j = 0; j < mdD; ++j) q += Sinv[i * mdD + j] * X[bo + j];
            s += X[bo + i] * q;
        }
        ref_md[t] = s > 0.0 ? std::sqrt(s) : 0.0;
    }
    maha_dist_batch_f64(X.data(), Sinv.data(), mdC, mdD, out_md.data());
    CHECK(arr_close(out_md, ref_md), "maha_dist_batch_f64 3x4");

    // 5. solve_f64
    const std::vector<double> sM = {2, 1, -1, -3, -1, 2, -2, 1, 2};
    const std::vector<double> sB = {8, -11, -3};
    std::vector<double> x(3, 0.0), tmp(3 * 4, 0.0);
    CHECK(solve_f64(sM.data(), sB.data(), 3, x.data(), tmp.data()) == 1, "solve_f64 ok");
    CHECK(arr_close(x, {2.0, 3.0, -1.0}), "solve_f64 values");
    const std::vector<double> sMs = {1, 2, 3, 2, 4, 6, 7, 8, 9};
    CHECK(solve_f64(sMs.data(), sB.data(), 3, x.data(), tmp.data()) == 0, "solve_f64 singular");

    // 6. lyap_f64
    const std::vector<double> lA = {
        0.5, 0.1, 0.0, 0.0,
        0.1, 0.4, 0.1, 0.0,
        0.0, 0.1, 0.3, 0.1,
        0.0, 0.0, 0.1, 0.2
    };
    std::vector<double> P(16, 0.0), lwork(48, 0.0);
    CHECK(lyap_f64(lA.data(), 4, 30, 1e-9, 1e7, P.data(), lwork.data()) == 1 && std::isfinite(P[0]), "lyap_f64 stable 4x4");
    const std::vector<double> lDiv = {2, 0, 0, 2};
    std::vector<double> P2(4, 0.0), lwork2(12, 0.0);
    CHECK(lyap_f64(lDiv.data(), 2, 30, 1e-9, 1e7, P2.data(), lwork2.data()) == 0, "lyap_f64 divergent 2x2");

    // 7. cov_matrix_f64
    const std::vector<double> rows = {1, 2, 2, 4, 3, 6};
    std::vector<double> S(4, 0.0), mu(2, 0.0);
    cov_matrix_f64(rows.data(), 3, 2, 0.2, 0.005, 1.0, 1, S.data(), mu.data());
    CHECK(is_close(S[0], 1.0 + 0.005 * 0.005) && is_close(S[1], S[2]), "cov_matrix_f64 shrink/sym");

    // 8. mc_bank_run (including non-zero interbank exposure matrix to exercise cascade + copy-on-write)
    const int nb = 5;
    std::vector<double> soa(8 * nb, 0.0), ibx(nb * nb, 0.0);
    const std::vector<double> bparams = {0.025, 0.7, 0.08, 0.05, 6.0};
    for (int i = 0; i < nb; ++i) {
        soa[0 * nb + i] = 100.0; // D
        soa[1 * nb + i] = 10.0;  // R
        soa[2 * nb + i] = 18.0;  // S
        soa[3 * nb + i] = 8.0 + (i == 0 ? -4.0 : 0.0); // E (stress bank 0)
        soa[4 * nb + i] = 90.0;  // L
        soa[5 * nb + i] = 4.0;   // bad
        soa[6 * nb + i] = 0.0;   // dead
        soa[7 * nb + i] = 2.0;   // risk
        ibx[i * nb + ((i + 1) % nb)] = 6.0;
    }
    std::vector<double> scratch(8 * nb + nb * nb, 0.0);
    std::vector<int32_t> bout(2 + nb, 0), bout_panic(2 + nb, 0);
    mc_bank_run(nb, 400, 12345u, 0.2, soa.data(), ibx.data(), bparams.data(), scratch.data(), bout.data());
    mc_bank_run(nb, 400, 12345u, 1.0, soa.data(), ibx.data(), bparams.data(), scratch.data(), bout_panic.data());
    CHECK(bout[0] >= 0 && bout[0] <= 400 && bout[1] <= bout[0], "mc_bank_run bounds");
    CHECK(bout_panic[0] >= bout[0], "mc_bank_run higher panic >= failures");

    // 9. mc_food_run
    const std::vector<double> fparams = {1.2, 1.05, 0.0, 0.0, 0.0, 0.95, 1.0, 1.1};
    double fout[2] = {0.0, 0.0};
    mc_food_run(400, 12345u, fparams.data(), fout);
    CHECK(fout[0] >= 0.0 && fout[0] <= 400.0 && std::isfinite(fout[1]), "mc_food_run bounds");

    std::printf("SNAP dot=%.17g\n", w_dot);
    std::printf("SNAP mv=%.17g,%.17g,%.17g,%.17g\n", out_mv[0], out_mv[1], out_mv[2], out_mv[3]);
    std::printf("SNAP mm=%.17g,%.17g\n", out_mm[0], out_mm[11]);
    std::printf("SNAP md=%.17g,%.17g,%.17g\n", out_md[0], out_md[1], out_md[2]);
    std::printf("SNAP solve=%.17g,%.17g,%.17g\n", x[0], x[1], x[2]);
    std::printf("SNAP lyap0=%.17g,%.17g\n", P[0], P[15]);
    std::printf("SNAP cov=%.17g,%.17g,%.17g\n", S[0], S[1], S[3]);
    std::printf("SNAP bank=%d,%d,%d,%d,%d,%d,%d\n", bout[0], bout[1], bout[2], bout[3], bout[4], bout[5], bout[6]);
    std::printf("SNAP bank_p=%d,%d\n", bout_panic[0], bout_panic[1]);
    std::printf("SNAP food=%.17g,%.17g\n", fout[0], fout[1]);
    std::printf("Passed: %d, Failed: %d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
