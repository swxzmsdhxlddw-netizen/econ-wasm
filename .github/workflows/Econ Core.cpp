// econ_core.cpp — 空中大富翁 V12.08+ 统一零导入 WASM 内核（含闭环常驻计算）
// 兼容 js/80b-econ-wasm-bridge.js (v2.4.0) 全部 9 个导出接口：
//   基础内核: dot_f64, mat_vec_f64, mat_mul_f64, maha_dist_batch_f64, solve_f64
//   闭环内核: lyap_f64, cov_matrix_f64, mc_bank_run, mc_food_run

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define ECON_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define ECON_EXPORT
#endif

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

extern "C" {

// ---------- 1. 线性代数与马氏距离内核 ----------

ECON_EXPORT double dot_f64(const double* a, const double* b, int n) {
  if (!a || !b || n <= 0) return 0.0;
  int i = 0;
  double sum = 0.0;
#if defined(__wasm_simd128__)
  v128_t acc = wasm_f64x2_splat(0.0);
  for (; i + 1 < n; i += 2) {
    v128_t va = wasm_v128_load(&a[i]);
    v128_t vb = wasm_v128_load(&b[i]);
    acc = wasm_f64x2_add(acc, wasm_f64x2_mul(va, vb));
  }
  sum = wasm_f64x2_extract_lane(acc, 0) + wasm_f64x2_extract_lane(acc, 1);
#endif
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

ECON_EXPORT void mat_vec_f64(const double* M, const double* v, int rows, int cols, double* out) {
  if (!M || !v || !out || rows <= 0 || cols <= 0) return;
  for (int i = 0; i < rows; ++i) {
    out[i] = dot_f64(M + static_cast<size_t>(i) * cols, v, cols);
  }
}

ECON_EXPORT void mat_mul_f64(const double* A, const double* B, int m, int k, int n, double* out) {
  if (!A || !B || !out || m <= 0 || k <= 0 || n <= 0) return;
  std::memset(out, 0, static_cast<size_t>(m) * n * sizeof(double));
  for (int i = 0; i < m; ++i) {
    const double* aRow = A + static_cast<size_t>(i) * k;
    double* cRow = out + static_cast<size_t>(i) * n;
    for (int p = 0; p < k; ++p) {
      const double a = aRow[p];
      if (a == 0.0) continue;
      const double* bRow = B + static_cast<size_t>(p) * n;
      int j = 0;
#if defined(__wasm_simd128__)
      v128_t va = wasm_f64x2_splat(a);
      for (; j + 1 < n; j += 2) {
        v128_t vc = wasm_v128_load(&cRow[j]);
        v128_t vb = wasm_v128_load(&bRow[j]);
        wasm_v128_store(&cRow[j], wasm_f64x2_add(vc, wasm_f64x2_mul(va, vb)));
      }
#endif
      for (; j < n; ++j) cRow[j] += a * bRow[j];
    }
  }
}

ECON_EXPORT void maha_dist_batch_f64(const double* D, const double* Sinv, int count, int dim, double* out) {
  if (!D || !Sinv || !out || count <= 0 || dim <= 0) return;
  for (int t = 0; t < count; ++t) {
    const double* d = D + static_cast<size_t>(t) * dim;
    double s = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double q = dot_f64(Sinv + static_cast<size_t>(i) * dim, d, dim);
      s += d[i] * q;
    }
    out[t] = (s > 0.0) ? std::sqrt(s) : 0.0;
  }
}

// 高斯-约旦消元（部分主元），tmp 缓冲区至少需要 n * (n + 1) 个 double。
// 返回 1 成功，0 奇异或非法输入。
ECON_EXPORT int solve_f64(const double* M, const double* b, int n, double* out, double* tmp) {
  if (!M || !b || !out || !tmp || n <= 0) return 0;
  const int w = n + 1;
  for (int i = 0; i < n; ++i) {
    std::memcpy(tmp + static_cast<size_t>(i) * w, M + static_cast<size_t>(i) * n, static_cast<size_t>(n) * sizeof(double));
    tmp[static_cast<size_t>(i) * w + n] = b[i];
  }
  for (int c = 0; c < n; ++c) {
    int p = c;
    double mx = std::fabs(tmp[static_cast<size_t>(c) * w + c]);
    for (int r = c + 1; r < n; ++r) {
      const double v = std::fabs(tmp[static_cast<size_t>(r) * w + c]);
      if (v > mx) {
        mx = v;
        p = r;
      }
    }
    if (!std::isfinite(mx) || mx < 1e-12) return 0;
    if (p != c) {
      double* pRow = tmp + static_cast<size_t>(p) * w;
      double* cRow = tmp + static_cast<size_t>(c) * w;
      for (int k = c; k <= n; ++k) {
        const double t = cRow[k];
        cRow[k] = pRow[k];
        pRow[k] = t;
      }
    }
    double* cRow = tmp + static_cast<size_t>(c) * w;
    const double piv = cRow[c];
    for (int r = 0; r < n; ++r) {
      if (r == c) continue;
      double* rRow = tmp + static_cast<size_t>(r) * w;
      const double f = rRow[c] / piv;
      for (int k = c; k <= n; ++k) rRow[k] -= f * cRow[k];
    }
  }
  for (int i = 0; i < n; ++i) {
    const double val = tmp[static_cast<size_t>(i) * w + n] / tmp[static_cast<size_t>(i) * w + i];
    if (!std::isfinite(val)) return 0;
    out[i] = val;
  }
  return 1;
}

// ---------- 2. 闭环常驻内核：离散李雅普诺夫倍增求解 A^T P A - P = -I ----------
// scratch 至少需要 4 * n * n 个 double: [M, Mt, tmp, Q]
// 返回 1 收敛（结果写入 P_out），0 发散/超上限/非法输入
ECON_EXPORT int lyap_f64(
    const double* A, int n, int maxIter, double tol, double cap,
    double* P_out, double* scratch) {
  if (!A || !P_out || !scratch || n <= 0 || maxIter <= 0) return 0;
  const size_t n2 = static_cast<size_t>(n) * n;
  double* M = scratch;
  double* Mt = M + n2;
  double* tmp = Mt + n2;
  double* Q = tmp + n2;

  std::memcpy(M, A, n2 * sizeof(double));
  std::memset(P_out, 0, n2 * sizeof(double));
  for (int i = 0; i < n; ++i) P_out[static_cast<size_t>(i) * n + i] = 1.0;

  for (int iter = 0; iter < maxIter; ++iter) {
    // Mt = M^T
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        Mt[static_cast<size_t>(j) * n + i] = M[static_cast<size_t>(i) * n + j];
      }
    }
    // tmp = Mt * P_out, Q = tmp * M
    mat_mul_f64(Mt, P_out, n, n, n, tmp);
    mat_mul_f64(tmp, M, n, n, n, Q);
    for (size_t i = 0; i < n2; ++i) P_out[i] += Q[i];

    // M = M * M
    mat_mul_f64(M, M, n, n, n, tmp);
    std::memcpy(M, tmp, n2 * sizeof(double));

    double mSq = 0.0, pSq = 0.0;
    for (size_t i = 0; i < n2; ++i) {
      mSq += M[i] * M[i];
      pSq += P_out[i] * P_out[i];
    }
    const double mn = std::sqrt(mSq);
    const double pn = std::sqrt(pSq);
    if (!std::isfinite(mn) || !std::isfinite(pn) || pn > cap) return 0;
    if (mn < tol) return 1;
  }
  return 0;
}

// ---------- 3. 闭环常驻内核：收缩协方差矩阵 ----------
// rows: n 行 d 列（行主序），S_out: d * d，mu_scratch: 至少 d 个 double
ECON_EXPORT void cov_matrix_f64(
    const double* rows, int n, int d,
    double shrink, double floorVal, double scale, int ddof,
    double* S_out, double* mu_scratch) {
  if (!rows || !S_out || !mu_scratch || n <= 0 || d <= 0) return;
  const double den = (n - ddof > 1) ? static_cast<double>(n - ddof) : 1.0;
  for (int i = 0; i < d; ++i) mu_scratch[i] = 0.0;
  for (int t = 0; t < n; ++t) {
    const double* r = rows + static_cast<size_t>(t) * d;
    for (int i = 0; i < d; ++i) mu_scratch[i] += r[i];
  }
  for (int i = 0; i < d; ++i) mu_scratch[i] /= static_cast<double>(n);

  const double f2 = floorVal * floorVal;
  const double oneMinusShrink = 1.0 - shrink;
  for (int i = 0; i < d; ++i) {
    for (int j = i; j < d; ++j) {
      double s = 0.0;
      const double mi = mu_scratch[i];
      const double mj = mu_scratch[j];
      for (int t = 0; t < n; ++t) {
        const double* r = rows + static_cast<size_t>(t) * d;
        s += (r[i] - mi) * (r[j] - mj);
      }
      s /= den;
      const double val = scale * ((i == j) ? (s + f2) : (s * oneMinusShrink));
      S_out[static_cast<size_t>(i) * d + j] = val;
      S_out[static_cast<size_t>(j) * d + i] = val;
    }
  }
}

// ---------- 4. Mulberry32 PRNG（与 JS 版 mcRng 逐位一致） ----------

static inline double mc_rng(uint32_t& a) {
  a += 0x6D2B79F5u;
  uint32_t t = (a ^ (a >> 15)) * (1u | a);
  t ^= t + ((t ^ (t >> 7)) * (61u | t));
  return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
}

// ---------- 5. 银行体系压力测试蒙特卡洛（与 JS 版 mcBank 逐位一致） ----------

static inline double bk_lent(const double* X, int nb, int i) {
  double s = 0.0;
  const double* row = X + i * nb;
  for (int j = 0; j < nb; ++j) s += row[j];
  return s;
}

static inline double bk_car(const double* E, const double* L, const double* S, const double* X, int nb, int i) {
  double denom = L[i] + 0.2 * bk_lent(X, nb, i) + 0.1 * S[i];
  if (denom < 1.0) denom = 1.0;
  return E[i] / denom;
}

static void bk_liquidity(
    int nb, int i, double panic, double minCar, double lolrCar,
    double* D, double* R, double* S, double* E, double* L, const double* dead, double* X) {
  double need = D[i] * 0.08 - R[i];
  if (need <= 0.0) return;
  if (panic < 0.4 && bk_car(E, L, S, X, nb, i) >= minCar) {
    for (int j = 0; j < nb; ++j) {
      if (j == i || dead[j] != 0.0 || need <= 0.0) continue;
      double avail = R[j] - D[j] * 0.1;
      if (avail < 0.0) avail = 0.0;
      double q = (need < avail) ? need : avail;
      R[j] -= q;
      R[i] += q;
      X[j * nb + i] += q;
      need -= q;
    }
  }
  if (need > 0.0 && S[i] > 0.0) {
    double cut = 0.04 + 0.2 * panic;
    double want = need / (1.0 - cut);
    double sell = (S[i] < want) ? S[i] : want;
    S[i] -= sell;
    R[i] += sell * (1.0 - cut);
    E[i] -= sell * cut;
    need -= sell * (1.0 - cut);
    for (int j = 0; j < nb; ++j) {
      if (dead[j] == 0.0 && j != i) {
        double hRaw = S[j] * cut * sell / 120000.0;
        double h = (S[j] < hRaw) ? S[j] : hRaw;
        S[j] -= h;
        E[j] -= h;
      }
    }
  }
  if (need > 0.0 && bk_car(E, L, S, X, nb, i) >= lolrCar) {
    R[i] += need;
    D[i] += need;
  }
}

ECON_EXPORT void mc_bank_run(
    int nb, int n, int seed, double panic0,
    const double* f_in, const double* X_in, const double* params,
    double* scratch, int* out) {
  if (!f_in || !X_in || !params || !scratch || !out || nb <= 0 || nb > 64 || n <= 0) return;
  const double shock = params[0];
  const double lgd = params[1];
  const double minCar = params[2];
  const double lolrCar = params[3];
  const double rebuild = params[4];

  std::memset(out, 0, static_cast<size_t>(2 + nb) * sizeof(int));

  double* D = scratch;
  double* R = D + nb;
  double* S = R + nb;
  double* E = S + nb;
  double* L = E + nb;
  double* bad = L + nb;
  double* dead = bad + nb;
  double* risk = dead + nb;
  double* X = risk + nb;

  uint32_t rng = static_cast<uint32_t>(seed);
  const size_t fBytes = static_cast<size_t>(8 * nb) * sizeof(double);
  const size_t xBytes = static_cast<size_t>(nb * nb) * sizeof(double);

  for (int r = 0; r < n; ++r) {
    std::memcpy(scratch, f_in, fBytes);
    std::memcpy(X, X_in, xBytes);
    double panic = panic0;
    uint8_t failed[64] = {0};
    int fCount = 0;

    for (int m = 0; m < 12; ++m) {
      if (mc_rng(rng) < shock) {
        int idx = static_cast<int>(std::floor(mc_rng(rng) * nb));
        if (idx >= nb) idx = nb - 1;
        if (dead[idx] == 0.0) {
          bad[idx] += L[idx] * (0.05 + mc_rng(rng) * 0.1);
        }
      }

      int q[64];
      uint8_t inQ[64] = {0};
      int qHead = 0, qTail = 0;

      for (int i = 0; i < nb; ++i) {
        if (dead[i] != 0.0) continue;
        bad[i] += L[i] * 0.0015 * risk[i];
        double off = bad[i] / 8.0;
        bad[i] -= off;
        L[i] -= off;
        E[i] -= off * lgd;
        R[i] += off * (1.0 - lgd);
        bk_liquidity(nb, i, panic, minCar, lolrCar, D, R, S, E, L, dead, X);
        if (E[i] <= 0.0 || R[i] < 0.0 || bk_car(E, L, S, X, nb, i) < 0.02) {
          q[qTail++] = i;
          inQ[i] = 1;
        }
      }

      double total = 0.0;
      for (int i = 0; i < nb; ++i) total += (D[i] > 0.0) ? D[i] : 0.0;
      if (total < 1.0) total = 1.0;

      while (qHead < qTail) {
        int f = q[qHead++];
        inQ[f] = 0;
        if (dead[f] != 0.0) continue;
        dead[f] = rebuild;
        if (!failed[f]) {
          failed[f] = 1;
          ++fCount;
        }
        panic += 0.25 + D[f] / total;
        if (panic > 1.0) panic = 1.0;

        for (int i = 0; i < nb; ++i) {
          if (dead[i] != 0.0) continue;
          double lent = X[i * nb + f];
          double owed = X[f * nb + i];
          E[i] -= lent * lgd;
          R[i] += lent * (1.0 - lgd);
          R[i] -= owed;
          X[i * nb + f] = 0.0;
          X[f * nb + i] = 0.0;
        }
        for (int i = 0; i < nb; ++i) {
          if (dead[i] != 0.0 || inQ[i]) continue;
          if (panic >= 0.5 && bk_car(E, L, S, X, nb, i) < minCar) {
            double outDep = D[i] * 0.15;
            D[i] -= outDep;
            R[i] -= outDep;
          }
          bk_liquidity(nb, i, panic, minCar, lolrCar, D, R, S, E, L, dead, X);
          if (E[i] <= 0.0 || R[i] < 0.0 || bk_car(E, L, S, X, nb, i) < 0.02) {
            if (qTail < 64) {
              q[qTail++] = i;
              inQ[i] = 1;
            }
          }
        }
      }

      panic *= 0.7;
    }

    if (fCount > 0) {
      ++out[0];
      if (fCount >= 3) ++out[1];
      for (int i = 0; i < nb; ++i) {
        if (failed[i]) ++out[2 + i];
      }
    }
  }
}

// ---------- 6. 粮食安全蒙特卡洛（与 JS 版 mcFood 逐位一致） ----------

ECON_EXPORT void mc_food_run(int n, int seed, const double* params, double* out) {
  if (!params || !out || n <= 0) return;
  const double stock0 = params[0];
  const double price0 = params[1];
  const double ban0 = params[2];
  const double bad0 = params[3];
  const double cut0 = params[4];
  const double yield0 = params[5];
  const double clim0 = (std::isfinite(params[6]) && params[6] > 0.0) ? params[6] : 1.0;
  const double fert = params[7];
  const double base = yield0 / clim0;

  uint32_t rng = static_cast<uint32_t>(seed);
  double shortCount = 0.0;
  double priceSum = 0.0;

  for (int r = 0; r < n; ++r) {
    double stock = stock0;
    double p = price0;
    double ban = ban0;
    double bad = bad0;
    double cut = cut0;
    int hit = 0;

    for (int m = 0; m < 12; ++m) {
      if (bad == 0.0 && mc_rng(rng) < 0.01) {
        bad = 12.0;
        cut = 0.08 + mc_rng(rng) * 0.15;
      }
      if (ban == 0.0 && mc_rng(rng) < 0.008) {
        ban = 8.0 + std::floor(mc_rng(rng) * 7.0);
      }
      double y = base * (bad != 0.0 ? (1.0 - cut) : 1.0);
      double home = 0.4 * y;
      double buyCap = 0.75 * (ban != 0.0 ? 0.6 : 1.0);
      double buyNeed = (1.0 - home > 0.0 ? 1.0 - home : 0.0) + (1.5 - stock > 0.0 ? (1.5 - stock) * 0.1 : 0.0);
      double buy = (buyCap < buyNeed) ? buyCap : buyNeed;
      stock += home + buy - 1.0;
      double gap = (-stock > 0.0) ? -stock : 0.0;
      if (gap != 0.0) hit = 1;
      if (stock < 0.0) stock = 0.0;
      if (stock > 3.0) stock = 3.0;

      double yClamp = y;
      if (yClamp < 0.5) yClamp = 0.5;
      if (yClamp > 1.3) yClamp = 1.3;
      double target = 0.4 * (0.6 + 0.4 * fert) / yClamp + 0.6 * (ban != 0.0 ? 1.45 : 1.0) + 3.0 * gap;
      p = p + 0.2 * (target - p);
      if (p < 0.6) p = 0.6;
      if (p > 3.0) p = 3.0;

      if (ban != 0.0) ban -= 1.0;
      if (bad != 0.0) bad -= 1.0;
    }
    shortCount += static_cast<double>(hit);
    priceSum += p;
  }
  out[0] = shortCount;
  out[1] = priceSum;
}

}  // extern "C"