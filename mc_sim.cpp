#include "mc_sim.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace econ {
namespace {

struct BankStateView {
    double* __restrict__ D;
    double* __restrict__ R;
    double* __restrict__ S;
    double* __restrict__ E;
    double* __restrict__ L;
    double* __restrict__ bad;
    double* __restrict__ dead;
    double* __restrict__ risk;
    double* __restrict__ x_buf;
    const double* x_src;
    double* __restrict__ lent;
    int32_t nb;
    bool x_dirty = false;

    static BankStateView bind(double* scratch, const double* x_src, double* lent, int32_t nb) noexcept {
        return BankStateView{
            scratch + 0 * nb,
            scratch + 1 * nb,
            scratch + 2 * nb,
            scratch + 3 * nb,
            scratch + 4 * nb,
            scratch + 5 * nb,
            scratch + 6 * nb,
            scratch + 7 * nb,
            scratch + 8 * nb,
            x_src,
            lent,
            nb,
            false
        };
    }

    inline double car(int32_t i) const noexcept {
        const double denom = std::max(1.0, L[i] + 0.2 * lent[i] + 0.1 * S[i]);
        return E[i] / denom;
    }

    inline bool is_insolvent(int32_t i) const noexcept {
        return E[i] <= 0.0 || R[i] < 0.0 || car(i) < 0.02;
    }

    inline void ensure_x_copy() noexcept {
        if (!x_dirty) {
            std::memcpy(x_buf, x_src, static_cast<size_t>(nb * nb) * sizeof(double));
            x_dirty = true;
        }
    }
};

inline void apply_liquidity(BankStateView& st, int32_t i, double panic,
                            const BankParams& params) noexcept {
    double need = st.D[i] * 0.08 - st.R[i];
    if (need <= 0.0) return;

    if (panic < 0.4 && st.car(i) >= params.min_car) {
        for (int32_t j = 0; j < st.nb && need > 0.0; ++j) {
            if (j == i || st.dead[j] != 0.0) continue;
            const double avail = std::max(0.0, st.R[j] - st.D[j] * 0.1);
            if (avail <= 0.0) continue;
            const double q = std::min(need, avail);
            st.R[j] -= q;
            st.R[i] += q;
            st.ensure_x_copy();
            st.x_buf[j * st.nb + i] += q;
            st.lent[j] += q;
            need -= q;
        }
    }

    if (need > 0.0 && st.S[i] > 0.0) {
        const double cut = 0.04 + 0.2 * panic;
        const double sell = std::min(st.S[i], need / (1.0 - cut));
        st.S[i] -= sell;
        st.R[i] += sell * (1.0 - cut);
        st.E[i] -= sell * cut;
        need -= sell * (1.0 - cut);
        const double hair = cut * sell * (1.0 / 120000.0);
        for (int32_t j = 0; j < st.nb; ++j) {
            if (j == i || st.dead[j] != 0.0) continue;
            const double h = std::min(st.S[j], st.S[j] * hair);
            st.S[j] -= h;
            st.E[j] -= h;
        }
    }

    if (need > 0.0 && st.car(i) >= params.lolr_car) {
        st.R[i] += need;
        st.D[i] += need;
    }
}

inline void propagate_cascade(BankStateView& st, double& panic,
                              const BankParams& params,
                              int32_t* __restrict__ queue, int32_t qtail,
                              uint64_t& failed_mask, int32_t& fail_count) noexcept {
    if (qtail <= 0) return;

    double total = 0.0;
    for (int32_t i = 0; i < st.nb; ++i) total += std::max(0.0, st.D[i]);
    if (total < 1.0) total = 1.0;

    uint64_t queued_mask = 0;
    for (int32_t k = 0; k < qtail; ++k) queued_mask |= (1ULL << queue[k]);

    const double one_m_lgd = 1.0 - params.lgd;
    int32_t qhead = 0;
    while (qhead < qtail) {
        const int32_t f = queue[qhead++];
        queued_mask &= ~(1ULL << f);
        if (st.dead[f] != 0.0) continue;

        st.dead[f] = params.rebuild;
        const uint64_t fbit = 1ULL << f;
        if (!(failed_mask & fbit)) {
            failed_mask |= fbit;
            ++fail_count;
        }
        panic = std::min(1.0, panic + 0.25 + st.D[f] / total);

        st.ensure_x_copy();
        for (int32_t i = 0; i < st.nb; ++i) {
            if (st.dead[i] != 0.0) continue;
            const double l_if = st.x_buf[i * st.nb + f];
            const double o_fi = st.x_buf[f * st.nb + i];
            st.E[i] -= l_if * params.lgd;
            st.R[i] += l_if * one_m_lgd - o_fi;
            st.x_buf[i * st.nb + f] = 0.0;
            st.x_buf[f * st.nb + i] = 0.0;
            if (l_if != 0.0) {
                double s = 0.0;
                const double* row = st.x_buf + i * st.nb;
                for (int32_t j = 0; j < st.nb; ++j) s += row[j];
                st.lent[i] = s;
            }
        }
        st.lent[f] = 0.0;

        for (int32_t i = 0; i < st.nb; ++i) {
            if (st.dead[i] != 0.0) continue;
            const uint64_t ibit = 1ULL << i;
            if (queued_mask & ibit) continue;
            if (panic >= 0.5 && st.car(i) < params.min_car) {
                const double out_amt = st.D[i] * 0.15;
                st.D[i] -= out_amt;
                st.R[i] -= out_amt;
            }
            if (st.D[i] * 0.08 > st.R[i]) {
                apply_liquidity(st, i, panic, params);
            }
            if (st.is_insolvent(i)) {
                queue[qtail++] = i;
                queued_mask |= ibit;
            }
        }
    }
}

} // namespace

void simulate_banks(int32_t nb, int32_t n, uint32_t seed, double panic0,
                    const double* fields_soa, const double* interbank_x,
                    const BankParams& params, double* scratch, int32_t* out) noexcept {
    if (!out || nb <= 0 || nb > kMaxBanks || !fields_soa || !interbank_x || !scratch) return;
    std::fill(out, out + 2 + nb, 0);
    if (n <= 0) return;

    const double one_m_lgd = 1.0 - params.lgd;
    const double d_nb = static_cast<double>(nb);

    // Precompute initial interbank lent row sums once for all trials.
    double lent0[kMaxBanks];
    for (int32_t i = 0; i < nb; ++i) {
        double s = 0.0;
        const double* row = interbank_x + i * nb;
        for (int32_t j = 0; j < nb; ++j) s += row[j];
        lent0[i] = s;
    }

    const size_t f_bytes = static_cast<size_t>(8 * nb) * sizeof(double);
    const size_t nb_bytes = static_cast<size_t>(nb) * sizeof(double);

    Mulberry32 rng(seed);
    int32_t queue[kMaxBanks];
    double lent[kMaxBanks];

    for (int32_t r = 0; r < n; ++r) {
        BankStateView st = BankStateView::bind(scratch, interbank_x, lent, nb);
        std::memcpy(st.D, fields_soa, f_bytes);
        std::memcpy(st.lent, lent0, nb_bytes);

        uint64_t failed_mask = 0;
        double panic = panic0;
        int32_t fail_count = 0;

        for (int32_t m = 0; m < 12; ++m) {
            if (rng.next() < params.shock) {
                const int32_t idx = std::min(nb - 1, static_cast<int32_t>(rng.next() * d_nb));
                if (st.dead[idx] == 0.0) {
                    st.bad[idx] += st.L[idx] * (0.05 + rng.next() * 0.1);
                }
            }
            int32_t qtail = 0;
            for (int32_t i = 0; i < nb; ++i) {
                if (st.dead[i] != 0.0) continue;
                st.bad[i] += st.L[i] * 0.0015 * st.risk[i];
                const double off = st.bad[i] * 0.125;
                st.bad[i] -= off;
                st.L[i] -= off;
                st.E[i] -= off * params.lgd;
                st.R[i] += off * one_m_lgd;
                if (st.D[i] * 0.08 > st.R[i]) {
                    apply_liquidity(st, i, panic, params);
                }
                if (st.is_insolvent(i)) {
                    queue[qtail++] = i;
                }
            }
            if (qtail > 0) {
                propagate_cascade(st, panic, params, queue, qtail, failed_mask, fail_count);
            }
            panic *= 0.7;
        }

        if (fail_count > 0) {
            out[0] += 1;
            if (fail_count >= 3) out[1] += 1;
            uint64_t mask = failed_mask;
            while (mask) {
                const int32_t idx = std::countr_zero(mask);
                out[2 + idx] += 1;
                mask &= mask - 1;
            }
        }
    }
}

void simulate_food(int32_t n, uint32_t seed,
                   const FoodParams& params, double* out) noexcept {
    if (!out) return;
    out[0] = 0.0;
    out[1] = 0.0;
    if (n <= 0) return;

    const double clim0 = (std::isfinite(params.clim) && params.clim > 0.0) ? params.clim : 1.0;
    const double base = params.yield / std::max(0.5, clim0);

    Mulberry32 rng(seed);
    double short_sum = 0.0;
    double price_sum = 0.0;

    for (int32_t r = 0; r < n; ++r) {
        double stock = params.stock;
        double price = params.price;
        int32_t ban = static_cast<int32_t>(params.ban);
        int32_t bad = static_cast<int32_t>(params.bad);
        double cut = params.cut;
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
            const double target = 0.4 * (0.6 + 0.4 * params.fert) / y_clamped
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

} // namespace econ
