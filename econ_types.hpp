#pragma once

#include <cstddef>
#include <cstdint>

namespace econ {

constexpr int32_t kMaxBanks = 64;
constexpr int32_t kMaxLyapDim = 64;

enum class Status : int32_t {
    Ok = 0,
    InvalidArg = -1,
    Singular = -2,
    NotConverged = -3,
};

struct Mulberry32 {
    uint32_t state;
    explicit constexpr Mulberry32(uint32_t seed) noexcept : state(seed) {}

    inline double next() noexcept {
        state = state + 0x6D2B79F5u;
        uint32_t t = (state ^ (state >> 15)) * (1u | state);
        t ^= t + (t ^ (t >> 7)) * (61u | t);
        return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
    }
};

struct BankParams {
    double shock = 0.025;
    double lgd = 0.7;
    double min_car = 0.08;
    double lolr_car = 0.05;
    double rebuild = 6.0;

    static constexpr BankParams from_raw(const double* p) noexcept {
        return BankParams{p[0], p[1], p[2], p[3], p[4]};
    }
};

struct FoodParams {
    double stock = 0.0;
    double price = 1.0;
    double ban = 0.0;
    double bad = 0.0;
    double cut = 0.0;
    double yield = 1.0;
    double clim = 1.0;
    double fert = 1.0;

    static constexpr FoodParams from_raw(const double* p) noexcept {
        return FoodParams{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
    }
};

} // namespace econ
