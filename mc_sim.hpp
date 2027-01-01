#pragma once

#include "econ_types.hpp"
#include <cstdint>

namespace econ {

void simulate_banks(int32_t nb, int32_t n, uint32_t seed, double panic0,
                    const double* fields_soa, const double* interbank_x,
                    const BankParams& params, double* scratch, int32_t* out) noexcept;

void simulate_food(int32_t n, uint32_t seed,
                   const FoodParams& params, double* out) noexcept;

} // namespace econ
