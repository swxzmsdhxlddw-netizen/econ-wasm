# econ_wasm (Refactored C++20 Numerical Kernel)

Refactored modular version of the V12.08.6 `Econ Math.cpp` kernel preserving the exact 9-function C ABI and bit-for-bit numerical equivalence.

## Structure
- `include/econ_abi.h` — single C ABI declaration for all 9 exported functions
- `include/econ_types.hpp` — `Status`, `Mulberry32`, `BankParams`, `FoodParams`
- `include/linalg.hpp`, `src/linalg.cpp` — `dot`, `mat_vec`, `mat_mul`, `maha_dist_batch`, `solve_linear`
- `include/control_stats.hpp`, `src/control_stats.cpp` — `lyapunov_discrete`, `covariance_matrix`
- `include/mc_sim.hpp`, `src/mc_sim.cpp` — `BankStateView`, `simulate_banks`, `simulate_food`
- `src/wasm_exports.cpp` — thin `extern "C"` ABI layer
- `tests/test_econ.cpp` — standalone native regression suite

## Key Fixes vs. Monolithic `Econ Math.cpp`
- Split 400+ line single file into 4 single-responsibility modules.
- Removed unused `x_ro` parameter from bank liquidity/cascade helpers.
- Added consistent null/size guards to `dot_f64`, `mat_vec_f64`, `mat_mul_f64`, `maha_dist_batch_f64`.
- Replaced GCC/Clang-only `__builtin_ctzll` with standard C++20 `std::countr_zero`.
- Clamped random bank index in `mc_bank_run` to `[0, nb - 1]`.
- Added CMake dual build (native ASan/UBSan tests + Emscripten WASM with `INITIAL_MEMORY=1048576` instead of 16 MB).

## Build
```bash
# Native regression test
cmake -B build-native -S .
cmake --build build-native
ctest --test-dir build-native --output-on-failure

# Emscripten WASM build (1 MB initial memory, SIMD enabled)
emcmake cmake -B build-wasm -S .
cmake --build build-wasm
```
