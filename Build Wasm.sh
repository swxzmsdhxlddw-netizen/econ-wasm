#!/usr/bin/env bash
set -euo pipefail

# Build zero-import standalone WebAssembly module for ECON_WASM / MATH_CORE.
# Requirement: Emscripten SDK installed and activated (`source emsdk_env.sh`).
# Note: Your existing 80b-econ-wasm-bridge.js also expects `mc_bank_run` and
#       `mc_food_run` exports; add those functions or pass them via another C++ unit
#       before replacing ./econ_core.wasm.

OUT="${1:-econ_math.wasm}"

em++ -O3 -std=c++17 -msimd128 \
  econ_math.cpp \
  -sSTANDALONE_WASM=1 \
  -sEXPORTED_FUNCTIONS='["_malloc","_free","_dot_f64","_mat_vec_f64","_mat_mul_f64","_maha_dist_batch_f64","_solve_f64"]' \
  --no-entry \
  -Wl,--no-entry \
  -Wl,--strip-all \
  -o "$OUT"

echo "Built $OUT ($(wc -c < "$OUT") bytes)"

# Generate base64 string for single-file HTML embedding:
base64 -w 0 "$OUT" > "${OUT}.b64" 2>/dev/null || base64 < "$OUT" | tr -d '\n' > "${OUT}.b64"
echo "Base64 saved to ${OUT}.b64 ($(wc -c < "${OUT}.b64") chars)"