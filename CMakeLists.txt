cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(econ_core STATIC
    src/econ_core.cpp
)
target_include_directories(econ_core PUBLIC include)

add_executable(econ_math
    src/wasm_exports.cpp
)
target_link_libraries(econ_math PRIVATE econ_core)

if(EMSCRIPTEN)
    target_compile_options(econ_core PRIVATE -O3 -msimd128)
    target_compile_options(econ_math PRIVATE -O3 -msimd128)

    target_link_options(econ_math PRIVATE
        -O3
        -msimd128
        --no-entry
        -sWASM=1
        -sALLOW_MEMORY_GROWTH=1
        -sMODULARIZE=0
        -sEXPORT_ES6=0
        -sSTACK_SIZE=1048576
        -sINITIAL_MEMORY=16777216
        "-sEXPORTED_FUNCTIONS=['_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run','_mpc_solve_f64','_malloc','_free']"
    )
endif()
