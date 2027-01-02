cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(econ_core STATIC
    src/linalg.cpp
    src/control_stats.cpp
    src/mc_sim.cpp
)

target_include_directories(econ_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(econ_core PRIVATE -O3 -fno-exceptions -fno-rtti)

if(EMSCRIPTEN)
    target_compile_options(econ_core PRIVATE -msimd128)

    add_executable(econ_math
        src/wasm_exports.cpp
    )

    target_link_libraries(econ_math PRIVATE econ_core)
    target_compile_options(econ_math PRIVATE -O3 -msimd128 -fno-exceptions -fno-rtti)

    set_target_properties(econ_math PROPERTIES
        SUFFIX ".wasm"
    )

    target_link_options(econ_math PRIVATE
        "SHELL:--no-entry"
        "SHELL:-O3"
        "SHELL:-msimd128"
        "SHELL:-s STANDALONE_WASM=1"
        "SHELL:-s ALLOW_MEMORY_GROWTH=1"
        "SHELL:-s INITIAL_MEMORY=16777216"
        "SHELL:-s STACK_SIZE=65536"
        "SHELL:-s EXPORTED_FUNCTIONS=['_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run','_malloc','_free']"
    )
endif()
