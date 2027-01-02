cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ECON_BUILD_TESTS "Build native unit tests" OFF)

add_library(econ_core STATIC
    linalg.cpp
    control_stats.cpp
    mc_sim.cpp
)

target_include_directories(econ_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(EMSCRIPTEN)
    target_compile_options(econ_core PRIVATE
        -O3
        -msimd128
        -fno-exceptions
        -fno-rtti
    )

    add_executable(econ_math
        wasm_exports.cpp
    )

    target_include_directories(econ_math PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )

    target_link_libraries(econ_math PRIVATE econ_core)

    target_compile_options(econ_math PRIVATE
        -O3
        -msimd128
        -fno-exceptions
        -fno-rtti
    )

    target_link_options(econ_math PRIVATE
        -O3
        -sSTANDALONE_WASM=1
        -sERROR_ON_UNDEFINED_SYMBOLS=1
        -sALLOW_MEMORY_GROWTH=1
        -sEXPORTED_FUNCTIONS=['_malloc','_free','_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run']
        --no-entry
    )
else()
    target_compile_options(econ_core PRIVATE -O3)

    if(ECON_BUILD_TESTS)
        add_executable(test_econ test_econ.cpp)
        target_link_libraries(test_econ PRIVATE econ_core)
    endif()
endif()
