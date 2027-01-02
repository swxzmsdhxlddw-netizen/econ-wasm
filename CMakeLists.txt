cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 核心数值库
add_library(econ_core STATIC
    src/econ_core.cpp
)

target_include_directories(econ_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(EMSCRIPTEN)
    target_compile_options(econ_core PRIVATE
        -O3
        -msimd128
        -fno-exceptions
        -fno-rtti
    )

    add_executable(econ_math
        src/wasm_exports.cpp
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
        -msimd128
        --no-entry
        -sSTANDALONE_WASM=1
        -sFILESYSTEM=0
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=16777216
        -sEXPORTED_FUNCTIONS=['_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run','_malloc','_free']
    )

    set_target_properties(econ_math PROPERTIES
        OUTPUT_NAME "econ_math"
        SUFFIX ".wasm"
    )
else()
    target_compile_options(econ_core PRIVATE -O3)
endif()
