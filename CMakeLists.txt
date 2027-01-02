cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES C CXX)

# 强制使用标准 C++20（关闭 GNU 扩展）
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 核心纯数值库（与 WASM 导出层解耦，便于原生单测复用）
add_library(econ_core STATIC
    src/econ_core.cpp
)

target_include_directories(econ_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(econ_core PUBLIC cxx_std_20)

if(EMSCRIPTEN)
    target_compile_options(econ_core PRIVATE
        -O3
        -msimd128
        -fno-exceptions
        -fno-rtti
        -Wall
        -Wextra
    )

    add_executable(econ_math
        src/wasm_exports.cpp
    )

    target_compile_features(econ_math PRIVATE cxx_std_20)

    target_link_libraries(econ_math PRIVATE econ_core)

    target_compile_options(econ_math PRIVATE
        -O3
        -msimd128
        -fno-exceptions
        -fno-rtti
        -Wall
        -Wextra
    )

    set_target_properties(econ_math PROPERTIES
        SUFFIX ".wasm"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    target_link_options(econ_math PRIVATE
        -O3
        -msimd128
        --no-entry
        -sSTANDALONE_WASM=1
        -sALLOW_MEMORY_GROWTH=1
        -sERROR_ON_UNDEFINED_SYMBOLS=1
        -sINITIAL_MEMORY=16777216
        -sSTACK_SIZE=1048576
        "-sEXPORTED_FUNCTIONS=['_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run','_malloc','_free']"
    )
endif()
