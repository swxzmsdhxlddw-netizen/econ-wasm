cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 核心静态库（全部使用仓库根目录平铺路径）
add_library(econ_core STATIC
    econ_core.cpp
    linalg.cpp
    control_stats.cpp
    mc_sim.cpp
    mpc_solve.cpp
)

target_include_directories(econ_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(EMSCRIPTEN)
    # 必须加在 econ_core 上，否则矩阵/统计核心会退回标量实现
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
        -msimd128
        --no-entry
        -sSTANDALONE_WASM=1
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=16777216
        "-sEXPORTED_FUNCTIONS=['_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run','_mpc_solve_f64','_malloc','_free']"
    )

    set_target_properties(econ_math PROPERTIES
        SUFFIX ".wasm"
    )
else()
    # 本地非 Emscripten 测试可执行文件（如 test_econ.cpp）
    add_executable(test_econ
        test_econ.cpp
    )
    target_link_libraries(test_econ PRIVATE econ_core)
endif()
