cmake_minimum_required(VERSION 3.16)
project(econ_math LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 自动收集 src/ 下除 wasm_exports.cpp 外的所有核心实现文件
file(GLOB ECON_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
)
list(FILTER ECON_CORE_SOURCES EXCLUDE REGEX "wasm_exports\\.cpp$")

# 核心数值与蒙特卡洛库
add_library(econ_core STATIC ${ECON_CORE_SOURCES})

target_include_directories(econ_core PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src"
)

target_compile_options(econ_core PRIVATE
    -O3
    -Wall
    -Wextra
)

if(EMSCRIPTEN)
    # 关键：econ_core 必须显式加 -msimd128，否则 mat_mul_f64 等热点会退化为标量
    target_compile_options(econ_core PRIVATE -msimd128)
endif()

# WASM 导出目标
if(EMSCRIPTEN)
    add_executable(econ_math
        "${CMAKE_SOURCE_DIR}/src/wasm_exports.cpp"
    )

    target_link_libraries(econ_math PRIVATE econ_core)

    target_compile_options(econ_math PRIVATE
        -O3
        -msimd128
        -Wall
        -Wextra
    )

    set_target_properties(econ_math PROPERTIES
        SUFFIX ".wasm"
        OUTPUT_NAME "econ_math"
    )

    target_link_options(econ_math PRIVATE
        "-O3"
        "-msimd128"
        "--no-entry"
        "-sALLOW_MEMORY_GROWTH=1"
        "-sINITIAL_MEMORY=16777216"
        "-sSTACK_SIZE=1048576"
        "-sENVIRONMENT=web,worker,node"
        "-sEXPORTED_FUNCTIONS=['_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run','_malloc','_free']"
    )
endif()
