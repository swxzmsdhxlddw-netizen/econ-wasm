cmake_minimum_required(VERSION 3.16)
project(econ_wasm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 根目录下真正要参与编译的源文件（不含 wasm_exports.cpp 和 test_econ.cpp）
set(ECON_SOURCES
  ${CMAKE_SOURCE_DIR}/control_stats.cpp
  ${CMAKE_SOURCE_DIR}/econ_core.cpp
  ${CMAKE_SOURCE_DIR}/econ_math.cpp
  ${CMAKE_SOURCE_DIR}/linalg.cpp
  ${CMAKE_SOURCE_DIR}/mc_sim.cpp
)

add_library(econ_core STATIC ${ECON_SOURCES})
target_include_directories(econ_core PUBLIC "${CMAKE_SOURCE_DIR}")
target_compile_options(econ_core PRIVATE -O3 -Wall -Wextra -Wpedantic)

if(EMSCRIPTEN)
  target_compile_options(econ_core PRIVATE -msimd128)
  add_executable(econ_math ${CMAKE_SOURCE_DIR}/wasm_exports.cpp)
  target_link_libraries(econ_math PRIVATE econ_core)
  target_compile_options(econ_math PRIVATE -msimd128)
  target_link_options(econ_math PRIVATE
    -msimd128
    -sSTANDALONE_WASM=1
    --no-entry
    -sINITIAL_MEMORY=1048576
    -sALLOW_MEMORY_GROWTH=1
    -sMAXIMUM_MEMORY=67108864
    -sSTACK_SIZE=65536
    "-sEXPORTED_FUNCTIONS=['_malloc','_free','_econ_abi_version','_dot_f64','_mat_vec_f64','_mat_mul_f64','_maha_dist_batch_f64','_solve_f64','_lyap_f64','_cov_matrix_f64','_mc_bank_run','_mc_food_run']"
  )
  set_target_properties(econ_math PROPERTIES SUFFIX ".wasm")
else()
  option(ENABLE_SANITIZERS "Enable ASan and UBSan for tests" ON)
  enable_testing()
  add_executable(test_econ ${CMAKE_SOURCE_DIR}/test_econ.cpp)
  target_link_libraries(test_econ PRIVATE econ_core)
  if(ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(test_econ PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(test_econ PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME econ_regression COMMAND test_econ)
endif()
