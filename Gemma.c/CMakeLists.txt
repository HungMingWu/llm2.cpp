cmake_minimum_required(VERSION 3.28)
project(Gemma LANGUAGES C CXX)

add_subdirectory(stdexec)

set(GEMMA_MODULES
  hybrid_executor.cppm
  gemma_support.cppm
  ops/gemm_fpx.cppm
  ops/gemv_fpx.cppm
  ops/ops.cppm
  ops/layernorm.cppm
)

add_executable(Gemma)
target_sources(Gemma
PRIVATE
  gemma.cpp
  hybrid_executor.cpp
  stb_image.c
)
target_sources(Gemma PRIVATE FILE_SET modules TYPE CXX_MODULES FILES ${GEMMA_MODULES})
target_compile_features(Gemma PUBLIC cxx_std_26)
target_link_libraries(Gemma PRIVATE
  libbase
  stdexec
)
target_link_options(Gemma PRIVATE
  -static-libstdc++
  -static-libgcc
)

add_executable(hybrid_executor_test EXCLUDE_FROM_ALL hybrid_executor_test.cpp hybrid_executor.cpp)
target_sources(hybrid_executor_test PRIVATE FILE_SET modules TYPE CXX_MODULES FILES ${GEMMA_MODULES})
target_link_libraries(hybrid_executor_test PRIVATE libbase stdexec)
target_link_options(hybrid_executor_test PRIVATE -static-libstdc++ -static-libgcc)
