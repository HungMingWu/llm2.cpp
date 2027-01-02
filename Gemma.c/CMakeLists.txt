cmake_minimum_required(VERSION 3.28)
project(Gemma LANGUAGES C CXX)

add_subdirectory(stdexec)

set(GEMMA_MODULES
  backend/cpu/cpu_backend.cppm
  hybrid_executor.cppm
  gemma_support.cppm
  ops/gemm_fpx.cppm
  ops/gemv_fpx.cppm
  ops/ops.cppm
  ops/layernorm.cppm
)

option(GEMMA_ENABLE_CUDA "Enable CUDA FP32 GEMM" OFF)
if(GEMMA_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  list(APPEND GEMMA_MODULES backend/cuda/cuda_backend.cppm)
endif()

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

foreach(target Gemma hybrid_executor_test)
  target_sources(${target} PRIVATE backend/cpu/cpu_backend.cpp)
  if(GEMMA_ENABLE_CUDA)
    target_sources(${target} PRIVATE backend/cuda/cuda_backend.cpp backend/cuda/gemm_fpx.cpp)
    target_compile_definitions(${target} PRIVATE GEMMA_ENABLE_CUDA=1)
    target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cublas)
  endif()
endforeach()
