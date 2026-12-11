cmake_minimum_required(VERSION 3.18)
project(BlockVector LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(blockvector STATIC
    src/spmm_dispatch.cu
)
target_include_directories(blockvector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(blockvector PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
)
target_link_libraries(blockvector PUBLIC CUDA::cudart)

add_executable(bench_spmm
    benchmarks/bench_spmm.cu
)
target_link_libraries(bench_spmm PRIVATE
    blockvector
    CUDA::cublas
    CUDA::cusparse
)
target_compile_options(bench_spmm PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

add_executable(bench_motivation
    benchmarks/bench_motivation.cu
)
target_link_libraries(bench_motivation PRIVATE
    CUDA::cudart
)
target_compile_options(bench_motivation PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
