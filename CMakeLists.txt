cmake_minimum_required(VERSION 3.24)

project(stochastic_offroad_motion LANGUAGES CXX)

# Optimized unless the caller asks for something else (cmake -DCMAKE_BUILD_TYPE=Debug). Without
# a build type CMake would compile with no optimization at all.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug, Release, RelWithDebInfo or MinSizeRel" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The compiler must not merge a multiply and an add into one fused operation: that changes the
# last bits of a result, and the CPU and the GPU would then disagree for the same input.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffp-contract=off")

# `ctest --test-dir build` runs every test registered below; a test passes when it exits with 0.
enable_testing()

# The shared math: headers only, nothing to compile. Linking `som` gives a target the include
# path, so that `#include "settle/settle.cuh"` works.
add_library(som INTERFACE)
target_include_directories(som INTERFACE src)

# OpenMP is optional: with it, settle_batch_cpu uses every core; without it, one.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(som INTERFACE OpenMP::OpenMP_CXX)
endif()

# Builds tests/test_<name>.cpp with the C++ compiler and registers it as the test <name>.
function(som_add_test name)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE som)
  add_test(NAME ${name} COMMAND test_${name})
endfunction()

som_add_test(pose)
som_add_test(heightmap)
som_add_test(wheel)
som_add_test(settle)
som_add_test(settle_summary)
som_add_test(settle_check)
som_add_test(robots)

# The Settler: the object a caller uses. One source for both builds; see below.
add_library(som_settler src/settle/settler.cpp)
target_link_libraries(som_settler PUBLIC som)

add_executable(test_settler tests/test_settler.cpp)
target_link_libraries(test_settler PRIVATE som_settler)
add_test(NAME settler COMMAND test_settler)

# CUDA is optional: the shared math and the tests above build with a C++ compiler alone.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=false")

  add_library(som_cuda src/settle/settle_kernel.cu)
  target_link_libraries(som_cuda PUBLIC som)

  # nvcc compiles the settler and its test here, so that they can use the GPU interface
  set_source_files_properties(src/settle/settler.cpp tests/test_settler.cpp
                              PROPERTIES LANGUAGE CUDA)
  target_link_libraries(som_settler PUBLIC som_cuda)

  # The .cu files are compiled by nvcc, which needs the OpenMP flag separately: the tests and
  # the benchmark run settle_batch_cpu too.
  find_package(OpenMP COMPONENTS CUDA)
  if(OpenMP_CUDA_FOUND)
    target_link_libraries(som_cuda PUBLIC OpenMP::OpenMP_CUDA)
  endif()

  # A timing program, run by hand: ./build/bench_settle. It is built with full optimization
  # whatever the build type, because a timing of unoptimized code says nothing. It borrows the
  # robots and the terrain from the tests.
  add_executable(bench_settle bench/bench_settle.cu)
  target_link_libraries(bench_settle PRIVATE som_settler)
  target_include_directories(bench_settle PRIVATE tests)
  target_compile_options(bench_settle PRIVATE -O3)
endif()
