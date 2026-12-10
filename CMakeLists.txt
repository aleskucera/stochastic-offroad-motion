cmake_minimum_required(VERSION 3.24)

project(stochastic_offroad_motion LANGUAGES CXX)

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

# Builds tests/test_<name>.cpp with the C++ compiler and registers it as the test <name>.
function(som_add_test name)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE som)
  add_test(NAME ${name} COMMAND test_${name})
endfunction()

som_add_test(heightmap)
som_add_test(wheel)
som_add_test(settle)

# CUDA is optional: the shared math and the tests above build with a C++ compiler alone.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=false")

  add_library(som_cuda src/settle/settle_kernel.cu)
  target_link_libraries(som_cuda PUBLIC som)

  # The file ends in .cu so that nvcc compiles it: it uses the GPU interface.
  add_executable(test_settle_cuda tests/test_settle_cuda.cu)
  target_link_libraries(test_settle_cuda PRIVATE som_cuda)
  add_test(NAME settle_cuda COMMAND test_settle_cuda)
endif()
