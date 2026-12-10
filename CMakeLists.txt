cmake_minimum_required(VERSION 3.24)

project(stochastic_offroad_motion LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The compiler must not merge a multiply and an add into one fused operation: that changes the
# last bits of a result, and the CPU and the GPU would then disagree for the same input.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffp-contract=off")

# CUDA is optional: the shared math and its tests build with a C++ compiler alone.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=false")
  add_library(som_cuda src/settle_kernel.cu)
  target_include_directories(som_cuda PUBLIC src)
endif()

add_executable(test_heightmap tests/test_heightmap.cpp)
target_include_directories(test_heightmap PRIVATE src)
add_executable(test_wheel tests/test_wheel.cpp)
target_include_directories(test_wheel PRIVATE src)
add_executable(test_settle tests/test_settle.cpp)
target_include_directories(test_settle PRIVATE src)

# `ctest --test-dir build` runs every test registered here; a test passes when it exits with 0.
enable_testing()
add_test(NAME heightmap COMMAND test_heightmap)
add_test(NAME wheel COMMAND test_wheel)
add_test(NAME settle COMMAND test_settle)
