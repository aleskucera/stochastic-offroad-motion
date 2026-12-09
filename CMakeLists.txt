cmake_minimum_required(VERSION 3.24)

project(stochastic_offroad_motion LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=false")

add_executable(test_heightmap tests/test_heightmap.cu)
target_include_directories(test_heightmap PRIVATE src)
add_executable(test_wheel tests/test_wheel.cu)
target_include_directories(test_wheel PRIVATE src)
add_executable(test_settle tests/test_settle.cu)
target_include_directories(test_settle PRIVATE src)

# `ctest --test-dir build` runs every test registered here; a test passes when it exits with 0.
enable_testing()
add_test(NAME heightmap COMMAND test_heightmap)
add_test(NAME wheel COMMAND test_wheel)
add_test(NAME settle COMMAND test_settle)
