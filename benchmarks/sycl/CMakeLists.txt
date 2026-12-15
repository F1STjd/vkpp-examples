# Standalone CMake configuration for the AdaptiveCpp SYCL 2020 benchmark executable.
cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_BUILD_TYPE AND NOT DEFINED CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(vkpp_benchmark_sycl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ACPP_TARGETS AND NOT DEFINED ENV{ACPP_TARGETS})
  set(ACPP_TARGETS "generic" CACHE STRING "AdaptiveCpp targets")
endif()

find_package(AdaptiveCpp CONFIG REQUIRED)

set(benchmark_sycl_sources
  main.cpp
)

add_executable(benchmark_sycl ${benchmark_sycl_sources})
target_include_directories(benchmark_sycl PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common")
set_target_properties(benchmark_sycl PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# benchmark_statistics.hpp (shared, unchanged) still contains three C++23 size_t suffix literals;
# Clang 18 or newer accepts them in C++20 mode as an extension, so only the warning is silenced.
target_compile_options(benchmark_sycl PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-c++23-extensions>)

add_sycl_to_target(TARGET benchmark_sycl SOURCES ${benchmark_sycl_sources})
