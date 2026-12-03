cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # Default to sm_61 (GTX 1060 dev) and sm_89 (RTX 4500 Ada thesis); override with "native" or "89".
  # Needs CUDA 12.9 or older for 61; nvcc 12.9 accepts only MSVC 193x (VS 2022) as host compiler on Windows.
  set(CMAKE_CUDA_ARCHITECTURES "61;89" CACHE STRING "CUDA target architectures")
endif()

project(vkpp_benchmark_cuda LANGUAGES CUDA CXX)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
  if("61" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR
      "CUDA ${CMAKE_CUDA_COMPILER_VERSION} removed support for Pascal (sm_61). "
      "Pass -DCMAKE_CUDA_ARCHITECTURES=89 (or native) when configuring.")
  endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(benchmark_cuda
  main.cu
  kernels.cu
  libraries.cu
)

set_target_properties(benchmark_cuda
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_include_directories(benchmark_cuda
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../common"
)

target_link_libraries(benchmark_cuda
  PRIVATE
    CUDA::cudart
)

target_compile_options(benchmark_cuda
  PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Release>>>:-lineinfo>
)
