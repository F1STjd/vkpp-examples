cmake_minimum_required(VERSION 4.0)

if(CMAKE_VERSION VERSION_LESS "4.3.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "d0edc3af-4c50-42ea-a356-e2862fe7a444")
elseif(CMAKE_VERSION VERSION_LESS "4.4.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")
elseif(CMAKE_VERSION VERSION_LESS "4.5.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "f35a9ac6-8463-4d38-8eec-5d6008153e7d")
endif()

project(vkpp_examples LANGUAGES CXX)

set(VKPP_TARGET_ARCHITECTURE "x86-64-v3" CACHE STRING "Target CPU architecture for -march in Release builds (empty for none)")
if(PROJECT_IS_TOP_LEVEL AND VKPP_TARGET_ARCHITECTURE)
  add_compile_options($<$<CONFIG:Release>:-march=${VKPP_TARGET_ARCHITECTURE}>)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(ProjectContracts)
include(FetchContent)
if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_VKPP AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../Vulkan-pp/CMakeLists.txt")
  set(FETCHCONTENT_SOURCE_DIR_VKPP "${CMAKE_CURRENT_SOURCE_DIR}/../Vulkan-pp" CACHE PATH "Local Vulkan-pp checkout (W1 workspace)")
endif()
FetchContent_Declare(vkpp
  GIT_REPOSITORY https://github.com/F1STjd/Vulkan-pp.git
  GIT_TAG        9a22ead0eee3d4fc924a7cb24a90e0271ccaa5da
  FIND_PACKAGE_ARGS CONFIG)
  set(VKPP_WITH_GPU ON CACHE BOOL "Build vkpp::gpu for the transform example")
FetchContent_MakeAvailable(vkpp)

if(NOT COMMAND vkpp_enable_warnings)
  include(ProjectWarnings)
endif()

find_package(Vulkan REQUIRED)
option(VKPP_EXAMPLES_BUILD_EXAMPLES "Build interactive SFML/ImGui showcase examples" ON)
if(VKPP_EXAMPLES_BUILD_EXAMPLES)
  if(NOT SLANGC_EXECUTABLE)
    message(FATAL_ERROR
      "slangc not found, required when VKPP_EXAMPLES_BUILD_EXAMPLES is ON. "
      "Install slangc or set VULKAN_SDK.")
  endif()

  find_package(SFML 3 REQUIRED COMPONENTS Window Graphics System)
  include(ImGui)
  include(SlangShaders)

  set(SHADER_SLANG_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/shaders/shader.slang)
  add_slang_shader_target(slang_shaders SOURCES ${SHADER_SLANG_SOURCES})

  set(TEXTURE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/textures")
  set(MODEL_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/models")

  add_subdirectory(examples/f1st)
  add_subdirectory(examples/transform)
  add_subdirectory(examples/reduce)
  add_subdirectory(examples/normalise)
  add_subdirectory(examples/square_total)
  add_subdirectory(examples/scan)
  add_subdirectory(examples/compact)
  add_subdirectory(examples/histogram)
  add_subdirectory(examples/partition)
  add_subdirectory(examples/radix_sort)
  add_subdirectory(examples/stencil)
  add_subdirectory(examples/contract)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_subdirectory(examples/particles)
  endif()
endif()

option(VKPP_EXAMPLES_BUILD_BENCHMARKS "Build vkpp benchmark harness and device report tool" OFF)
if(VKPP_EXAMPLES_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks/vkpp)
  add_subdirectory(benchmarks/vulkan_glsl)
  add_subdirectory(tools/device_report)
endif()
