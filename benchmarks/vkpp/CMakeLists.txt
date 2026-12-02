add_executable(benchmark_vkpp main.cpp)
target_compile_features(benchmark_vkpp PRIVATE cxx_std_26)
set_target_properties(benchmark_vkpp
  PROPERTIES
    CXX_MODULE_STD ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(benchmark_vkpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common")
target_link_libraries(benchmark_vkpp PRIVATE vkpp::gpu vkpp::vkpp Vulkan::cppm)
target_link_libraries(benchmark_vkpp PRIVATE $<$<PLATFORM_ID:Windows>:stdc++exp>)
FetchContent_GetProperties(vkpp SOURCE_DIR benchmark_vulkan_pp_source_directory)
FetchContent_GetProperties(fiat SOURCE_DIR benchmark_fiat_source_directory)
set(benchmark_vulkan_pp_commit "unknown")
set(benchmark_fiat_commit "unknown")
if(benchmark_vulkan_pp_source_directory)
  execute_process(
    COMMAND git -C "${benchmark_vulkan_pp_source_directory}" rev-parse HEAD
    OUTPUT_VARIABLE benchmark_vulkan_pp_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(benchmark_fiat_source_directory)
  execute_process(
    COMMAND git -C "${benchmark_fiat_source_directory}" rev-parse HEAD
    OUTPUT_VARIABLE benchmark_fiat_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
target_compile_definitions(benchmark_vkpp
  PRIVATE
    VKPP_BENCHMARK_VULKAN_PP_COMMIT="${benchmark_vulkan_pp_commit}"
    VKPP_BENCHMARK_FIAT_COMMIT="${benchmark_fiat_commit}")
vkpp_enable_warnings(benchmark_vkpp)