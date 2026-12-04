# Standalone build dependencies:
# Packages: Vulkan (and VulkanHeaders if Vulkan::Headers target is not defined)
# Tools: glslangValidator, spirv-opt

find_program(GLSLANG_VALIDATOR_EXECUTABLE NAMES glslangValidator REQUIRED)
find_program(SPIRV_OPT_EXECUTABLE NAMES spirv-opt REQUIRED)

set(vulkan_glsl_shader_sources
  copy.comp
  multiply.comp
  reduce_sum.comp
  scan_upsweep.comp
  scan_downsweep.comp
  histogram.comp
  predicate.comp
  scatter.comp
  reduce_sum_float.comp
  divide_scalar.comp
)

set(vulkan_glsl_shader_binary_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${vulkan_glsl_shader_binary_directory}")

set(vulkan_glsl_shader_outputs "")
foreach(shader_source IN LISTS vulkan_glsl_shader_sources)
  get_filename_component(shader_stem "${shader_source}" NAME_WE)
  set(source_file "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader_source}")
  set(raw_spv_file "${vulkan_glsl_shader_binary_directory}/${shader_stem}.raw.spv")
  set(opt_spv_file "${vulkan_glsl_shader_binary_directory}/${shader_stem}.spv")

  add_custom_command(
    OUTPUT "${opt_spv_file}"
    COMMAND "${GLSLANG_VALIDATOR_EXECUTABLE}" -V --target-env vulkan1.4 "${source_file}" -o "${raw_spv_file}"
    COMMAND "${SPIRV_OPT_EXECUTABLE}" -O "${raw_spv_file}" -o "${opt_spv_file}"
    COMMAND "${CMAKE_COMMAND}" -E remove -f "${raw_spv_file}"
    DEPENDS "${source_file}"
    COMMENT "Compiling GLSL shader ${shader_source} to optimized SPIR-V"
    VERBATIM
  )
  list(APPEND vulkan_glsl_shader_outputs "${opt_spv_file}")
endforeach()

add_custom_target(vulkan_glsl_shaders DEPENDS ${vulkan_glsl_shader_outputs})

add_executable(benchmark_vulkan_glsl main.cpp)
add_dependencies(benchmark_vulkan_glsl vulkan_glsl_shaders)

target_compile_features(benchmark_vulkan_glsl PRIVATE cxx_std_26)
set_target_properties(benchmark_vulkan_glsl
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_include_directories(benchmark_vulkan_glsl
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../common"
)

target_link_libraries(benchmark_vulkan_glsl PRIVATE $<$<PLATFORM_ID:Windows>:stdc++exp>)

target_compile_definitions(benchmark_vulkan_glsl
  PRIVATE
    VULKAN_HPP_NO_CONSTRUCTORS
    VULKAN_HPP_NO_UNION_CONSTRUCTORS
    VKPP_BENCHMARK_SHADER_DIRECTORY="${vulkan_glsl_shader_binary_directory}"
)

target_link_libraries(benchmark_vulkan_glsl PRIVATE Vulkan::Vulkan)
if(TARGET Vulkan::Headers)
  target_link_libraries(benchmark_vulkan_glsl PRIVATE Vulkan::Headers)
endif()

if(COMMAND vkpp_enable_warnings)
  vkpp_enable_warnings(benchmark_vulkan_glsl)
endif()
