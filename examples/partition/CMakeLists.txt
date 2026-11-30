add_executable(partition main.cpp)
target_compile_features(partition PRIVATE cxx_std_26)
set_target_properties(partition
  PROPERTIES
    CXX_MODULE_STD ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_link_libraries(partition PRIVATE vkpp::gpu vkpp::vkpp Vulkan::cppm)
target_link_libraries(partition PRIVATE $<$<PLATFORM_ID:Windows>:stdc++exp>)
vkpp_enable_warnings(partition)