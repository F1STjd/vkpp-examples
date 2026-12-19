add_executable(radix_sort main.cpp)
target_compile_features(radix_sort PRIVATE cxx_std_26)
set_target_properties(radix_sort
  PROPERTIES
    CXX_MODULE_STD ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_link_libraries(radix_sort PRIVATE vkpp::gpu vkpp::vkpp Vulkan::cppm)
target_link_libraries(radix_sort PRIVATE $<$<PLATFORM_ID:Windows>:stdc++exp>)
vkpp_enable_warnings(radix_sort)