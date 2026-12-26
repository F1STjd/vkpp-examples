add_executable(stencil main.cpp)
target_compile_features(stencil PRIVATE cxx_std_26)
set_target_properties(stencil
  PROPERTIES
    CXX_MODULE_STD ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_link_libraries(stencil PRIVATE vkpp::gpu vkpp::vkpp Vulkan::cppm)
target_link_libraries(stencil PRIVATE $<$<PLATFORM_ID:Windows>:stdc++exp>)
vkpp_enable_warnings(stencil)