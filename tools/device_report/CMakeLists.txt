add_executable(device_report main.cpp)
target_compile_features(device_report PRIVATE cxx_std_26)
set_target_properties(device_report
  PROPERTIES
    CXX_MODULE_STD ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_link_libraries(device_report PRIVATE vkpp::gpu vkpp::vkpp Vulkan::cppm)
target_link_libraries(device_report PRIVATE $<$<PLATFORM_ID:Windows>:stdc++exp>)
vkpp_enable_warnings(device_report)