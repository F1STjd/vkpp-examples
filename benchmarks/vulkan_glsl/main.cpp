#include <vulkan/vulkan_raii.hpp>

#include "../common/benchmark_statistics.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace
{

constexpr std::string_view technique_name {"vulkan_glsl"};
constexpr std::string_view level_name {"kernel"};
constexpr std::string_view default_configuration {"default"};

constexpr std::uint32_t default_workgroup_size {256U};
constexpr std::uint32_t partial_group_limit {1'024U};
constexpr vk::DeviceSize partial_scratch_bytes {8ULL + 4ULL * partial_group_limit};

struct benchmark_error
{
  std::string message {};
};

struct queried_device_identity
{
  std::string device_name {};
  std::string driver_version {};
  std::string vulkan_api_version {};
  float       timestamp_period_nanoseconds {};
};

struct point_timing_result
{
  vkpp::benchmarks::sample_summary                kernel_summary {};
  std::optional<vkpp::benchmarks::sample_summary> host_summary {};
  std::optional<double>                           pipeline_creation_nanoseconds {};
  std::uint64_t                                   workspace_bytes {};
};

struct device_buffer
{
  vk::raii::Buffer       buffer {nullptr};
  vk::raii::DeviceMemory memory {nullptr};
  vk::DeviceSize         size_bytes {};
};

struct compute_pipeline_bundle
{
  vk::raii::ShaderModule        shader_module {nullptr};
  vk::raii::DescriptorSetLayout descriptor_set_layout {nullptr};
  vk::raii::PipelineLayout      pipeline_layout {nullptr};
  vk::raii::Pipeline            pipeline {nullptr};
};

class vulkan_context
{
public:
  static
  auto
  create(bool enable_validation) -> std::expected<vulkan_context, benchmark_error>
  {
    try
    {
      vulkan_context context {};
      context.validation_enabled_ = enable_validation;

      vk::ApplicationInfo application_info {};
      application_info.pApplicationName   = "benchmark_vulkan_glsl";
      application_info.applicationVersion = vk::makeApiVersion(0, 1, 0, 0);
      application_info.pEngineName        = "none";
      application_info.engineVersion      = vk::makeApiVersion(0, 1, 0, 0);
      application_info.apiVersion         = vk::ApiVersion14;

      std::vector<const char*> enabled_layers {};
      std::vector<const char*> enabled_extensions {};
      if (enable_validation)
      {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
        enabled_extensions.push_back(vk::EXTDebugUtilsExtensionName);
      }

      vk::InstanceCreateInfo instance_create_info {};
      instance_create_info.pApplicationInfo        = &application_info;
      instance_create_info.enabledLayerCount       = static_cast<std::uint32_t>(enabled_layers.size());
      instance_create_info.ppEnabledLayerNames     = enabled_layers.data();
      instance_create_info.enabledExtensionCount   = static_cast<std::uint32_t>(enabled_extensions.size());
      instance_create_info.ppEnabledExtensionNames = enabled_extensions.data();

      context.instance_ = vk::raii::Instance {context.raii_context_, instance_create_info};

      if (enable_validation)
      {
        vk::DebugUtilsMessengerCreateInfoEXT messenger_info {};
        messenger_info.messageSeverity =
          vk::DebugUtilsMessageSeverityFlagBitsEXT::eError |
          vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning;
        messenger_info.messageType =
          vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
          vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
          vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance;
        messenger_info.pfnUserCallback = &vulkan_context::debug_callback;
        messenger_info.pUserData       = &context.validation_error_count_;
        context.debug_messenger_       = vk::raii::DebugUtilsMessengerEXT {context.instance_, messenger_info};
      }

      const auto physical_devices = context.instance_.enumeratePhysicalDevices();
      if (physical_devices.empty())
      {
        return std::unexpected {benchmark_error {"No Vulkan physical devices available"}};
      }

      const auto discrete_iterator = std::ranges::find_if(
        physical_devices,
        [](const vk::raii::PhysicalDevice& candidate) -> bool {
          return candidate.getProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
        });
      context.physical_device_ =
        (discrete_iterator != physical_devices.end()) ? *discrete_iterator : physical_devices.front();

      const auto queue_families = context.physical_device_.getQueueFamilyProperties();
      const auto queue_family_indices = std::views::indices(queue_families.size());
      const auto compute_queue_iterator = std::ranges::find_if(
        queue_family_indices,
        [ & ](std::size_t index) -> bool {
          return static_cast<bool>(queue_families[ index ].queueFlags & vk::QueueFlagBits::eCompute) &&
                 queue_families[ index ].timestampValidBits > 0U;
        });
      if (compute_queue_iterator == std::ranges::end(queue_family_indices))
      {
        return std::unexpected {benchmark_error {"No compute queue family with timestamp support found"}};
      }
      context.compute_queue_family_index_ = static_cast<std::uint32_t>(*compute_queue_iterator);

      const float queue_priority {1.0F};
      vk::DeviceQueueCreateInfo queue_create_info {};
      queue_create_info.queueFamilyIndex = context.compute_queue_family_index_;
      queue_create_info.queueCount       = 1U;
      queue_create_info.pQueuePriorities = &queue_priority;

      const auto available_features = context.physical_device_.getFeatures2<
        vk::PhysicalDeviceFeatures2,
        vk::PhysicalDeviceVulkan12Features
      >();
      const auto& available_vulkan_12_features =
        available_features.get<vk::PhysicalDeviceVulkan12Features>();
      if (
        available_vulkan_12_features.vulkanMemoryModel != vk::True ||
        available_vulkan_12_features.vulkanMemoryModelDeviceScope != vk::True)
      {
        return std::unexpected {
          benchmark_error {"The physical device does not support the Vulkan memory model"},
        };
      }

      vk::PhysicalDeviceVulkan13Features vulkan_13_features {};
      vulkan_13_features.maintenance4 = vk::True;
      vk::PhysicalDeviceVulkan12Features vulkan_12_features{};
      vulkan_12_features.vulkanMemoryModel = vk::True;
      vulkan_12_features.vulkanMemoryModelDeviceScope = vk::True;
      vulkan_13_features.pNext = &vulkan_12_features;

      vk::DeviceCreateInfo device_create_info {};
      device_create_info.pNext                = &vulkan_13_features;
      device_create_info.queueCreateInfoCount = 1U;
      device_create_info.pQueueCreateInfos    = &queue_create_info;

      context.device_ = vk::raii::Device {context.physical_device_, device_create_info};
      context.queue_  = vk::raii::Queue {context.device_, context.compute_queue_family_index_, 0U};

      vk::CommandPoolCreateInfo command_pool_info {};
      command_pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
      command_pool_info.queueFamilyIndex = context.compute_queue_family_index_;
      context.command_pool_              = vk::raii::CommandPool {context.device_, command_pool_info};

      vk::CommandBufferAllocateInfo allocate_info {};
      allocate_info.commandPool        = *context.command_pool_;
      allocate_info.level              = vk::CommandBufferLevel::ePrimary;
      allocate_info.commandBufferCount = 1U;
      auto command_buffers             = vk::raii::CommandBuffers {context.device_, allocate_info};
      context.command_buffer_          = std::move(command_buffers.front());

      vk::QueryPoolCreateInfo query_pool_info {};
      query_pool_info.queryType  = vk::QueryType::eTimestamp;
      query_pool_info.queryCount = 2U;
      context.query_pool_        = vk::raii::QueryPool {context.device_, query_pool_info};

      std::array<vk::DescriptorPoolSize, 1> pool_sizes {{
        vk::DescriptorPoolSize {
          .type            = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 64U,
        },
      }};
      vk::DescriptorPoolCreateInfo descriptor_pool_info {};
      descriptor_pool_info.flags         = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet;
      descriptor_pool_info.maxSets       = 16U;
      descriptor_pool_info.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
      descriptor_pool_info.pPoolSizes    = pool_sizes.data();
      context.descriptor_pool_           = vk::raii::DescriptorPool {context.device_, descriptor_pool_info};

      return context;
    }
    catch (const std::exception& exception)
    {
      return std::unexpected {benchmark_error {exception.what()}};
    }
  }

  [[nodiscard]]
  auto
  device() const noexcept -> const vk::raii::Device&
  { return device_; }

  [[nodiscard]]
  auto
  physical_device() const noexcept -> const vk::raii::PhysicalDevice&
  { return physical_device_; }

  [[nodiscard]]
  auto
  queue() const noexcept -> const vk::raii::Queue&
  { return queue_; }

  [[nodiscard]]
  auto
  command_buffer() const noexcept -> const vk::raii::CommandBuffer&
  { return command_buffer_; }

  [[nodiscard]]
  auto
  query_pool() const noexcept -> const vk::raii::QueryPool&
  { return query_pool_; }

  [[nodiscard]]
  auto
  descriptor_pool() const noexcept -> const vk::raii::DescriptorPool&
  { return descriptor_pool_; }

  [[nodiscard]]
  auto
  validation_errors() const noexcept -> std::uint32_t
  { return validation_error_count_; }

  [[nodiscard]]
  auto
  find_memory_type(std::uint32_t type_filter, vk::MemoryPropertyFlags properties) const
    -> std::expected<std::uint32_t, benchmark_error>
  {
    const auto memory_properties = physical_device_.getMemoryProperties();
    const auto memory_type_indices = std::views::indices(memory_properties.memoryTypeCount);
    const auto iterator = std::ranges::find_if(
      memory_type_indices,
      [ & ](std::uint32_t index) -> bool {
        const bool type_matches = (type_filter & (1U << index)) != 0U;
        const bool flags_match =
          (memory_properties.memoryTypes[ index ].propertyFlags & properties) == properties;
        return type_matches && flags_match;
      });
    if (iterator == std::ranges::end(memory_type_indices))
    {
      return std::unexpected {benchmark_error {"Failed to find suitable Vulkan memory type"}};
    }
    return *iterator;
  }

  [[nodiscard]]
  auto
  create_buffer(
    vk::DeviceSize          size_bytes,
    vk::BufferUsageFlags    usage,
    vk::MemoryPropertyFlags memory_flags) const
    -> std::expected<device_buffer, benchmark_error>
  {
    try
    {
      const vk::DeviceSize allocation_bytes = std::max(size_bytes, vk::DeviceSize {4ULL});
      vk::BufferCreateInfo buffer_info {};
      buffer_info.size        = allocation_bytes;
      buffer_info.usage       = usage;
      buffer_info.sharingMode = vk::SharingMode::eExclusive;

      vk::raii::Buffer buffer {device_, buffer_info};
      const auto       requirements     = buffer.getMemoryRequirements();
      const auto       memory_type_index = find_memory_type(requirements.memoryTypeBits, memory_flags);
      if (!memory_type_index) { return std::unexpected {memory_type_index.error()}; }

      vk::MemoryAllocateInfo allocate_info {};
      allocate_info.allocationSize  = requirements.size;
      allocate_info.memoryTypeIndex = *memory_type_index;

      vk::raii::DeviceMemory memory {device_, allocate_info};
      buffer.bindMemory(*memory, 0ULL);

      return device_buffer {
        .buffer     = std::move(buffer),
        .memory     = std::move(memory),
        .size_bytes = size_bytes,
      };
    }
    catch (const std::exception& exception)
    {
      return std::unexpected {benchmark_error {exception.what()}};
    }
  }

  [[nodiscard]]
  auto
  submit_and_wait() const -> std::expected<void, benchmark_error>
  {
    try
    {
      vk::SubmitInfo submit_info {};
      submit_info.commandBufferCount = 1U;
      submit_info.pCommandBuffers    = &(*command_buffer_);
      queue_.submit(submit_info, nullptr);
      queue_.waitIdle();
      return {};
    }
    catch (const std::exception& exception)
    {
      return std::unexpected {benchmark_error {exception.what()}};
    }
  }

  template<typename T>
  [[nodiscard]]
  auto
  upload_buffer(std::span<const T> host_data, vk::BufferUsageFlags extra_usage = {}) const
    -> std::expected<device_buffer, benchmark_error>
  {
    const vk::DeviceSize byte_size = static_cast<vk::DeviceSize>(host_data.size()) * sizeof(T);
    auto staging = create_buffer(
      byte_size,
      vk::BufferUsageFlagBits::eTransferSrc,
      vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    if (!staging) { return std::unexpected {staging.error()}; }

    if (byte_size > 0ULL)
    {
      void* mapped = staging->memory.mapMemory(0ULL, byte_size);
      std::memcpy(mapped, host_data.data(), static_cast<std::size_t>(byte_size));
      staging->memory.unmapMemory();
    }

    auto device_target = create_buffer(
      byte_size,
      vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst | extra_usage,
      vk::MemoryPropertyFlagBits::eDeviceLocal);
    if (!device_target) { return std::unexpected {device_target.error()}; }

    try
    {
      command_buffer_.reset();
      vk::CommandBufferBeginInfo begin_info {};
      begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
      command_buffer_.begin(begin_info);

      vk::BufferCopy copy_region {};
      copy_region.size = std::max(byte_size, vk::DeviceSize {4ULL});
      command_buffer_.copyBuffer(*staging->buffer, *device_target->buffer, copy_region);
      command_buffer_.end();

      const auto submit_status = submit_and_wait();
      if (!submit_status) { return std::unexpected {submit_status.error()}; }
      return device_target;
    }
    catch (const std::exception& exception)
    {
      return std::unexpected {benchmark_error {exception.what()}};
    }
  }

  template<typename T>
  [[nodiscard]]
  auto
  download_buffer(const device_buffer& source_buffer, std::size_t element_count) const
    -> std::expected<std::vector<T>, benchmark_error>
  {
    const vk::DeviceSize byte_size = static_cast<vk::DeviceSize>(element_count) * sizeof(T);
    auto staging = create_buffer(
      byte_size,
      vk::BufferUsageFlagBits::eTransferDst,
      vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    if (!staging) { return std::unexpected {staging.error()}; }

    try
    {
      command_buffer_.reset();
      vk::CommandBufferBeginInfo begin_info {};
      begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
      command_buffer_.begin(begin_info);

      vk::BufferCopy copy_region {};
      copy_region.size = std::max(byte_size, vk::DeviceSize {4ULL});
      command_buffer_.copyBuffer(*source_buffer.buffer, *staging->buffer, copy_region);
      command_buffer_.end();

      const auto submit_status = submit_and_wait();
      if (!submit_status) { return std::unexpected {submit_status.error()}; }

      std::vector<T> host_output(element_count);
      if (byte_size > 0ULL)
      {
        void* mapped = staging->memory.mapMemory(0ULL, byte_size);
        std::memcpy(host_output.data(), mapped, static_cast<std::size_t>(byte_size));
        staging->memory.unmapMemory();
      }
      return host_output;
    }
    catch (const std::exception& exception)
    {
      return std::unexpected {benchmark_error {exception.what()}};
    }
  }

  [[nodiscard]]
  auto
  zero_buffer(const device_buffer& target_buffer, vk::DeviceSize byte_size) const
    -> std::expected<void, benchmark_error>
  {
    try
    {
      command_buffer_.reset();
      vk::CommandBufferBeginInfo begin_info {};
      begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
      command_buffer_.begin(begin_info);
      command_buffer_.fillBuffer(*target_buffer.buffer, 0ULL, std::max(byte_size, vk::DeviceSize {4ULL}), 0U);
      command_buffer_.end();
      return submit_and_wait();
    }
    catch (const std::exception& exception)
    {
      return std::unexpected {benchmark_error {exception.what()}};
    }
  }

private:
  static VKAPI_ATTR
  auto VKAPI_CALL
  debug_callback(
    vk::DebugUtilsMessageSeverityFlagBitsEXT      message_severity,
    vk::DebugUtilsMessageTypeFlagsEXT             message_types,
    const vk::DebugUtilsMessengerCallbackDataEXT* callback_data,
    void*                                         user_data) -> vk::Bool32
  {
    (void)message_types;
    if (message_severity >= vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning)
    {
      if (user_data != nullptr)
      {
        auto* error_counter = static_cast<std::uint32_t*>(user_data);
        ++(*error_counter);
      }
      if (callback_data != nullptr && callback_data->pMessage != nullptr)
      {
        std::cout << std::format("validation: {}\n", callback_data->pMessage);
      }
    }
    return vk::False;
  }

  bool                               validation_enabled_ {false};
  std::uint32_t                      validation_error_count_ {0U};
  vk::raii::Context                  raii_context_ {};
  vk::raii::Instance                 instance_ {nullptr};
  vk::raii::DebugUtilsMessengerEXT   debug_messenger_ {nullptr};
  vk::raii::PhysicalDevice           physical_device_ {nullptr};
  std::uint32_t                      compute_queue_family_index_ {0U};
  vk::raii::Device                   device_ {nullptr};
  vk::raii::Queue                    queue_ {nullptr};
  vk::raii::CommandPool              command_pool_ {nullptr};
  vk::raii::CommandBuffer            command_buffer_ {nullptr};
  vk::raii::QueryPool                query_pool_ {nullptr};
  vk::raii::DescriptorPool           descriptor_pool_ {nullptr};
};

auto
format_api_version(std::uint32_t version) -> std::string
{
  return std::format(
    "{}.{}.{}",
    vk::apiVersionMajor(version),
    vk::apiVersionMinor(version),
    vk::apiVersionPatch(version));
}

auto
format_driver_version(std::uint32_t vendor_id, std::uint32_t raw_version) -> std::string
{
  if (vendor_id == 0x10'DEU)
  {
    const std::uint32_t major     = (raw_version >> 22U) & 0x3FFU;
    const std::uint32_t minor     = (raw_version >> 14U) & 0xFFU;
    const std::uint32_t secondary = (raw_version >> 6U) & 0xFFU;
    const std::uint32_t tertiary  = raw_version & 0x3FU;
    return std::format(
      "{}.{}.{}.{} (raw {:#010x})",
      major,
      minor,
      secondary,
      tertiary,
      raw_version);
  }
  return std::format(
    "{}.{}.{} (raw {:#010x})",
    vk::apiVersionMajor(raw_version),
    vk::apiVersionMinor(raw_version),
    vk::apiVersionPatch(raw_version),
    raw_version);
}

auto
query_device_identity(const vulkan_context& context) -> queried_device_identity
{
  const auto properties = context.physical_device().getProperties();
  return queried_device_identity {
    .device_name                  = std::string {std::string_view {properties.deviceName}},
    .driver_version               = format_driver_version(properties.vendorID, properties.driverVersion),
    .vulkan_api_version           = format_api_version(properties.apiVersion),
    .timestamp_period_nanoseconds = properties.limits.timestampPeriod,
  };
}

auto
compiler_version_string() -> std::string
{
#if defined(__clang__)
  return std::format(
    "Clang {}.{}.{}", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
  return std::format(
    "GCC {}.{}.{}", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
  return "unknown";
#endif
}

auto
build_environment_record(
  const vkpp::benchmarks::command_line_options& options,
  const queried_device_identity&                device_identity)
  -> vkpp::benchmarks::environment_record
{
  std::vector<std::string> enabled_layers {};
  std::vector<std::string> enabled_extensions {};
  if (options.validate)
  {
    enabled_layers.emplace_back("VK_LAYER_KHRONOS_validation");
    enabled_extensions.emplace_back(vk::EXTDebugUtilsExtensionName);
  }
  return vkpp::benchmarks::environment_record {
    .device_name                  = device_identity.device_name,
    .driver_version               = device_identity.driver_version,
    .vulkan_api_version           = device_identity.vulkan_api_version,
    .timestamp_period_nanoseconds = device_identity.timestamp_period_nanoseconds,
    .enabled_instance_layers      = std::move(enabled_layers),
    .enabled_instance_extensions  = std::move(enabled_extensions),
    .loader_layers_disable =
      vkpp::benchmarks::read_environment_variable("VK_LOADER_LAYERS_DISABLE"),
    .shader_disk_cache =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE"),
    .shader_disk_cache_path =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE_PATH"),
    .compiler_version = compiler_version_string(),
    .vulkan_pp_commit = "none",
    .fiat_commit      = "none",
    .pass_index       = options.pass_index,
    .seed             = vkpp::benchmarks::default_seed,
    .specification_bandwidth_gigabytes_per_second =
      options.specification_bandwidth_gigabytes_per_second,
  };
}

auto
load_spirv_words(std::string_view shader_filename)
  -> std::expected<std::vector<std::uint32_t>, benchmark_error>
{
  const std::filesystem::path shader_path =
    std::filesystem::path {VKPP_BENCHMARK_SHADER_DIRECTORY} / shader_filename;
  std::ifstream input_stream {shader_path, std::ios::binary | std::ios::ate};
  if (!input_stream)
  {
    return std::unexpected {
      benchmark_error {std::format("Failed to open SPIR-V file: {}", shader_path.string())},
    };
  }

  const std::streamsize byte_count = input_stream.tellg();
  if (byte_count <= 0 || (byte_count % 4) != 0)
  {
    return std::unexpected {
      benchmark_error {std::format("Invalid SPIR-V byte size in: {}", shader_path.string())},
    };
  }

  std::vector<std::uint32_t> words(static_cast<std::size_t>(byte_count / 4));
  input_stream.seekg(0, std::ios::beg);
  input_stream.read(reinterpret_cast<char*>(words.data()), byte_count);
  if (!input_stream)
  {
    return std::unexpected {
      benchmark_error {std::format("Failed to read SPIR-V file: {}", shader_path.string())},
    };
  }
  return words;
}

auto
create_compute_pipeline(
  const vulkan_context&                       context,
  std::string_view                            shader_filename,
  std::uint32_t                               storage_buffer_count,
  std::uint32_t                               push_constant_bytes,
  std::span<const vk::SpecializationMapEntry> specialization_entries,
  const void*                                 specialization_data,
  std::size_t                                 specialization_data_bytes)
  -> std::expected<compute_pipeline_bundle, benchmark_error>
{
  const auto spirv_words = load_spirv_words(shader_filename);
  if (!spirv_words) { return std::unexpected {spirv_words.error()}; }

  try
  {
    vk::ShaderModuleCreateInfo module_info {};
    module_info.codeSize = spirv_words->size() * sizeof(std::uint32_t);
    module_info.pCode    = spirv_words->data();
    vk::raii::ShaderModule shader_module {context.device(), module_info};

    std::vector<vk::DescriptorSetLayoutBinding> bindings(storage_buffer_count);
    std::ranges::transform(
      std::views::indices(storage_buffer_count),
      bindings.begin(),
      [](std::uint32_t binding_index) -> vk::DescriptorSetLayoutBinding {
        vk::DescriptorSetLayoutBinding binding {};
        binding.binding         = binding_index;
        binding.descriptorType  = vk::DescriptorType::eStorageBuffer;
        binding.descriptorCount = 1U;
        binding.stageFlags      = vk::ShaderStageFlagBits::eCompute;
        return binding;
      });

    vk::DescriptorSetLayoutCreateInfo set_layout_info {};
    set_layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    set_layout_info.pBindings    = bindings.data();
    vk::raii::DescriptorSetLayout descriptor_set_layout {context.device(), set_layout_info};

    vk::PushConstantRange push_constant_range {};
    push_constant_range.stageFlags = vk::ShaderStageFlagBits::eCompute;
    push_constant_range.offset     = 0U;
    push_constant_range.size       = push_constant_bytes;

    vk::PipelineLayoutCreateInfo pipeline_layout_info {};
    pipeline_layout_info.setLayoutCount         = 1U;
    pipeline_layout_info.pSetLayouts            = &(*descriptor_set_layout);
    pipeline_layout_info.pushConstantRangeCount = push_constant_bytes > 0U ? 1U : 0U;
    pipeline_layout_info.pPushConstantRanges    = push_constant_bytes > 0U ? &push_constant_range : nullptr;
    vk::raii::PipelineLayout pipeline_layout {context.device(), pipeline_layout_info};

    vk::SpecializationInfo specialization_info {};
    specialization_info.mapEntryCount = static_cast<std::uint32_t>(specialization_entries.size());
    specialization_info.pMapEntries   = specialization_entries.data();
    specialization_info.dataSize      = specialization_data_bytes;
    specialization_info.pData         = specialization_data;

    vk::PipelineShaderStageCreateInfo stage_info {};
    stage_info.stage               = vk::ShaderStageFlagBits::eCompute;
    stage_info.module              = *shader_module;
    stage_info.pName               = "main";
    stage_info.pSpecializationInfo = specialization_entries.empty() ? nullptr : &specialization_info;

    vk::ComputePipelineCreateInfo pipeline_info {};
    pipeline_info.stage  = stage_info;
    pipeline_info.layout = *pipeline_layout;

    vk::raii::Pipeline pipeline {context.device(), nullptr, pipeline_info};

    return compute_pipeline_bundle {
      .shader_module         = std::move(shader_module),
      .descriptor_set_layout = std::move(descriptor_set_layout),
      .pipeline_layout       = std::move(pipeline_layout),
      .pipeline              = std::move(pipeline),
    };
  }
  catch (const std::exception& exception)
  {
    return std::unexpected {benchmark_error {exception.what()}};
  }
}

auto
allocate_and_bind_descriptor_set(
  const vulkan_context&                   context,
  const vk::raii::DescriptorSetLayout&    layout,
  std::span<const vk::DescriptorBufferInfo> buffer_infos)
  -> std::expected<vk::raii::DescriptorSet, benchmark_error>
{
  try
  {
    vk::DescriptorSetAllocateInfo allocate_info {};
    allocate_info.descriptorPool     = *context.descriptor_pool();
    allocate_info.descriptorSetCount = 1U;
    allocate_info.pSetLayouts        = &(*layout);

    auto sets           = vk::raii::DescriptorSets {context.device(), allocate_info};
    auto descriptor_set = std::move(sets.front());

    std::vector<vk::WriteDescriptorSet> writes(buffer_infos.size());
    std::ranges::transform(
      std::views::indices(buffer_infos.size()),
      writes.begin(),
      [ & ](std::size_t index) -> vk::WriteDescriptorSet {
        vk::WriteDescriptorSet write {};
        write.dstSet          = *descriptor_set;
        write.dstBinding      = static_cast<std::uint32_t>(index);
        write.descriptorCount = 1U;
        write.descriptorType  = vk::DescriptorType::eStorageBuffer;
        write.pBufferInfo     = &buffer_infos[ index ];
        return write;
      });

    context.device().updateDescriptorSets(writes, {});
    return descriptor_set;
  }
  catch (const std::exception& exception)
  {
    return std::unexpected {benchmark_error {exception.what()}};
  }
}

void
insert_compute_barrier(const vk::raii::CommandBuffer& command_buffer)
{
  vk::MemoryBarrier memory_barrier {};
  memory_barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
  memory_barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
  command_buffer.pipelineBarrier(
    vk::PipelineStageFlagBits::eComputeShader,
    vk::PipelineStageFlagBits::eComputeShader,
    {},
    memory_barrier,
    {},
    {});
}

template<typename RecordCallable>
auto
execute_gpu_timed_iteration(
  const vulkan_context& context,
  float                 timestamp_period_nanoseconds,
  RecordCallable&&      record_dispatches)
  -> std::expected<double, benchmark_error>
{
  try
  {
    const auto& command_buffer = context.command_buffer();
    command_buffer.reset();

    vk::CommandBufferBeginInfo begin_info {};
    begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
    command_buffer.begin(begin_info);

    command_buffer.resetQueryPool(*context.query_pool(), 0U, 2U);
    command_buffer.writeTimestamp(
      vk::PipelineStageFlagBits::eTopOfPipe, *context.query_pool(), 0U);
    record_dispatches(command_buffer);
    command_buffer.writeTimestamp(
      vk::PipelineStageFlagBits::eBottomOfPipe, *context.query_pool(), 1U);

    command_buffer.end();

    const auto submit_status = context.submit_and_wait();
    if (!submit_status) { return std::unexpected {submit_status.error()}; }

    const auto query_result = context.query_pool().getResults<std::uint64_t>(
      0U,
      2U,
      2U * sizeof(std::uint64_t),
      sizeof(std::uint64_t),
      vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
    if (query_result.result != vk::Result::eSuccess)
    {
      return std::unexpected {benchmark_error {"Failed to read timestamp query pool"}};
    }

    const std::uint64_t delta_ticks = query_result.value[ 1 ] - query_result.value[ 0 ];
    return static_cast<double>(delta_ticks) * static_cast<double>(timestamp_period_nanoseconds);
  }
  catch (const std::exception& exception)
  {
    return std::unexpected {benchmark_error {exception.what()}};
  }
}

template<typename RecordCallable>
auto
execute_host_iteration(
  const vulkan_context& context,
  RecordCallable&&      record_dispatches)
  -> std::expected<void, benchmark_error>
{
  try
  {
    const auto& command_buffer = context.command_buffer();
    command_buffer.reset();

    vk::CommandBufferBeginInfo begin_info {};
    begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
    command_buffer.begin(begin_info);
    record_dispatches(command_buffer);
    command_buffer.end();

    return context.submit_and_wait();
  }
  catch (const std::exception& exception)
  {
    return std::unexpected {benchmark_error {exception.what()}};
  }
}

template<typename PrepareCallable, typename BuildPipelineCallable, typename RecordCallable>
auto
measure_point(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint64_t                                 workspace_bytes,
  PrepareCallable&&                             prepare_iteration,
  BuildPipelineCallable&&                       build_pipelines,
  RecordCallable&&                              record_dispatches)
  -> std::expected<point_timing_result, benchmark_error>
{
  if (const auto status = prepare_iteration(); !status)
  {
    return std::unexpected {status.error()};
  }

  const auto cold_start_time = std::chrono::steady_clock::now();
  const auto pipelines       = build_pipelines();
  if (!pipelines) { return std::unexpected {pipelines.error()}; }
  const auto first_run_status = execute_host_iteration(context, record_dispatches);
  const auto cold_stop_time   = std::chrono::steady_clock::now();
  if (!first_run_status) { return std::unexpected {first_run_status.error()}; }
  const double cold_first_run_nanoseconds =
    std::chrono::duration<double, std::nano> {cold_stop_time - cold_start_time}.count();

  for (const auto _ : std::views::indices(options.warmup_iterations))
  {
    if (const auto status = prepare_iteration(); !status)
    {
      return std::unexpected {status.error()};
    }
    const auto sample = execute_gpu_timed_iteration(
      context, timestamp_period_nanoseconds, record_dispatches);
    if (!sample) { return std::unexpected {sample.error()}; }
  }

  std::vector<double> kernel_samples(options.timed_iterations);
  for (auto& sample_nanoseconds : kernel_samples)
  {
    if (const auto status = prepare_iteration(); !status)
    {
      return std::unexpected {status.error()};
    }
    const auto sample = execute_gpu_timed_iteration(
      context, timestamp_period_nanoseconds, record_dispatches);
    if (!sample) { return std::unexpected {sample.error()}; }
    sample_nanoseconds = *sample;
  }

  const auto kernel_summary = vkpp::benchmarks::summarize_samples(kernel_samples);
  if (!kernel_summary)
  {
    return std::unexpected {benchmark_error {"Failed to summarize kernel samples"}};
  }

  for (const auto _ : std::views::indices(options.warmup_iterations))
  {
    if (const auto status = prepare_iteration(); !status)
    {
      return std::unexpected {status.error()};
    }
    const auto status = execute_host_iteration(context, record_dispatches);
    if (!status) { return std::unexpected {status.error()}; }
  }

  std::vector<double> host_samples(options.timed_iterations);
  for (auto& sample_nanoseconds : host_samples)
  {
    if (const auto status = prepare_iteration(); !status)
    {
      return std::unexpected {status.error()};
    }
    const auto start_time = std::chrono::steady_clock::now();
    const auto status     = execute_host_iteration(context, record_dispatches);
    const auto stop_time  = std::chrono::steady_clock::now();
    if (!status) { return std::unexpected {status.error()}; }
    sample_nanoseconds =
      std::chrono::duration<double, std::nano> {stop_time - start_time}.count();
  }

  const auto host_summary = vkpp::benchmarks::summarize_samples(host_samples);
  if (!host_summary)
  {
    return std::unexpected {benchmark_error {"Failed to summarize host samples"}};
  }

  const double pipeline_creation_nanoseconds =
    std::max(0.0, cold_first_run_nanoseconds - host_summary->median_nanoseconds);

  return point_timing_result {
    .kernel_summary                = *kernel_summary,
    .host_summary                  = host_summary,
    .pipeline_creation_nanoseconds = pipeline_creation_nanoseconds,
    .workspace_bytes               = workspace_bytes,
  };
}

void
append_timing_row(
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  std::string_view                              workload,
  std::string_view                              element_type,
  std::uint32_t                                 elements,
  std::string_view                              configuration,
  const point_timing_result&                    timing,
  double                                        algorithmic_bytes,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  double                                        specification_bandwidth_gigabytes_per_second)
{
  const double effective_bandwidth =
    vkpp::benchmarks::compute_effective_bandwidth_gigabytes_per_second(
      algorithmic_bytes, timing.kernel_summary.median_nanoseconds);
  const std::optional<double> percent_of_copy_ceiling =
    copy_ceiling_gigabytes_per_second.has_value() &&
    *copy_ceiling_gigabytes_per_second > 0.0
      ? std::optional<double> {
          100.0 * effective_bandwidth / *copy_ceiling_gigabytes_per_second,
        }
      : std::nullopt;
  const std::optional<double> percent_of_specification_peak =
    specification_bandwidth_gigabytes_per_second > 0.0
      ? std::optional<double> {
          100.0 * effective_bandwidth / specification_bandwidth_gigabytes_per_second,
        }
      : std::nullopt;

  rows.push_back(
    vkpp::benchmarks::benchmark_row {
      .technique          = std::string {technique_name},
      .level              = std::string {level_name},
      .workload           = std::string {workload},
      .element_type       = std::string {element_type},
      .elements           = elements,
      .configuration      = std::string {configuration},
      .median_nanoseconds = timing.kernel_summary.median_nanoseconds,
      .percentile_95_nanoseconds =
        timing.kernel_summary.percentile_95_nanoseconds,
      .median_confidence_low_nanoseconds =
        timing.kernel_summary.median_confidence_low_nanoseconds,
      .median_confidence_high_nanoseconds =
        timing.kernel_summary.median_confidence_high_nanoseconds,
      .end_to_end_median_nanoseconds = timing.host_summary.transform(
        [](const vkpp::benchmarks::sample_summary& summary) -> double {
          return summary.median_nanoseconds;
        }),
      .effective_bandwidth_gigabytes_per_second = effective_bandwidth,
      .percent_of_copy_ceiling                  = percent_of_copy_ceiling,
      .percent_of_specification_peak            = percent_of_specification_peak,
      .valid                                    = true,
      .pipeline_creation_nanoseconds            = timing.pipeline_creation_nanoseconds,
      .workspace_bytes                          = timing.workspace_bytes,
    });
}

auto
should_run_workload(
  const vkpp::benchmarks::command_line_options& options,
  std::string_view                              workload) -> bool
{ return !options.workload.has_value() || *options.workload == workload; }

void
report_validation_point(
  std::string_view workload,
  std::string_view element_type,
  std::uint32_t    elements,
  std::string_view configuration,
  bool             valid)
{
  std::println(
    "{},{},{},{}: valid={}",
    workload,
    element_type,
    elements,
    configuration,
    valid ? 1 : 0);
}

auto
compute_elementwise_groups(std::uint32_t count) -> std::uint32_t
{ return (count + default_workgroup_size - 1U) / default_workgroup_size; }

template<class Push>
auto
dispatch_elementwise_chunks(
  const vulkan_context&          context,
  const vk::raii::CommandBuffer& command_buffer,
  const vk::PipelineLayout&      pipeline_layout,
  std::uint32_t                  count,
  Push                           constants) -> void
{
  const std::uint32_t limit =
    context.physical_device().getProperties().limits.maxComputeWorkGroupCount[ 0 ];
  const auto stride = static_cast<std::uint32_t>(std::min(
    std::uint64_t {limit} * default_workgroup_size, std::uint64_t {count}));
  for (std::uint32_t first = 0U; first < count && stride != 0U; first += stride)
  {
    constants.first = first;
    const std::uint32_t elements = std::min(count - first, stride);
    command_buffer.pushConstants<Push>(
      pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, constants);
    command_buffer.dispatch(compute_elementwise_groups(elements), 1U, 1U);
  }
}

auto
compute_grid_stride_groups(std::uint32_t count) -> std::uint32_t
{
  const std::uint32_t needed_groups =
    (count + default_workgroup_size - 1U) / default_workgroup_size;
  return std::clamp(needed_groups, 1U, partial_group_limit);
}

auto
run_w1_copy(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>&                        copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  constexpr std::string_view workload {"w1_copy"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 0U);
  auto source = context.upload_buffer<float>(host_source);
  auto destination = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(float),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !destination)
  {
    return std::unexpected {!source ? source.error() : destination.error()};
  }

  struct push_data
  {
    std::uint32_t count {};
    std::uint32_t first {};
  };

  std::optional<compute_pipeline_bundle> bundle {};
  vk::raii::DescriptorSet                descriptor_set {nullptr};

  const auto build_pipeline = [ & ] -> std::expected<bool, benchmark_error> {
    std::array<vk::SpecializationMapEntry, 1> entries {{
      vk::SpecializationMapEntry {.constantID = 0U, .offset = 0U, .size = sizeof(std::uint32_t)},
    }};
    auto created = create_compute_pipeline(
      context,
      "copy.spv",
      2U,
      sizeof(push_data),
      entries,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created) { return std::unexpected {created.error()}; }
    bundle = std::move(*created);

    std::array<vk::DescriptorBufferInfo, 2> buffer_infos {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *destination->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_set =
      allocate_and_bind_descriptor_set(context, bundle->descriptor_set_layout, buffer_infos);
    if (!allocated_set) { return std::unexpected {allocated_set.error()}; }
    descriptor_set = std::move(*allocated_set);
    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const push_data constants {.count = count, .first = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *bundle->pipeline_layout, 0U, *descriptor_set, {});
    dispatch_elementwise_chunks(
      context, command_buffer, *bundle->pipeline_layout, count, constants);
  };

  if (options.validate)
  {
    const auto built = build_pipeline();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download_buffer<float>(*destination, count);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }

    const bool valid = std::ranges::equal(
      *downloaded,
      host_source,
      {},
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); },
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); });
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    0ULL,
    [] -> std::expected<void, benchmark_error> { return {}; },
    build_pipeline,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  const double algorithmic_bytes = 8.0 * static_cast<double>(count);
  copy_ceiling_gigabytes_per_second =
    vkpp::benchmarks::compute_effective_bandwidth_gigabytes_per_second(
      algorithmic_bytes, timing->kernel_summary.median_nanoseconds);
  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    *timing,
    algorithmic_bytes,
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

auto
run_w1_mul(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  constexpr std::string_view workload {"w1_mul"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  constexpr float scalar {3.0F};
  const auto      host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 1U);
  auto source = context.upload_buffer<float>(host_source);
  auto destination = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(float),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !destination)
  {
    return std::unexpected {!source ? source.error() : destination.error()};
  }

  struct push_data
  {
    std::uint32_t count {};
    std::uint32_t first {};
    float         factor {};
  };

  std::optional<compute_pipeline_bundle> bundle {};
  vk::raii::DescriptorSet                descriptor_set {nullptr};

  const auto build_pipeline = [ & ] -> std::expected<bool, benchmark_error> {
    std::array<vk::SpecializationMapEntry, 1> entries {{
      vk::SpecializationMapEntry {.constantID = 0U, .offset = 0U, .size = sizeof(std::uint32_t)},
    }};
    auto created = create_compute_pipeline(
      context,
      "multiply.spv",
      2U,
      sizeof(push_data),
      entries,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created) { return std::unexpected {created.error()}; }
    bundle = std::move(*created);

    std::array<vk::DescriptorBufferInfo, 2> buffer_infos {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *destination->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_set =
      allocate_and_bind_descriptor_set(context, bundle->descriptor_set_layout, buffer_infos);
    if (!allocated_set) { return std::unexpected {allocated_set.error()}; }
    descriptor_set = std::move(*allocated_set);
    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const push_data constants {.count = count, .first = 0U, .factor = scalar};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *bundle->pipeline_layout, 0U, *descriptor_set, {});
    dispatch_elementwise_chunks(
      context, command_buffer, *bundle->pipeline_layout, count, constants);
  };

  if (options.validate)
  {
    const auto built = build_pipeline();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download_buffer<float>(*destination, count);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }

    std::vector<float> expected(count);
    std::ranges::transform(
      host_source, expected.begin(), [](float value) -> float { return scalar * value; });
    const bool valid = std::ranges::equal(
      *downloaded,
      expected,
      {},
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); },
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); });
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    0ULL,
    [] -> std::expected<void, benchmark_error> { return {}; },
    build_pipeline,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    *timing,
    8.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

auto
run_w2_reduce_sum(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  constexpr std::string_view workload {"w2_reduce_sum"};
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_raw_uint32(
    count, vkpp::benchmarks::default_seed, 8U);
  auto source = context.upload_buffer<std::uint32_t>(host_source);
  auto result = context.create_buffer(
    sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto scratch = context.create_buffer(
    partial_scratch_bytes,
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !result || !scratch)
  {
    return std::unexpected {
      !source ? source.error() : (!result ? result.error() : scratch.error()),
    };
  }

  const auto zero_status = context.zero_buffer(*scratch, partial_scratch_bytes);
  if (!zero_status) { return std::unexpected {zero_status.error()}; }

  struct push_data
  {
    std::uint32_t count {};
    std::uint32_t identity {};
  };

  std::optional<compute_pipeline_bundle> bundle {};
  vk::raii::DescriptorSet                descriptor_set {nullptr};
  const std::uint32_t                    groups = compute_grid_stride_groups(count);

  const auto build_pipeline = [ & ] -> std::expected<bool, benchmark_error> {
    std::array<vk::SpecializationMapEntry, 1> entries {{
      vk::SpecializationMapEntry {.constantID = 0U, .offset = 0U, .size = sizeof(std::uint32_t)},
    }};
    auto created = create_compute_pipeline(
      context,
      "reduce_sum.spv",
      3U,
      sizeof(push_data),
      entries,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created) { return std::unexpected {created.error()}; }
    bundle = std::move(*created);

    std::array<vk::DescriptorBufferInfo, 3> buffer_infos {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *result->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *scratch->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_set =
      allocate_and_bind_descriptor_set(context, bundle->descriptor_set_layout, buffer_infos);
    if (!allocated_set) { return std::unexpected {allocated_set.error()}; }
    descriptor_set = std::move(*allocated_set);
    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const push_data constants {.count = count, .identity = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *bundle->pipeline_layout, 0U, *descriptor_set, {});
    command_buffer.pushConstants<push_data>(
      *bundle->pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, constants);
    command_buffer.dispatch(groups, 1U, 1U);
  };

  if (options.validate)
  {
    const auto built = build_pipeline();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download_buffer<std::uint32_t>(*result, 1UZ);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }

    const std::uint32_t reference = std::reduce(host_source.begin(), host_source.end(), 0U);
    const bool          valid     = (downloaded->front() == reference);
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    partial_scratch_bytes,
    [] -> std::expected<void, benchmark_error> { return {}; },
    build_pipeline,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    *timing,
    4.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

auto
run_w3_scan_sum(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  bool                                          exclusive,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  const std::string_view workload = exclusive ? "w3_scan_exclusive" : "w3_scan_inclusive";
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_raw_uint32(
    count, vkpp::benchmarks::default_seed, 9U);
  auto source = context.upload_buffer<std::uint32_t>(host_source);
  auto destination = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto scratch = context.create_buffer(
    partial_scratch_bytes,
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !destination || !scratch)
  {
    return std::unexpected {
      !source ? source.error() : (!destination ? destination.error() : scratch.error()),
    };
  }

  const auto zero_status = context.zero_buffer(*scratch, partial_scratch_bytes);
  if (!zero_status) { return std::unexpected {zero_status.error()}; }

  struct push_data
  {
    std::uint32_t count {};
    std::uint32_t identity {};
  };

  struct downsweep_specialization
  {
    std::uint32_t workgroup_size {};
    vk::Bool32    exclusive_flag {};
  };

  std::optional<compute_pipeline_bundle> upsweep_bundle {};
  std::optional<compute_pipeline_bundle> downsweep_bundle {};
  vk::raii::DescriptorSet                upsweep_set {nullptr};
  vk::raii::DescriptorSet                downsweep_set {nullptr};
  const std::uint32_t                    groups = compute_grid_stride_groups(count);

  const auto build_pipelines = [ & ] -> std::expected<bool, benchmark_error> {
    std::array<vk::SpecializationMapEntry, 1> upsweep_entries {{
      vk::SpecializationMapEntry {.constantID = 0U, .offset = 0U, .size = sizeof(std::uint32_t)},
    }};
    auto created_upsweep = create_compute_pipeline(
      context,
      "scan_upsweep.spv",
      3U,
      sizeof(push_data),
      upsweep_entries,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created_upsweep) { return std::unexpected {created_upsweep.error()}; }
    upsweep_bundle = std::move(*created_upsweep);

    const downsweep_specialization specialization_values {
      .workgroup_size = default_workgroup_size,
      .exclusive_flag = exclusive ? vk::True : vk::False,
    };
    std::array<vk::SpecializationMapEntry, 2> downsweep_entries {{
      vk::SpecializationMapEntry {
        .constantID = 0U,
        .offset     = offsetof(downsweep_specialization, workgroup_size),
        .size       = sizeof(std::uint32_t),
      },
      vk::SpecializationMapEntry {
        .constantID = 1U,
        .offset     = offsetof(downsweep_specialization, exclusive_flag),
        .size       = sizeof(vk::Bool32),
      },
    }};
    auto created_downsweep = create_compute_pipeline(
      context,
      "scan_downsweep.spv",
      3U,
      sizeof(push_data),
      downsweep_entries,
      &specialization_values,
      sizeof(specialization_values));
    if (!created_downsweep) { return std::unexpected {created_downsweep.error()}; }
    downsweep_bundle = std::move(*created_downsweep);

    std::array<vk::DescriptorBufferInfo, 3> buffer_infos {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *destination->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *scratch->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_upsweep =
      allocate_and_bind_descriptor_set(context, upsweep_bundle->descriptor_set_layout, buffer_infos);
    if (!allocated_upsweep) { return std::unexpected {allocated_upsweep.error()}; }
    upsweep_set = std::move(*allocated_upsweep);

    auto allocated_downsweep =
      allocate_and_bind_descriptor_set(context, downsweep_bundle->descriptor_set_layout, buffer_infos);
    if (!allocated_downsweep) { return std::unexpected {allocated_downsweep.error()}; }
    downsweep_set = std::move(*allocated_downsweep);

    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const push_data constants {.count = count, .identity = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *upsweep_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *upsweep_bundle->pipeline_layout, 0U, *upsweep_set, {});
    command_buffer.pushConstants<push_data>(
      *upsweep_bundle->pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, constants);
    command_buffer.dispatch(groups, 1U, 1U);

    insert_compute_barrier(command_buffer);

    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *downsweep_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *downsweep_bundle->pipeline_layout, 0U, *downsweep_set, {});
    command_buffer.pushConstants<push_data>(
      *downsweep_bundle->pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, constants);
    command_buffer.dispatch(groups, 1U, 1U);
  };

  if (options.validate)
  {
    const auto built = build_pipelines();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download_buffer<std::uint32_t>(*destination, count);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }

    std::vector<std::uint32_t> expected(count);
    if (exclusive)
    {
      std::exclusive_scan(host_source.begin(), host_source.end(), expected.begin(), 0U);
    }
    else
    {
      std::inclusive_scan(host_source.begin(), host_source.end(), expected.begin());
    }
    const bool valid = std::ranges::equal(*downloaded, expected);
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    partial_scratch_bytes,
    [] -> std::expected<void, benchmark_error> { return {}; },
    build_pipelines,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    *timing,
    8.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

template<std::uint32_t Buckets>
auto
run_w4_histogram_variant(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::string_view                              configuration,
  bool                                          single_value,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source =
    single_value
      ? vkpp::benchmarks::generate_constant_uint32(count, 42U)
      : vkpp::benchmarks::generate_uniform_buckets_uint32(
          count, Buckets, vkpp::benchmarks::default_seed);
  auto source = context.upload_buffer<std::uint32_t>(host_source);
  auto histogram_output = context.create_buffer(
    static_cast<vk::DeviceSize>(Buckets) * sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer |
      vk::BufferUsageFlagBits::eTransferSrc |
      vk::BufferUsageFlagBits::eTransferDst,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !histogram_output)
  {
    return std::unexpected {!source ? source.error() : histogram_output.error()};
  }

  struct push_data
  {
    std::uint32_t count {};
    std::uint32_t first {};
  };

  struct histogram_specialization
  {
    std::uint32_t workgroup_size {};
    std::uint32_t bucket_count {};
  };

  std::optional<compute_pipeline_bundle> bundle {};
  vk::raii::DescriptorSet                descriptor_set {nullptr};

  const auto prepare_zero = [ & ] -> std::expected<void, benchmark_error> {
    return context.zero_buffer(
      *histogram_output, static_cast<vk::DeviceSize>(Buckets) * sizeof(std::uint32_t));
  };

  const auto build_pipeline = [ & ] -> std::expected<bool, benchmark_error> {
    const histogram_specialization specialization_values {
      .workgroup_size = default_workgroup_size,
      .bucket_count   = Buckets,
    };
    std::array<vk::SpecializationMapEntry, 2> entries {{
      vk::SpecializationMapEntry {
        .constantID = 0U,
        .offset     = offsetof(histogram_specialization, workgroup_size),
        .size       = sizeof(std::uint32_t),
      },
      vk::SpecializationMapEntry {
        .constantID = 1U,
        .offset     = offsetof(histogram_specialization, bucket_count),
        .size       = sizeof(std::uint32_t),
      },
    }};
    auto created = create_compute_pipeline(
      context,
      "histogram.spv",
      2U,
      sizeof(push_data),
      entries,
      &specialization_values,
      sizeof(specialization_values));
    if (!created) { return std::unexpected {created.error()}; }
    bundle = std::move(*created);

    std::array<vk::DescriptorBufferInfo, 2> buffer_infos {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *histogram_output->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_set =
      allocate_and_bind_descriptor_set(context, bundle->descriptor_set_layout, buffer_infos);
    if (!allocated_set) { return std::unexpected {allocated_set.error()}; }
    descriptor_set = std::move(*allocated_set);
    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const push_data constants {.count = count, .first = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *bundle->pipeline_layout, 0U, *descriptor_set, {});
    dispatch_elementwise_chunks(
      context, command_buffer, *bundle->pipeline_layout, count, constants);
  };

  if (options.validate)
  {
    const auto zeroed = prepare_zero();
    if (!zeroed) { return std::unexpected {zeroed.error()}; }
    const auto built = build_pipeline();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download_buffer<std::uint32_t>(*histogram_output, Buckets);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }

    std::vector<std::uint32_t> expected(Buckets, 0U);
    std::ranges::for_each(host_source, [ & ](std::uint32_t bucket) -> void { ++expected[ bucket ]; });
    const bool valid = std::ranges::equal(*downloaded, expected);
    report_validation_point(workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    0ULL,
    prepare_zero,
    build_pipeline,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    configuration,
    *timing,
    4.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

template<std::uint32_t Mask>
auto
run_w5_select(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::string_view                              configuration,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_raw_uint32(
    count, vkpp::benchmarks::default_seed, 10U);
  auto source = context.upload_buffer<std::uint32_t>(host_source);
  auto flags = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto indices = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto destination = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto kept_count = context.create_buffer(
    sizeof(std::uint32_t),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto scratch = context.create_buffer(
    partial_scratch_bytes,
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !flags || !indices || !destination || !kept_count || !scratch)
  {
    return std::unexpected {benchmark_error {"Failed to allocate select buffers"}};
  }

  const auto zero_status = context.zero_buffer(*scratch, partial_scratch_bytes);
  if (!zero_status) { return std::unexpected {zero_status.error()}; }

  struct predicate_push
  {
    std::uint32_t count {};
    std::uint32_t first {};
    std::uint32_t mask {};
  };

  struct scan_push
  {
    std::uint32_t count {};
    std::uint32_t identity {};
  };

  struct scatter_push
  {
    std::uint32_t count {};
    std::uint32_t first {};
  };

  struct downsweep_specialization
  {
    std::uint32_t workgroup_size {};
    vk::Bool32    exclusive_flag {};
  };

  std::optional<compute_pipeline_bundle> predicate_bundle {};
  std::optional<compute_pipeline_bundle> upsweep_bundle {};
  std::optional<compute_pipeline_bundle> downsweep_bundle {};
  std::optional<compute_pipeline_bundle> scatter_bundle {};

  vk::raii::DescriptorSet predicate_set {nullptr};
  vk::raii::DescriptorSet upsweep_set {nullptr};
  vk::raii::DescriptorSet downsweep_set {nullptr};
  vk::raii::DescriptorSet scatter_set {nullptr};

  const std::uint32_t scan_groups    = compute_grid_stride_groups(count);

  const auto build_pipelines = [ & ] -> std::expected<bool, benchmark_error> {
    std::array<vk::SpecializationMapEntry, 1> single_entry {{
      vk::SpecializationMapEntry {.constantID = 0U, .offset = 0U, .size = sizeof(std::uint32_t)},
    }};

    auto created_predicate = create_compute_pipeline(
      context,
      "predicate.spv",
      2U,
      sizeof(predicate_push),
      single_entry,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created_predicate) { return std::unexpected {created_predicate.error()}; }
    predicate_bundle = std::move(*created_predicate);

    auto created_upsweep = create_compute_pipeline(
      context,
      "scan_upsweep.spv",
      3U,
      sizeof(scan_push),
      single_entry,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created_upsweep) { return std::unexpected {created_upsweep.error()}; }
    upsweep_bundle = std::move(*created_upsweep);

    const downsweep_specialization specialization_values {
      .workgroup_size = default_workgroup_size,
      .exclusive_flag = vk::True,
    };
    std::array<vk::SpecializationMapEntry, 2> downsweep_entries {{
      vk::SpecializationMapEntry {
        .constantID = 0U,
        .offset     = offsetof(downsweep_specialization, workgroup_size),
        .size       = sizeof(std::uint32_t),
      },
      vk::SpecializationMapEntry {
        .constantID = 1U,
        .offset     = offsetof(downsweep_specialization, exclusive_flag),
        .size       = sizeof(vk::Bool32),
      },
    }};
    auto created_downsweep = create_compute_pipeline(
      context,
      "scan_downsweep.spv",
      3U,
      sizeof(scan_push),
      downsweep_entries,
      &specialization_values,
      sizeof(specialization_values));
    if (!created_downsweep) { return std::unexpected {created_downsweep.error()}; }
    downsweep_bundle = std::move(*created_downsweep);

    auto created_scatter = create_compute_pipeline(
      context,
      "scatter.spv",
      5U,
      sizeof(scatter_push),
      single_entry,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created_scatter) { return std::unexpected {created_scatter.error()}; }
    scatter_bundle = std::move(*created_scatter);

    std::array<vk::DescriptorBufferInfo, 2> predicate_buffers {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *flags->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_predicate =
      allocate_and_bind_descriptor_set(context, predicate_bundle->descriptor_set_layout, predicate_buffers);
    if (!allocated_predicate) { return std::unexpected {allocated_predicate.error()}; }
    predicate_set = std::move(*allocated_predicate);

    std::array<vk::DescriptorBufferInfo, 3> scan_buffers {{
      vk::DescriptorBufferInfo {.buffer = *flags->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *indices->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *scratch->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_upsweep =
      allocate_and_bind_descriptor_set(context, upsweep_bundle->descriptor_set_layout, scan_buffers);
    if (!allocated_upsweep) { return std::unexpected {allocated_upsweep.error()}; }
    upsweep_set = std::move(*allocated_upsweep);

    auto allocated_downsweep =
      allocate_and_bind_descriptor_set(context, downsweep_bundle->descriptor_set_layout, scan_buffers);
    if (!allocated_downsweep) { return std::unexpected {allocated_downsweep.error()}; }
    downsweep_set = std::move(*allocated_downsweep);

    std::array<vk::DescriptorBufferInfo, 5> scatter_buffers {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *destination->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *flags->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *indices->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *kept_count->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_scatter =
      allocate_and_bind_descriptor_set(context, scatter_bundle->descriptor_set_layout, scatter_buffers);
    if (!allocated_scatter) { return std::unexpected {allocated_scatter.error()}; }
    scatter_set = std::move(*allocated_scatter);

    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const predicate_push predicate_constants {.count = count, .first = 0U, .mask = Mask};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *predicate_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *predicate_bundle->pipeline_layout, 0U, *predicate_set, {});
    dispatch_elementwise_chunks(
      context,
      command_buffer,
      *predicate_bundle->pipeline_layout,
      count,
      predicate_constants);

    insert_compute_barrier(command_buffer);

    const scan_push scan_constants {.count = count, .identity = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *upsweep_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *upsweep_bundle->pipeline_layout, 0U, *upsweep_set, {});
    command_buffer.pushConstants<scan_push>(
      *upsweep_bundle->pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, scan_constants);
    command_buffer.dispatch(scan_groups, 1U, 1U);

    insert_compute_barrier(command_buffer);

    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *downsweep_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *downsweep_bundle->pipeline_layout, 0U, *downsweep_set, {});
    command_buffer.pushConstants<scan_push>(
      *downsweep_bundle->pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, scan_constants);
    command_buffer.dispatch(scan_groups, 1U, 1U);

    insert_compute_barrier(command_buffer);

    const scatter_push scatter_constants {.count = count, .first = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *scatter_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *scatter_bundle->pipeline_layout, 0U, *scatter_set, {});
    dispatch_elementwise_chunks(
      context,
      command_buffer,
      *scatter_bundle->pipeline_layout,
      count,
      scatter_constants);
  };

  if (options.validate)
  {
    const auto built = build_pipelines();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }

    const auto downloaded_count  = context.download_buffer<std::uint32_t>(*kept_count, 1UZ);
    const auto downloaded_values = context.download_buffer<std::uint32_t>(*destination, count);
    if (!downloaded_count || !downloaded_values)
    {
      return std::unexpected {!downloaded_count ? downloaded_count.error() : downloaded_values.error()};
    }

    std::vector<std::uint32_t> expected {};
    std::ranges::copy_if(
      host_source, std::back_inserter(expected), [](std::uint32_t value) -> bool {
        return (value & Mask) == 0U;
      });
    const bool valid =
      downloaded_count->size() == 1UZ &&
      downloaded_count->front() == expected.size() &&
      std::ranges::equal(std::span {*downloaded_values}.first(expected.size()), expected);
    report_validation_point(workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    partial_scratch_bytes,
    [] -> std::expected<void, benchmark_error> { return {}; },
    build_pipelines,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  const auto downloaded_count = context.download_buffer<std::uint32_t>(*kept_count, 1UZ);
  if (!downloaded_count) { return std::unexpected {downloaded_count.error()}; }
  const std::uint32_t kept = downloaded_count->empty() ? 0U : downloaded_count->front();
  const double algorithmic_bytes =
    4.0 * static_cast<double>(count) + 4.0 * static_cast<double>(kept);
  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    configuration,
    *timing,
    algorithmic_bytes,
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

auto
run_w8_normalise(
  const vulkan_context&                         context,
  float                                         timestamp_period_nanoseconds,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid)
  -> std::expected<void, benchmark_error>
{
  constexpr std::string_view workload {"w8_normalise"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 11U);
  auto source = context.upload_buffer<float>(host_source);
  auto total_buffer = context.create_buffer(
    sizeof(float),
    vk::BufferUsageFlagBits::eStorageBuffer,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto destination = context.create_buffer(
    static_cast<vk::DeviceSize>(count) * sizeof(float),
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  auto scratch = context.create_buffer(
    partial_scratch_bytes,
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (!source || !total_buffer || !destination || !scratch)
  {
    return std::unexpected {benchmark_error {"Failed to allocate normalise buffers"}};
  }

  const auto zero_status = context.zero_buffer(*scratch, partial_scratch_bytes);
  if (!zero_status) { return std::unexpected {zero_status.error()}; }

  struct reduce_push
  {
    std::uint32_t count {};
    float         identity {};
  };

  struct divide_push
  {
    std::uint32_t count {};
    std::uint32_t first {};
  };

  std::optional<compute_pipeline_bundle> reduce_bundle {};
  std::optional<compute_pipeline_bundle> divide_bundle {};
  vk::raii::DescriptorSet                reduce_set {nullptr};
  vk::raii::DescriptorSet                divide_set {nullptr};

  const std::uint32_t reduce_groups = compute_grid_stride_groups(count);

  const auto build_pipelines = [ & ] -> std::expected<bool, benchmark_error> {
    std::array<vk::SpecializationMapEntry, 1> single_entry {{
      vk::SpecializationMapEntry {.constantID = 0U, .offset = 0U, .size = sizeof(std::uint32_t)},
    }};

    auto created_reduce = create_compute_pipeline(
      context,
      "reduce_sum_float.spv",
      3U,
      sizeof(reduce_push),
      single_entry,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created_reduce) { return std::unexpected {created_reduce.error()}; }
    reduce_bundle = std::move(*created_reduce);

    auto created_divide = create_compute_pipeline(
      context,
      "divide_scalar.spv",
      3U,
      sizeof(divide_push),
      single_entry,
      &default_workgroup_size,
      sizeof(default_workgroup_size));
    if (!created_divide) { return std::unexpected {created_divide.error()}; }
    divide_bundle = std::move(*created_divide);

    std::array<vk::DescriptorBufferInfo, 3> reduce_buffers {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *total_buffer->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *scratch->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_reduce =
      allocate_and_bind_descriptor_set(context, reduce_bundle->descriptor_set_layout, reduce_buffers);
    if (!allocated_reduce) { return std::unexpected {allocated_reduce.error()}; }
    reduce_set = std::move(*allocated_reduce);

    std::array<vk::DescriptorBufferInfo, 3> divide_buffers {{
      vk::DescriptorBufferInfo {.buffer = *source->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *destination->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
      vk::DescriptorBufferInfo {.buffer = *total_buffer->buffer, .offset = 0ULL, .range = VK_WHOLE_SIZE},
    }};
    auto allocated_divide =
      allocate_and_bind_descriptor_set(context, divide_bundle->descriptor_set_layout, divide_buffers);
    if (!allocated_divide) { return std::unexpected {allocated_divide.error()}; }
    divide_set = std::move(*allocated_divide);

    return true;
  };

  const auto record = [ & ](const vk::raii::CommandBuffer& command_buffer) -> void {
    const reduce_push reduce_constants {.count = count, .identity = 0.0F};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *reduce_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *reduce_bundle->pipeline_layout, 0U, *reduce_set, {});
    command_buffer.pushConstants<reduce_push>(
      *reduce_bundle->pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0U, reduce_constants);
    command_buffer.dispatch(reduce_groups, 1U, 1U);

    insert_compute_barrier(command_buffer);

    const divide_push divide_constants {.count = count, .first = 0U};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, *divide_bundle->pipeline);
    command_buffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *divide_bundle->pipeline_layout, 0U, *divide_set, {});
    dispatch_elementwise_chunks(
      context,
      command_buffer,
      *divide_bundle->pipeline_layout,
      count,
      divide_constants);
  };

  if (options.validate)
  {
    const auto built = build_pipelines();
    if (!built) { return std::unexpected {built.error()}; }
    const auto status = execute_host_iteration(context, record);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download_buffer<float>(*destination, count);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }

    const long double reference_sum = std::reduce(
      host_source.begin(),
      host_source.end(),
      0.0L,
      [](long double accumulator, float value) -> long double {
        return accumulator + static_cast<long double>(value);
      });
    std::vector<float> expected(count);
    std::ranges::transform(
      host_source, expected.begin(), [ reference_sum ](float value) -> float {
        return static_cast<float>(static_cast<long double>(value) / reference_sum);
      });
    const bool valid = std::ranges::equal(
      *downloaded, expected, [](float actual, float target) -> bool {
        const float tolerance = 1.0e-5F * std::max(1.0e-7F, std::fabs(target));
        return std::fabs(actual - target) <= tolerance;
      });
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    context,
    timestamp_period_nanoseconds,
    options,
    partial_scratch_bytes,
    [] -> std::expected<void, benchmark_error> { return {}; },
    build_pipelines,
    record);
  if (!timing) { return std::unexpected {timing.error()}; }

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    *timing,
    12.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
  return {};
}

auto
report_status(const std::expected<void, benchmark_error>& status) -> bool
{
  if (!status) { std::cerr << std::format("{}\n", status.error().message); }
  return status.has_value();
}

} // namespace

auto
main(int argument_count, char** arguments) -> int
{
  const auto parsed_options =
    vkpp::benchmarks::parse_command_line(argument_count, arguments);
  if (!parsed_options) { return 1; }
  const auto& options = *parsed_options;

  auto context = vulkan_context::create(options.validate);
  if (!context)
  {
    std::cerr << std::format("Failed to initialize Vulkan context: {}\n", context.error().message);
    return 1;
  }

  const auto device_identity = query_device_identity(*context);

  std::vector<std::uint32_t> counts {};
  if (options.elements.has_value()) { counts.push_back(*options.elements); }
  else
  {
    counts.assign(
      vkpp::benchmarks::default_element_counts.begin(),
      vkpp::benchmarks::default_element_counts.end());
  }

  std::vector<vkpp::benchmarks::benchmark_row> rows {};
  bool                                         all_valid {true};

  for (const std::uint32_t count : counts)
  {
    std::optional<double> copy_ceiling_gigabytes_per_second {};
    if (
      !report_status(run_w1_copy(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w1_mul(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w2_reduce_sum(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w3_scan_sum(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w3_scan_sum(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        true,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w4_histogram_variant<256U>(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        "w4_histogram_256_uniform",
        "256_uniform",
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w4_histogram_variant<256U>(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        "w4_histogram_256_single",
        "256_single",
        true,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w4_histogram_variant<4'096U>(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        "w4_histogram_4096_uniform",
        "4096_uniform",
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w5_select<3U>(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        "w5_select_25",
        "25_percent",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w5_select<1U>(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        "w5_select_50",
        "50_percent",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)) ||
      !report_status(run_w8_normalise(
        *context,
        device_identity.timestamp_period_nanoseconds,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid)))
    {
      std::cerr << std::format("Benchmark execution failed at elements={}\n", count);
      return 1;
    }
  }

  if (options.validate)
  {
    return all_valid && context->validation_errors() == 0U ? 0 : 1;
  }

  const auto environment = build_environment_record(options, device_identity);
  std::string csv_output = vkpp::benchmarks::format_environment_comments(environment);
  std::ranges::for_each(
    rows, [ & ](const vkpp::benchmarks::benchmark_row& row) -> void {
      csv_output += vkpp::benchmarks::format_secondary_comment(row);
    });
  csv_output += vkpp::benchmarks::csv_header();
  csv_output += '\n';
  std::ranges::for_each(
    rows, [ & ](const vkpp::benchmarks::benchmark_row& row) -> void {
      csv_output += vkpp::benchmarks::format_csv_row(row);
      csv_output += '\n';
    });

  if (options.output_path.has_value())
  {
    std::ofstream output_file {*options.output_path, std::ios::binary};
    if (!output_file)
    {
      std::cerr << std::format("Failed to open output file: {}\n", *options.output_path);
      return 1;
    }
    output_file << csv_output;
    if (!output_file)
    {
      std::cerr << std::format("Failed to write output file: {}\n", *options.output_path);
      return 1;
    }
  }
  else
  {
    std::cout << csv_output;
  }
  return 0;
}
