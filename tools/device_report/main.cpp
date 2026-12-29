import std;
import vulkan;

import fiat;
import vkpp.capabilities;
import vkpp.gpu;

namespace
{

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
format_driver_version(std::uint32_t vendor_id, std::uint32_t raw_version)
  -> std::string
{
  if (vendor_id == 0x10'DEU)
  {
    const std::uint32_t major     = (raw_version >> 22U) & 0x3FFU;
    const std::uint32_t minor     = (raw_version >> 14) & 0xFFU;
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
descriptor_backend_name(vkpp::descriptor_table_backend backend)
  -> std::string_view
{
  switch (backend)
  {
  case vkpp::descriptor_table_backend::classic : return "classic";
  case vkpp::descriptor_table_backend::heap    : return "heap";
  }
  return "unknown";
}

auto
persistence_mode_name(vkpp::pipeline_persistence_mode mode) -> std::string_view
{
  switch (mode)
  {
  case vkpp::pipeline_persistence_mode::pipeline_cache :
    return "pipeline_cache";
  case vkpp::pipeline_persistence_mode::application_binary :
    return "application_binary";
  case vkpp::pipeline_persistence_mode::internal_binary :
    return "internal_binary";
  }
  return "unknown";
}

auto
collective_method_name(fiat::collective_method method) -> std::string_view
{
  switch (method)
  {
  case fiat::collective_method::workgroup : return "workgroup";
  case fiat::collective_method::subgroup  : return "subgroup";
  }
  return "unknown";
}

auto
scan_method_name(fiat::scan_method method) -> std::string_view
{
  switch (method)
  {
  case fiat::scan_method::reduce_then_scan : return "reduce_then_scan";
  case fiat::scan_method::chained_scan     : return "chained_scan";
  }
  return "unknown";
}

auto
compact_method_name(fiat::compact_method method) -> std::string_view
{
  switch (method)
  {
  case fiat::compact_method::fallback_chain    : return "fallback_chain";
  case fiat::compact_method::fused_single_pass : return "fused_single_pass";
  }
  return "unknown";
}

auto
format_subgroup_operations(vk::SubgroupFeatureFlags flags) -> std::string
{
  struct entry
  {
    vk::SubgroupFeatureFlagBits bit;
    std::string_view            name;
  };
  constexpr std::array entries {
    entry {vk::SubgroupFeatureFlagBits::eBasic, "basic"},
    entry {vk::SubgroupFeatureFlagBits::eVote, "vote"},
    entry {vk::SubgroupFeatureFlagBits::eArithmetic, "arithmetic"},
    entry {vk::SubgroupFeatureFlagBits::eBallot, "ballot"},
    entry {vk::SubgroupFeatureFlagBits::eShuffle, "shuffle"},
    entry {vk::SubgroupFeatureFlagBits::eShuffleRelative, "shuffle_relative"},
    entry {vk::SubgroupFeatureFlagBits::eClustered, "clustered"},
    entry {vk::SubgroupFeatureFlagBits::eQuad, "quad"},
    entry {vk::SubgroupFeatureFlagBits::ePartitionedNV, "partitioned"},
    entry {vk::SubgroupFeatureFlagBits::eRotate, "rotate"},
    entry {vk::SubgroupFeatureFlagBits::eRotateClustered, "rotate_clustered"},
  };
  auto joined =
    entries |
    std::views::filter([ flags ](const entry& item) -> bool {
      return (flags & item.bit) == item.bit;
    }) |
    std::views::transform(&entry::name) |
    std::views::join_with(std::string_view {" | "}) |
    std::ranges::to<std::string>();
  return joined.empty() ? "none" : joined;
}

void
print_vulkan_device_identity(const vkpp::gpu::context& context)
{
  const auto properties_chain =
    context.device()
      .physical_device()
      .getProperties2<
        vk::PhysicalDeviceProperties2,
        vk::PhysicalDeviceDriverProperties
      >();
  const auto& properties =
    properties_chain.get<vk::PhysicalDeviceProperties2>().properties;
  const auto& driver =
    properties_chain.get<vk::PhysicalDeviceDriverProperties>();

  std::println("Device Identity:");
  std::println("  device_name: {}", std::string_view {properties.deviceName});
  std::println("  vendor_id: {:#06x}", properties.vendorID);
  std::println("  device_id: {:#06x}", properties.deviceID);
  std::println(
    "  device_api_version: {}", format_api_version(properties.apiVersion));
  std::println(
    "  driver_version: {}",
    format_driver_version(properties.vendorID, properties.driverVersion));
  std::println("  driver_name: {}", std::string_view {driver.driverName});
  std::println("  driver_info: {}", std::string_view {driver.driverInfo});
}

auto
print_selected_capabilities(const vkpp::selected_device_capabilities& selected)
  -> void
{
  std::println("Selected Device Capabilities:");
  std::println("  profile_name: {}", selected.profile_name);
  std::println("  profile_index: {}", selected.profile_index);
  std::println(
    "  descriptor_backend: {}", descriptor_backend_name(selected.descriptor));
  std::println(
    "  pipeline_persistence: {}", persistence_mode_name(selected.pipeline));
  std::println(
    "  descriptor_heap_enabled: {}", selected.descriptor_heap_enabled);
  std::println(
    "  pipeline_binary_enabled: {}", selected.pipeline_binary_enabled);

  const auto& enabled = selected.enabled;
  std::println("Enabled Device Features:");
  std::println("  synchronization2: {}", enabled.synchronization2);
  std::println("  timeline_semaphore: {}", enabled.timeline_semaphore);
  std::println("  host_query_reset: {}", enabled.host_query_reset);
  std::println("  buffer_device_address: {}", enabled.buffer_device_address);
  std::println("  maintenance4: {}", enabled.maintenance4);
  std::println("  maintenance9: {}", enabled.maintenance9);
  std::println("  vulkan_memory_model: {}", enabled.vulkan_memory_model);
  std::println(
    "  zero_initialize_workgroup_memory: {}",
    enabled.zero_initialize_workgroup_memory);
  std::println("  subgroup_size_control: {}", enabled.subgroup_size_control);
  std::println(
    "  subgroup_extended_types: {}", enabled.subgroup_extended_types);
  std::println(
    "  subgroup_uniform_control_flow: {}",
    enabled.subgroup_uniform_control_flow);
  std::println("  maximal_reconvergence: {}", enabled.maximal_reconvergence);
  std::println("  subgroup_partitioned: {}", enabled.subgroup_partitioned);
  std::println("  cooperative_matrix: {}", enabled.cooperative_matrix);
  std::println("  integer_dot_product: {}", enabled.integer_dot_product);
  std::println("  int64_atomics: {}", enabled.int64_atomics);
  std::println("  float_atomics: {}", enabled.float_atomics);
  std::println("  float64: {}", enabled.float64);
  std::println("  float16: {}", enabled.float16);
  std::println(
    "  storage_buffer_16_bit_access: {}", enabled.storage_buffer_16_bit_access);
  std::println(
    "  workgroup_memory_explicit_layout: {}",
    enabled.workgroup_memory_explicit_layout);
}

auto
print_compute_capabilities(const vkpp::compute_capabilities& compute) -> void
{
  std::println("Compute Capabilities:");
  std::println("  subgroup_size: {}", compute.subgroup_size);
  std::println("  minimum_subgroup_size: {}", compute.minimum_subgroup_size);
  std::println("  maximum_subgroup_size: {}", compute.maximum_subgroup_size);
  std::println(
    "  maximum_workgroup_subgroups: {}", compute.maximum_workgroup_subgroups);
  std::println(
    "  subgroup_stages: {:#x}",
    static_cast<std::uint32_t>(compute.subgroup_stages));
  std::println(
    "  subgroup_operations: {:#x}",
    static_cast<std::uint32_t>(compute.subgroup_operations));
  std::println(
    "  subgroup_operations_names: {}",
    format_subgroup_operations(compute.subgroup_operations));
  std::println(
    "  required_subgroup_size_stages: {:#x}",
    static_cast<std::uint32_t>(compute.required_subgroup_size_stages));
  std::println("  subgroup_size_control: {}", compute.subgroup_size_control);
  std::println("  compute_full_subgroups: {}", compute.compute_full_subgroups);
  std::println(
    "  subgroup_extended_types: {}", compute.subgroup_extended_types);
  std::println(
    "  subgroup_uniform_control_flow: {}",
    compute.subgroup_uniform_control_flow);
  std::println("  maximal_reconvergence: {}", compute.maximal_reconvergence);
  std::println("  subgroup_partitioned: {}", compute.subgroup_partitioned);
  std::println("  cooperative_matrix: {}", compute.cooperative_matrix);
  std::println("  integer_dot_product: {}", compute.integer_dot_product);
  std::println("  buffer_int64_atomics: {}", compute.buffer_int64_atomics);
  std::println("  shared_int64_atomics: {}", compute.shared_int64_atomics);
  std::println(
    "  buffer_float32_atomic_add: {}", compute.buffer_float32_atomic_add);
  std::println(
    "  shared_float32_atomic_add: {}", compute.shared_float32_atomic_add);
  std::println(
    "  buffer_float32_atomic_minimum_maximum: {}",
    compute.buffer_float32_atomic_minimum_maximum);
  std::println(
    "  shared_float32_atomic_minimum_maximum: {}",
    compute.shared_float32_atomic_minimum_maximum);
  std::println(
    "  workgroup_memory_explicit_layout: {}",
    compute.workgroup_memory_explicit_layout);
  std::println("  shader_int64: {}", compute.shader_int64);
  std::println("  shader_float64: {}", compute.shader_float64);
  std::println("  shader_float16: {}", compute.shader_float16);
  std::println(
    "  storage_buffer_16_bit_access: {}", compute.storage_buffer_16_bit_access);
  std::println(
    "  maximum_shared_memory_size: {} bytes",
    compute.maximum_shared_memory_size);
  std::println(
    "  maximum_push_constants_size: {} bytes",
    compute.maximum_push_constants_size);
  std::println("  maximum_buffer_size: {} bytes", compute.maximum_buffer_size);
  std::println(
    "  maximum_workgroup_size: [{}, {}, {}]",
    compute.maximum_workgroup_size[ 0 ],
    compute.maximum_workgroup_size[ 1 ],
    compute.maximum_workgroup_size[ 2 ]);
  std::println("  timestamp_period: {:.6f} ns", compute.timestamp_period);
  std::println("  timestamp_valid_bits: {}", compute.timestamp_valid_bits);
  std::println("  maintenance9: {}", compute.maintenance9);
  std::println(
    "  cooperative_matrix_properties_count: {}",
    compute.cooperative_matrix_properties.size());
  std::ranges::for_each(
    compute.cooperative_matrix_properties,
    [](const vk::CooperativeMatrixPropertiesKHR& matrix) -> void {
      std::println(
        "    M={} N={} K={} A={} B={} C={} Result={} saturating={} scope={}",
        matrix.MSize,
        matrix.NSize,
        matrix.KSize,
        vk::to_string(matrix.AType),
        vk::to_string(matrix.BType),
        vk::to_string(matrix.CType),
        vk::to_string(matrix.ResultType),
        matrix.saturatingAccumulation,
        vk::to_string(matrix.scope));
    });
}

struct collective_path_row
{
  std::string_view    name {};
  fiat::skeleton_kind skeleton {};
  std::uint32_t       group_size {};
  std::uint32_t       buckets {};
};

auto
print_collective_paths(const vkpp::gpu::context& context) -> void
{
  const auto&             compute    = context.capabilities();
  const std::uint32_t     group_size = context.group_size();
  constexpr std::uint32_t partition_buckets {256U};
  const std::array        rows {
    collective_path_row {
      .name       = "reduce",
      .skeleton   = fiat::skeleton_kind::reduce,
      .group_size = group_size,
    },
    collective_path_row {
      .name       = "inclusive_scan",
      .skeleton   = fiat::skeleton_kind::inclusive_scan,
      .group_size = fiat::tile_group_size,
    },
    collective_path_row {
      .name       = "exclusive_scan",
      .skeleton   = fiat::skeleton_kind::exclusive_scan,
      .group_size = fiat::tile_group_size,
    },
    collective_path_row {
      .name       = "histogram",
      .skeleton   = fiat::skeleton_kind::histogram,
      .group_size = group_size,
      .buckets    = partition_buckets,
    },
    collective_path_row {
      .name       = "tile_histogram",
      .skeleton   = fiat::skeleton_kind::tile_histogram,
      .group_size = fiat::tile_group_size,
      .buckets    = partition_buckets,
    },
    collective_path_row {
      .name       = "stable_scatter",
      .skeleton   = fiat::skeleton_kind::stable_scatter,
      .group_size = fiat::tile_group_size,
      .buckets    = partition_buckets,
    },
    collective_path_row {
      .name       = "compact",
      .skeleton   = fiat::skeleton_kind::compact,
      .group_size = fiat::tile_group_size,
    },
  };
  std::println("Collective Path Selection (group_size = {}):", group_size);
  std::ranges::for_each(rows, [ & ](const collective_path_row& row) -> void {
    std::println(
      " {}: {}",
      row.name,
      collective_method_name(
        vkpp::gpu::select_collective_method(
          compute, row.group_size, row.skeleton, row.buckets)));
  });
}

auto
print_scan_method(const vkpp::gpu::context& context) -> void
{
  const auto& selected = context.device().selected_capabilities();
  std::println("Scan Method Selection:");
  std::println(
    "  scan_method: {}",
    scan_method_name(vkpp::gpu::select_scan_method(selected)));
  std::println(
    "  compact_method: {}",
    compact_method_name(vkpp::gpu::select_compact_method(selected)));
  std::println(
    "  chained_scan_spin_limit: {}", selected.chained_scan_spin_limit);
  std::println(
    "  chained_scan_minimum_items: {}", fiat::chained_scan_minimum_items);
  const std::array items_rows {8U, 16U, 32U};
  std::ranges::for_each(items_rows, [ & ](std::uint32_t items) -> void {
    std::println(
      "  scan_method (items {}): {}",
      items,
      scan_method_name(vkpp::gpu::select_scan_method(selected, items)));
  });
}

} // namespace

auto
main() -> int
{
  auto context = vkpp::gpu::context::create({
    .name              = "device_report",
    .enable_validation = false,
  });
  if (!context)
  {
    std::println(std::cerr, "Failed to create vkpp::gpu::context\n");
    return 1;
  }

  print_vulkan_device_identity(*context);
  print_selected_capabilities(context->device().selected_capabilities());
  print_compute_capabilities(context->capabilities());
  print_collective_paths(*context);
  print_scan_method(*context);
}
