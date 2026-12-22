#include "benchmark_statistics.hpp"

import std;
import vulkan;

import vkpp.capabilities;
import vkpp.diagnostics;
import vkpp.error;
import vkpp.gpu;
import fiat;

namespace
{

constexpr std::string_view technique_name {"vkpp"};
constexpr std::string_view level_name {"library"};
constexpr std::string_view default_configuration {"default"};
constexpr float            triad_scalar {3.0F};

struct queried_device_identity
{
  std::string device_name {};
  std::string driver_version {};
  std::string vulkan_api_version {};
};

struct point_timing_result
{
  vkpp::benchmarks::sample_summary                kernel_summary {};
  std::optional<vkpp::benchmarks::sample_summary> host_summary {};
  std::optional<double> pipeline_creation_nanoseconds {};
  std::uint64_t         workspace_bytes {};
};

constexpr fiat::graph_buffer<float> normalise_values_buffer {
  .identity            = 0UZ,
  .allocation_identity = 0UZ,
  .bytes               = 0UZ,
};

constexpr fiat::graph_buffer<float> normalise_total_buffer {
  .identity            = 1UZ,
  .allocation_identity = 1UZ,
  .bytes               = sizeof(float),
  .region              = fiat::graph_buffer_region::scratch,
  .initially_available = false,
};

constexpr fiat::graph_buffer<float> normalise_output_buffer {
  .identity            = 2UZ,
  .allocation_identity = 2UZ,
  .bytes               = 0UZ,
  .initially_available = false,
};

constexpr auto normalise_graph = fiat::make_graph(
  fiat::make_node(
    fiat::reduce(fiat::plus {}, 0.0F),
    normalise_values_buffer,
    normalise_total_buffer),
  fiat::make_node(
    fiat::transform_with<float>(fiat::divides {}),
    normalise_values_buffer,
    normalise_output_buffer,
    normalise_total_buffer));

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
query_device_identity(const vkpp::gpu::context& context)
  -> queried_device_identity
{
  const auto properties = context.device().physical_device().getProperties();
  return queried_device_identity {
    .device_name = std::string {std::string_view {properties.deviceName}},
    .driver_version =
      format_driver_version(properties.vendorID, properties.driverVersion),
    .vulkan_api_version = format_api_version(properties.apiVersion),
  };
}

auto
requirement_bytes(const vkpp::gpu::workspace_sizes& sizes) -> std::uint64_t
{
  return std::saturating_add(
    std::saturating_add(
      std::uint64_t {sizes.table_bytes}, std::uint64_t {sizes.ping_pong_bytes}),
    std::uint64_t {sizes.scratch_bytes});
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
  const vkpp::gpu::context&                     context,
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
    .timestamp_period_nanoseconds = context.capabilities().timestamp_period,
    .enabled_instance_layers      = std::move(enabled_layers),
    .enabled_instance_extensions  = std::move(enabled_extensions),
    .loader_layers_disable =
      vkpp::benchmarks::read_environment_variable("VK_LOADER_LAYERS_DISABLE"),
    .shader_disk_cache =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE"),
    .shader_disk_cache_path = vkpp::benchmarks::read_environment_variable(
      "__GL_SHADER_DISK_CACHE_PATH"),
    .compiler_version = compiler_version_string(),
    .vulkan_pp_commit = VKPP_BENCHMARK_VULKAN_PP_COMMIT,
    .fiat_commit      = VKPP_BENCHMARK_FIAT_COMMIT,
    .pass_index       = options.pass_index,
    .seed             = vkpp::benchmarks::default_seed,
    .specification_bandwidth_gigabytes_per_second =
      options.specification_bandwidth_gigabytes_per_second,
  };
}

template<class TimedCallable, class HostRunCallable, class ColdRunCallable>
auto
measure_point(
  const vkpp::benchmarks::command_line_options& options,
  std::uint64_t                                 workspace_bytes,
  TimedCallable&&                               run_timed_once,
  HostRunCallable&&                             run_host_once,
  ColdRunCallable&&                             run_cold_once)
  -> std::expected<point_timing_result, vkpp::error_t>
{
  constexpr bool measures_host =
    !std::same_as<std::remove_cvref_t<HostRunCallable>, std::nullopt_t>;
  constexpr bool measures_cold =
    !std::same_as<std::remove_cvref_t<ColdRunCallable>, std::nullopt_t>;

  std::optional<double> cold_first_run_nanoseconds {};
  if constexpr (measures_cold)
  {
    const auto cold_first_run = run_cold_once();
    if (!cold_first_run) { return std::unexpected {cold_first_run.error()}; }
    cold_first_run_nanoseconds = *cold_first_run;
  }

  for (const auto _ : std::views::indices(options.warmup_iterations))
  {
    if (const auto sample = run_timed_once(); !sample)
    {
      return std::unexpected {sample.error()};
    }
  }

  std::vector<double> kernel_samples(options.timed_iterations);
  for (auto& sample_nanoseconds : kernel_samples)
  {
    const auto sample = run_timed_once();
    if (!sample) { return std::unexpected {sample.error()}; }
    sample_nanoseconds = sample->count();
  }
  const auto kernel_summary =
    vkpp::benchmarks::summarize_samples(kernel_samples);
  if (!kernel_summary)
  {
    return std::unexpected {
      vkpp::make_app_error(vkpp::app_error_code::invalid_state),
    };
  }

  std::optional<vkpp::benchmarks::sample_summary> host_summary {};
  if constexpr (measures_host)
  {
    for (const auto _ : std::views::indices(options.warmup_iterations))
    {
      if (const auto status = run_timed_once(); !status)
      {
        return std::unexpected {status.error()};
      }
    }

    std::vector<double> host_samples(options.timed_iterations);
    for (auto& sample_nanoseconds : host_samples)
    {
      const auto start_time = std::chrono::steady_clock::now();
      const auto status     = run_host_once();
      const auto stop_time  = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      sample_nanoseconds =
        std::chrono::duration<double, std::nano> {stop_time - start_time}
          .count();
    }
    host_summary = vkpp::benchmarks::summarize_samples(host_samples);
  }

  std::optional<double> pipeline_creation_nanoseconds {};
  if (cold_first_run_nanoseconds.has_value() && host_summary.has_value())
  {
    pipeline_creation_nanoseconds = std::max(
      0.0, *cold_first_run_nanoseconds - host_summary->median_nanoseconds);
  }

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
  std::optional<double> copy_ceiling_gigabytes_per_second,
  double                specification_bandwidth_gigabytes_per_second)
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
          100.0 * effective_bandwidth /
          specification_bandwidth_gigabytes_per_second,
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
      .pipeline_creation_nanoseconds = timing.pipeline_creation_nanoseconds,
      .workspace_bytes               = timing.workspace_bytes,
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
run_w1_copy(
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>& copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view workload {"w1_copy"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 0U);
  auto source      = context.upload<float>(host_source);
  auto destination = context.upload<float>(host_source);
  if (!source || !destination)
  {
    return std::unexpected {
      !source ? source.error() : destination.error(),
    };
  }

  const auto stage = fiat::transform([](auto& value) -> auto { return value; });
  const auto computation = *source | stage;
  const auto sizes = vkpp::gpu::workspace_requirements(context, computation);
  const auto workspace_bytes = requirement_bytes(sizes);

  if (options.validate)
  {
    const auto status = vkpp::gpu::run(context, computation, *destination);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download(*destination);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }
    const bool valid = std::ranges::equal(
      *downloaded,
      host_source,
      {},
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      },
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      });
    report_validation_point(
      workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(context, computation, *destination);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return vkpp::gpu::run(context, computation, *destination);
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_source      = cold_context->upload<float>(host_source);
      auto cold_destination = cold_context->allocate<float>(count);
      if (!cold_source || !cold_destination)
      {
        return std::unexpected {
          !cold_source ? cold_source.error() : cold_destination.error(),
        };
      }
      const auto cold_computation = *cold_source | stage;
      const auto start_time       = std::chrono::steady_clock::now();
      const auto status =
        vkpp::gpu::run(*cold_context, cold_computation, *cold_destination);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view workload {"w1_mul"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  constexpr float scalar {3.0F};
  const auto      host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 1U);
  auto source      = context.upload<float>(host_source);
  auto destination = context.allocate<float>(count);
  if (!source || !destination)
  {
    return std::unexpected {
      !source ? source.error() : destination.error(),
    };
  }

  const auto stage = fiat::transform(
    [](auto& value, auto factor) -> auto { return value * factor; }, scalar);
  const auto computation = *source | stage;
  const auto workspace_bytes =
    requirement_bytes(vkpp::gpu::workspace_requirements(context, computation));

  if (options.validate)
  {
    const auto status = vkpp::gpu::run(context, computation, *destination);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download(*destination);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }
    std::vector<float> expected(count);
    std::ranges::transform(
      host_source, expected.begin(), [](float value) -> float {
        return scalar * value;
      });
    const bool valid = std::ranges::equal(
      *downloaded,
      expected,
      {},
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      },
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      });
    report_validation_point(
      workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(context, computation, *destination);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return vkpp::gpu::run(context, computation, *destination);
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_source      = cold_context->upload<float>(host_source);
      auto cold_destination = cold_context->allocate<float>(count);
      if (!cold_source || !cold_destination)
      {
        return std::unexpected {
          !cold_source ? cold_source.error() : cold_destination.error(),
        };
      }
      const auto cold_computation = *cold_source | stage;
      const auto start_time       = std::chrono::steady_clock::now();
      const auto status =
        vkpp::gpu::run(*cold_context, cold_computation, *cold_destination);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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

[[nodiscard]]
constexpr
auto
float_bits(float value) noexcept -> std::uint32_t
{ return std::bit_cast<std::uint32_t>(value); }

template<class Callable, class Reference, class... Arguments>
auto
run_elementwise_zip_transform(
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid,
  Callable                                      callable,
  Reference                                     reference,
  Arguments... arguments) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto first_host = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 2U);
  const auto second_host = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 3U);
  auto first       = context.upload<float>(first_host);
  auto second      = context.upload<float>(second_host);
  auto destination = context.allocate<float>(count);
  if (!first || !second || !destination)
  {
    return std::unexpected {
      !first ? first.error()
      : !second
        ? second.error()
        : destination.error(),
    };
  }

  const auto computation =
    vkpp::gpu::zip_transform(callable, *first, *second, arguments...);
  const auto workspace_bytes =
    requirement_bytes(vkpp::gpu::workspace_requirements(context, computation));

  if (options.validate)
  {
    const auto status = vkpp::gpu::run(context, computation, *destination);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download(*destination);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }
    const bool valid = std::ranges::equal(
      *downloaded,
      std::views::zip_transform(reference, first_host, second_host),
      {},
      float_bits,
      float_bits);
    report_validation_point(
      workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(context, computation, *destination);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return vkpp::gpu::run(context, computation, *destination);
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_first       = cold_context->upload<float>(first_host);
      auto cold_second      = cold_context->upload<float>(second_host);
      auto cold_destination = cold_context->allocate<float>(count);
      if (!cold_first || !cold_second || !cold_destination)
      {
        return std::unexpected {
          !cold_first ? cold_first.error()
          : !cold_second
            ? cold_second.error()
            : cold_destination.error(),
        };
      }
      const auto cold_computation = vkpp::gpu::zip_transform(
        callable, *cold_first, *cold_second, arguments...);
      const auto start_time = std::chrono::steady_clock::now();
      const auto status =
        vkpp::gpu::run(*cold_context, cold_computation, *cold_destination);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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
run_w2_reduce_sum(
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view workload {"w2_reduce_sum"};
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_raw_uint32(
    count, vkpp::benchmarks::default_seed, 8U);
  auto source = context.upload<std::uint32_t>(host_source);
  if (!source) { return std::unexpected {source.error()}; }

  const auto computation = *source | fiat::reduce(fiat::plus {}, 0U);
  const auto sizes = vkpp::gpu::workspace_requirements(context, computation);
  const auto workspace_bytes = requirement_bytes(sizes);
  auto       workspace       = context.allocate_workspace(sizes);
  if (!workspace) { return std::unexpected {workspace.error()}; }

  if (options.validate)
  {
    const auto gpu_sum = vkpp::gpu::run(context, computation, *workspace);
    if (!gpu_sum) { return std::unexpected {gpu_sum.error()}; }
    const std::uint32_t reference =
      std::reduce(host_source.begin(), host_source.end(), 0U);
    const bool valid = (*gpu_sum == reference);
    report_validation_point(
      workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(context, computation, *workspace);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return vkpp::gpu::run(context, computation, *workspace)
        .transform([](std::uint32_t) -> void {});
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_source = cold_context->upload<std::uint32_t>(host_source);
      if (!cold_source) { return std::unexpected {cold_source.error()}; }
      const auto cold_computation =
        *cold_source | fiat::reduce(fiat::plus {}, 0U);
      auto cold_workspace = cold_context->allocate_workspace(
        vkpp::gpu::workspace_requirements(*cold_context, cold_computation));
      if (!cold_workspace) { return std::unexpected {cold_workspace.error()}; }
      const auto start_time = std::chrono::steady_clock::now();
      const auto status =
        vkpp::gpu::run(*cold_context, cold_computation, *cold_workspace);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  bool                                          exclusive,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  const std::string_view workload =
    exclusive ? "w3_scan_exclusive" : "w3_scan_inclusive";
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_raw_uint32(
    count, vkpp::benchmarks::default_seed, 9U);
  auto source      = context.upload<std::uint32_t>(host_source);
  auto destination = context.allocate<std::uint32_t>(count);
  if (!source || !destination)
  {
    return std::unexpected {
      !source ? source.error() : destination.error(),
    };
  }

  auto execute_scan =
    [ & ](
      vkpp::gpu::context&                     target_context,
      vkpp::gpu::device_array<std::uint32_t>& input_array,
      vkpp::gpu::device_array<std::uint32_t>& output_array,
      vkpp::gpu::workspace&                   target_workspace)
    -> std::expected<void, vkpp::error_t> {
    if (exclusive)
    {
      return vkpp::gpu::run(
        target_context,
        input_array | fiat::exclusive_scan(fiat::plus {}, 0U),
        output_array,
        target_workspace);
    }
    return vkpp::gpu::run(
      target_context,
      input_array | fiat::inclusive_scan(fiat::plus {}, 0U),
      output_array,
      target_workspace);
  };

  auto timed_scan =
    [ & ](
      vkpp::gpu::context&                     target_context,
      vkpp::gpu::device_array<std::uint32_t>& input_array,
      vkpp::gpu::device_array<std::uint32_t>& output_array,
      vkpp::gpu::workspace&                   target_workspace)
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
    if (exclusive)
    {
      return vkpp::gpu::timed(
        target_context,
        input_array | fiat::exclusive_scan(fiat::plus {}, 0U),
        output_array,
        target_workspace);
    }
    return vkpp::gpu::timed(
      target_context,
      input_array | fiat::inclusive_scan(fiat::plus {}, 0U),
      output_array,
      target_workspace);
  };

  const auto sizes =
    exclusive
      ? vkpp::gpu::workspace_requirements(
          context, *source | fiat::exclusive_scan(fiat::plus {}, 0U))
      : vkpp::gpu::workspace_requirements(
          context, *source | fiat::inclusive_scan(fiat::plus {}, 0U));
  const auto workspace_bytes = requirement_bytes(sizes);
  auto       workspace       = context.allocate_workspace(sizes);
  if (!workspace) { return std::unexpected {workspace.error()}; }

  if (options.validate)
  {
    const auto status =
      execute_scan(context, *source, *destination, *workspace);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download(*destination);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }
    std::vector<std::uint32_t> expected(count);
    if (exclusive)
    {
      std::exclusive_scan(
        host_source.begin(), host_source.end(), expected.begin(), 0U);
    }
    else
    {
      std::inclusive_scan(
        host_source.begin(), host_source.end(), expected.begin());
    }
    const bool valid = std::ranges::equal(*downloaded, expected);
    report_validation_point(
      workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return timed_scan(context, *source, *destination, *workspace);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return execute_scan(context, *source, *destination, *workspace);
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_source      = cold_context->upload<std::uint32_t>(host_source);
      auto cold_destination = cold_context->allocate<std::uint32_t>(count);
      if (!cold_source || !cold_destination)
      {
        return std::unexpected {
          !cold_source ? cold_source.error() : cold_destination.error(),
        };
      }
      auto cold_workspace = cold_context->allocate_workspace(sizes);
      if (!cold_workspace) { return std::unexpected {cold_workspace.error()}; }
      const auto start_time = std::chrono::steady_clock::now();
      const auto status     = execute_scan(
        *cold_context, *cold_source, *cold_destination, *cold_workspace);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::string_view                              configuration,
  bool                                          single_value,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source =
    single_value
      ? vkpp::benchmarks::generate_constant_uint32(count, 42U)
      : vkpp::benchmarks::generate_uniform_buckets_uint32(
          count, Buckets, vkpp::benchmarks::default_seed);
  auto source           = context.upload<std::uint32_t>(host_source);
  auto histogram_output = context.allocate<std::uint32_t>(Buckets);
  if (!source || !histogram_output)
  {
    return std::unexpected {
      !source ? source.error() : histogram_output.error(),
    };
  }

  const auto computation =
    *source | fiat::histogram<Buckets>(fiat::identity {});
  const auto workspace_bytes =
    requirement_bytes(vkpp::gpu::workspace_requirements(context, computation));

  if (options.validate)
  {
    const auto status = vkpp::gpu::run(context, computation, *histogram_output);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download(*histogram_output);
    if (!downloaded) { return std::unexpected {downloaded.error()}; }
    std::vector<std::uint32_t> expected(Buckets, 0U);
    std::ranges::for_each(host_source, [ & ](std::uint32_t bucket) -> void {
      ++expected[ bucket ];
    });
    const bool valid = std::ranges::equal(*downloaded, expected);
    report_validation_point(
      workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(context, computation, *histogram_output);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return vkpp::gpu::run(context, computation, *histogram_output);
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_source = cold_context->upload<std::uint32_t>(host_source);
      auto cold_output = cold_context->allocate<std::uint32_t>(Buckets);
      if (!cold_source || !cold_output)
      {
        return std::unexpected {
          !cold_source ? cold_source.error() : cold_output.error(),
        };
      }
      const auto cold_computation =
        *cold_source | fiat::histogram<Buckets>(fiat::identity {});
      const auto start_time = std::chrono::steady_clock::now();
      const auto status =
        vkpp::gpu::run(*cold_context, cold_computation, *cold_output);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::string_view                              configuration,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_raw_uint32(
    count, vkpp::benchmarks::default_seed, 10U);
  auto source = context.upload<std::uint32_t>(host_source);
  if (!source) { return std::unexpected {source.error()}; }

  const auto computation =
    *source |
    vkpp::gpu::select(
      [](const fiat::value<std::uint32_t>& value) -> fiat::value<bool> {
        return (value & Mask) == 0U;
      });

  if (options.validate)
  {
    auto result = vkpp::gpu::run(context, computation);
    if (!result) { return std::unexpected {result.error()}; }
    const auto downloaded_count = context.download(result->count);
    if (!downloaded_count)
    {
      return std::unexpected {downloaded_count.error()};
    }
    const auto downloaded_values = context.download(result->values);
    if (!downloaded_values)
    {
      return std::unexpected {downloaded_values.error()};
    }
    std::vector<std::uint32_t> expected {};
    std::ranges::copy_if(
      host_source,
      std::back_inserter(expected),
      [](std::uint32_t value) -> bool { return (value & Mask) == 0U; });
    const bool valid =
      downloaded_count->size() == 1UZ &&
      downloaded_count->front() == expected.size() &&
      std::ranges::equal(
        std::span {*downloaded_values}.first(expected.size()), expected);
    report_validation_point(
      workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  auto       flags      = context.allocate<std::uint32_t>(count);
  auto       indices    = context.allocate<std::uint32_t>(count);
  auto       values     = context.allocate<std::uint32_t>(count);
  auto       kept_count = context.allocate<std::uint32_t>(1U);
  const auto sizes      = vkpp::gpu::workspace_requirements(
    context, *flags | fiat::exclusive_scan(fiat::plus {}, 0U));
  auto workspace = context.allocate_workspace(sizes);
  if (!flags) { return std::unexpected {flags.error()}; }
  if (!indices) { return std::unexpected {indices.error()}; }
  if (!values) { return std::unexpected {values.error()}; }
  if (!kept_count) { return std::unexpected {kept_count.error()}; }
  if (!workspace) { return std::unexpected {workspace.error()}; }
  vkpp::gpu::compacted<std::uint32_t> output {
    .values = std::move(*values),
    .count  = std::move(*kept_count),
  };

  const auto timing = measure_point(
    options,
    requirement_bytes(sizes),
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(
        context, computation, *flags, *indices, output, *workspace);
    },
    std::nullopt,
    std::nullopt);
  if (!timing) { return std::unexpected {timing.error()}; }

  const auto downloaded_count = context.download(output.count);
  if (!downloaded_count) { return std::unexpected {downloaded_count.error()}; }
  const std::uint32_t kept =
    downloaded_count->empty() ? 0U : downloaded_count->front();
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
  vkpp::gpu::context&                           context,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool& all_valid) -> std::expected<void, vkpp::error_t>
{
  constexpr std::string_view workload {"w8_normalise"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return {}; }

  const auto host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 11U);
  auto source      = context.upload<float>(host_source);
  auto destination = context.allocate<float>(count);
  if (!source || !destination)
  {
    return std::unexpected {
      !source ? source.error() : destination.error(),
    };
  }

  constexpr auto graph_builder = [] -> auto { return normalise_graph; };
  const auto     sizes         = vkpp::gpu::workspace_requirements(
    context, graph_builder, *source, *destination);
  const auto workspace_bytes = requirement_bytes(sizes);
  auto       workspace       = context.allocate_workspace(sizes);
  if (!workspace) { return std::unexpected {workspace.error()}; }

  if (options.validate)
  {
    const auto status =
      vkpp::gpu::run(context, graph_builder, *workspace, *source, *destination);
    if (!status) { return std::unexpected {status.error()}; }
    const auto downloaded = context.download(*destination);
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
        return static_cast<float>(
          static_cast<long double>(value) / reference_sum);
      });
    const bool valid = std::ranges::equal(
      *downloaded, expected, [](float actual, float target) -> bool {
        const float tolerance = 1.0e-5F * std::max(1.0e-7F, std::fabs(target));
        return std::fabs(actual - target) <= tolerance;
      });
    report_validation_point(
      workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return {};
  }

  const auto timing = measure_point(
    options,
    workspace_bytes,
    [ & ]
    -> std::expected<std::chrono::duration<double, std::nano>, vkpp::error_t> {
      return vkpp::gpu::timed(
        context, graph_builder, *workspace, *source, *destination);
    },
    [ & ] -> std::expected<void, vkpp::error_t> {
      return vkpp::gpu::run(
        context, graph_builder, *workspace, *source, *destination);
    },
    [ & ] -> std::expected<double, vkpp::error_t> {
      auto cold_context = vkpp::gpu::context::create({
        .name              = "benchmark_vkpp_cold",
        .enable_validation = false,
      });
      if (!cold_context) { return std::unexpected {cold_context.error()}; }
      auto cold_source      = cold_context->upload<float>(host_source);
      auto cold_destination = cold_context->allocate<float>(count);
      if (!cold_source || !cold_destination)
      {
        return std::unexpected {
          !cold_source ? cold_source.error() : cold_destination.error(),
        };
      }
      auto cold_workspace = cold_context->allocate_workspace(sizes);
      if (!cold_workspace) { return std::unexpected {cold_workspace.error()}; }
      const auto start_time = std::chrono::steady_clock::now();
      const auto status     = vkpp::gpu::run(
        *cold_context,
        graph_builder,
        *cold_workspace,
        *cold_source,
        *cold_destination);
      const auto stop_time = std::chrono::steady_clock::now();
      if (!status) { return std::unexpected {status.error()}; }
      return std::chrono::duration<double, std::nano> {stop_time - start_time}
        .count();
    });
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

} // namespace

auto
main(int argument_count, char** arguments) -> int
{
  const auto parsed_options =
    vkpp::benchmarks::parse_command_line(argument_count, arguments);
  if (!parsed_options) { return 1; }
  const auto& options = *parsed_options;

  std::array<vkpp::diagnostic_record, 64> diagnostic_storage {};
  vkpp::diagnostic_buffer                 diagnostics {
    diagnostic_storage,
    options.validate
      ? vkpp::diagnostic_severity::warning
      : vkpp::diagnostic_severity::off,
  };

  auto context = vkpp::gpu::context::create({
    .name              = "benchmark_vkpp",
    .enable_validation = options.validate,
    .diagnostics =
      options.validate
        ? std::optional<vkpp::diagnostic_buffer&> {diagnostics}
        : std::nullopt,
  });
  if (!context)
  {
    std::cerr << "Failed to create vkpp::gpu::context\n";
    return 1;
  }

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
      !run_w1_copy(
        *context,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w1_mul(
        *context,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_elementwise_zip_transform(
        *context,
        options,
        count,
        "elementwise_add",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid,
        [](auto& first, auto& second) -> auto { return first + second; },
        [](float first, float second) -> float { return first + second; }) ||
      !run_elementwise_zip_transform(
        *context,
        options,
        count,
        "elementwise_triad",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid,
        [](auto& base, auto& scaled, auto factor) -> auto {
          return base + factor * scaled;
        },
        [](float base, float scaled) -> float {
          return base + triad_scalar * scaled;
        },
        triad_scalar) ||
      !run_w2_reduce_sum(
        *context,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w3_scan_sum(
        *context,
        options,
        count,
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w3_scan_sum(
        *context,
        options,
        count,
        true,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w4_histogram_variant<256U>(
        *context,
        options,
        count,
        "w4_histogram_256_uniform",
        "256_uniform",
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w4_histogram_variant<256U>(
        *context,
        options,
        count,
        "w4_histogram_256_single",
        "256_single",
        true,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w4_histogram_variant<4'096U>(
        *context,
        options,
        count,
        "w4_histogram_4096_uniform",
        "4096_uniform",
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w5_select<3U>(
        *context,
        options,
        count,
        "w5_select_25",
        "25_percent",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w5_select<1U>(
        *context,
        options,
        count,
        "w5_select_50",
        "50_percent",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid) ||
      !run_w8_normalise(
        *context,
        options,
        count,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid))
    {
      std::cerr << std::format(
        "Benchmark execution failed at elements={}\n", count);
      return 1;
    }
  }

  if (options.validate)
  {
    std::ranges::for_each(
      std::span {diagnostic_storage}.first(
        std::min(diagnostics.size(), diagnostic_storage.size())),
      [](const vkpp::diagnostic_record& record) -> void {
        std::println(
          "diagnostic: {}",
          std::string_view {record.text.data(), record.text_size});
      });
    return all_valid && diagnostics.size() == 0UZ ? 0 : 1;
  }

  const auto environment = build_environment_record(
    *context, options, query_device_identity(*context));
  std::string csv_output =
    vkpp::benchmarks::format_environment_comments(environment);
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
      std::println(
        std::cerr, "Failed to open output file: {}\n", *options.output_path);
      return 1;
    }
    output_file << csv_output;
    if (!output_file)
    {
      std::println(
        std::cerr, "Failed to write output file: {}\n", *options.output_path);
      return 1;
    }
  }
  else
  {
    std::println("{}", csv_output);
  }
}
