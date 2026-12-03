// Standalone benchmark_sycl executable implementing the 11 B0.1 workloads via SYCL 2020.
#include "benchmark_statistics.hpp"
#include "harness.hpp"
#include "kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace
{

constexpr std::string_view technique_name {"sycl_kernels"};
constexpr std::string_view level_name {"kernel"};
constexpr std::string_view default_configuration {"default"};

using vkpp::benchmarks::sycl_harness::benchmark_error;
using vkpp::benchmarks::sycl_harness::device_buffer;
using vkpp::benchmarks::sycl_harness::elapsed_event_nanoseconds;
using vkpp::benchmarks::sycl_harness::execution_environment;
using vkpp::benchmarks::sycl_harness::fail;
using vkpp::benchmarks::sycl_harness::measure_point;
using vkpp::benchmarks::sycl_harness::point_timing_result;
using vkpp::benchmarks::sycl_harness::raw_device_buffer;

auto compiler_version_string() -> std::string
{
#if defined(__ACPP_VERSION_MAJOR__) && defined(__ACPP_VERSION_MINOR__) && defined(__ACPP_VERSION_PATCH__)
  const std::string runtime_part = std::format(
    "AdaptiveCpp {}.{}.{}",
    __ACPP_VERSION_MAJOR__,
    __ACPP_VERSION_MINOR__,
    __ACPP_VERSION_PATCH__);
#else
  const std::string runtime_part {"AdaptiveCpp"};
#endif

#if defined(__clang__)
  return std::format(
    "{} (Clang {}.{}.{}, target=generic)",
    runtime_part,
    __clang_major__,
    __clang_minor__,
    __clang_patchlevel__);
#elif defined(__GNUC__)
  return std::format(
    "{} (GCC {}.{}.{}, target=generic)",
    runtime_part,
    __GNUC__,
    __GNUC_MINOR__,
    __GNUC_PATCHLEVEL__);
#else
  return std::format("{} (target=generic)", runtime_part);
#endif
}

auto build_environment_record(
  const execution_environment&                  environment,
  const vkpp::benchmarks::command_line_options& options) -> vkpp::benchmarks::environment_record
{
  const sycl::device& device = environment.device();
  return vkpp::benchmarks::environment_record {
    .device_name    = device.get_info<sycl::info::device::name>(),
    .driver_version = device.get_info<sycl::info::device::driver_version>(),
    .vulkan_api_version =
      std::format(
        "sycl_backend={}",
        device.get_platform().get_info<sycl::info::platform::name>()),
    .timestamp_period_nanoseconds = 0.0F,
    .enabled_instance_layers      = {},
    .enabled_instance_extensions  = {},
    .loader_layers_disable =
      vkpp::benchmarks::read_environment_variable("VK_LOADER_LAYERS_DISABLE"),
    .shader_disk_cache =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE"),
    .shader_disk_cache_path =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE_PATH"),
    .compiler_version = compiler_version_string(),
    .vulkan_pp_commit = "not_applicable",
    .fiat_commit      = "not_applicable",
    .pass_index       = options.pass_index,
    .seed             = vkpp::benchmarks::default_seed,
    .specification_bandwidth_gigabytes_per_second =
      options.specification_bandwidth_gigabytes_per_second,
  };
}

auto parse_arguments_with_technique(int argument_count, char** arguments)
  -> vkpp::benchmarks::command_line_options
{
  const std::span<char*> raw_arguments {arguments, static_cast<std::size_t>(argument_count)};
  std::vector<char*>     filtered_arguments {raw_arguments.begin(), raw_arguments.end()};

  const auto first_option =
    filtered_arguments.empty() ? filtered_arguments.end() : std::next(filtered_arguments.begin());
  const auto technique_option = std::find_if(
    first_option, filtered_arguments.end(), [](const char* argument) -> bool {
      return std::string_view {argument} == "--technique";
    });
  if (technique_option != filtered_arguments.end())
  {
    const auto technique_value_option = std::next(technique_option);
    if (technique_value_option == filtered_arguments.end())
    {
      fail("Missing value for option --technique");
    }
    const std::string_view technique_value {*technique_value_option};
    if (technique_value != technique_name)
    {
      fail(std::format(
        "Unsupported --technique value: {} (expected {})", technique_value, technique_name));
    }
    filtered_arguments.erase(technique_option, std::next(technique_value_option));
  }

  const auto parsed = vkpp::benchmarks::parse_command_line(
    static_cast<int>(filtered_arguments.size()), filtered_arguments.data());
  if (!parsed.has_value())
  {
    fail("Failed to parse command line options");
  }
  return *parsed;
}

auto append_timing_row(
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  std::string_view                              workload,
  std::string_view                              element_type,
  std::uint32_t                                 elements,
  std::string_view                              configuration,
  const point_timing_result&                    timing,
  double                                        algorithmic_bytes,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  double                                        specification_bandwidth_gigabytes_per_second)
  -> void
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

  rows.push_back(vkpp::benchmarks::benchmark_row {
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
    .end_to_end_median_nanoseconds = timing.host_summary.has_value()
                                       ? std::optional<double> {
                                           timing.host_summary->median_nanoseconds,
                                         }
                                       : std::nullopt,
    .effective_bandwidth_gigabytes_per_second = effective_bandwidth,
    .percent_of_copy_ceiling                  = percent_of_copy_ceiling,
    .percent_of_specification_peak            = percent_of_specification_peak,
    .valid                                    = true,
    .pipeline_creation_nanoseconds = timing.pipeline_creation_nanoseconds,
    .workspace_bytes               = timing.workspace_bytes,
  });
}

auto should_run_workload(
  const vkpp::benchmarks::command_line_options& options,
  std::string_view                              workload) -> bool
{
  return !options.workload.has_value() || *options.workload == workload;
}

auto report_validation_point(
  std::string_view workload,
  std::string_view element_type,
  std::uint32_t    elements,
  std::string_view configuration,
  bool             valid) -> void
{
  std::cout << std::format(
    "[{}] {},{},{},{}: valid={}\n",
    technique_name,
    workload,
    element_type,
    elements,
    configuration,
    valid ? 1 : 0);
}

auto run_w1_copy(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>&                        copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  constexpr std::string_view workload {"w1_copy"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  const auto host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 0U);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<float> source {queue, count};
  device_buffer<float> destination {queue, count};
  source.upload(queue, host_source);
  destination.fill_zero(queue);

  if (options.validate)
  {
    (void)vkpp::benchmarks::sycl_kernels::submit_transform_copy(
      queue, source.data(), destination.data(), count);
    queue.wait_and_throw();
    const auto downloaded = destination.download(queue);
    const bool valid      = std::ranges::equal(
      downloaded,
      host_source,
      {},
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); },
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); });
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    environment,
    options,
    std::uint64_t {0},
    [](sycl::queue&) -> void {},
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event kernel_event = vkpp::benchmarks::sycl_kernels::submit_transform_copy(
        active_queue, source.data(), destination.data(), count);
      kernel_event.wait_and_throw();
      return elapsed_event_nanoseconds({kernel_event});
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_transform_copy(
        active_queue, source.data(), destination.data(), count);
    });

  const double algorithmic_bytes = 8.0 * static_cast<double>(count);
  copy_ceiling_gigabytes_per_second =
    vkpp::benchmarks::compute_effective_bandwidth_gigabytes_per_second(
      algorithmic_bytes, timing.kernel_summary.median_nanoseconds);
  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    algorithmic_bytes,
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto run_w1_mul(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  constexpr std::string_view workload {"w1_mul"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  constexpr float scalar {3.0F};
  const auto      host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 1U);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<float> source {queue, count};
  device_buffer<float> destination {queue, count};
  source.upload(queue, host_source);

  if (options.validate)
  {
    (void)vkpp::benchmarks::sycl_kernels::submit_transform_multiply(
      queue, source.data(), destination.data(), scalar, count);
    queue.wait_and_throw();
    const auto         downloaded = destination.download(queue);
    std::vector<float> expected(count);
    std::ranges::transform(host_source, expected.begin(), [](float value) -> float {
      return scalar * value;
    });
    const bool valid = std::ranges::equal(
      downloaded,
      expected,
      {},
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); },
      [](float value) -> std::uint32_t { return std::bit_cast<std::uint32_t>(value); });
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    environment,
    options,
    std::uint64_t {0},
    [](sycl::queue&) -> void {},
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event kernel_event =
        vkpp::benchmarks::sycl_kernels::submit_transform_multiply(
          active_queue, source.data(), destination.data(), scalar, count);
      kernel_event.wait_and_throw();
      return elapsed_event_nanoseconds({kernel_event});
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_transform_multiply(
        active_queue, source.data(), destination.data(), scalar, count);
    });

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    8.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto run_w2_reduce_sum(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  constexpr std::string_view workload {"w2_reduce_sum"};
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  using scratch_layout = vkpp::benchmarks::sycl_kernels::partial_scratch<std::uint32_t>;

  const auto host_source =
    vkpp::benchmarks::generate_raw_uint32(count, vkpp::benchmarks::default_seed, 8U);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<std::uint32_t> source {queue, count};
  device_buffer<std::uint32_t> result_scalar {queue, std::size_t {1}};
  raw_device_buffer            scratch_buffer {
    queue,
    vkpp::benchmarks::sycl_kernels::partial_scratch_bytes,
  };
  auto* scratch = static_cast<scratch_layout*>(scratch_buffer.data());

  source.upload(queue, host_source);
  scratch_buffer.fill_zero(queue);

  if (options.validate)
  {
    (void)vkpp::benchmarks::sycl_kernels::submit_reduce_sum(
      queue, source.data(), result_scalar.data(), scratch, count);
    queue.wait_and_throw();
    const auto          downloaded = result_scalar.download(queue);
    const std::uint32_t reference  = std::reduce(host_source.begin(), host_source.end(), 0U);
    const bool          valid      = (!downloaded.empty() && downloaded.front() == reference);
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    environment,
    options,
    scratch_buffer.byte_size(),
    [](sycl::queue&) -> void {},
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event kernel_event = vkpp::benchmarks::sycl_kernels::submit_reduce_sum(
        active_queue, source.data(), result_scalar.data(), scratch, count);
      kernel_event.wait_and_throw();
      return elapsed_event_nanoseconds({kernel_event});
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_reduce_sum(
        active_queue, source.data(), result_scalar.data(), scratch, count);
    });

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    4.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

template<bool Exclusive>
auto run_w3_scan_sum(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  const std::string_view     workload = Exclusive ? "w3_scan_exclusive" : "w3_scan_inclusive";
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  using scratch_layout = vkpp::benchmarks::sycl_kernels::partial_scratch<std::uint32_t>;

  const auto host_source =
    vkpp::benchmarks::generate_raw_uint32(count, vkpp::benchmarks::default_seed, 9U);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<std::uint32_t> source {queue, count};
  device_buffer<std::uint32_t> destination {queue, count};
  raw_device_buffer            scratch_buffer {
    queue,
    vkpp::benchmarks::sycl_kernels::partial_scratch_bytes,
  };
  auto* scratch = static_cast<scratch_layout*>(scratch_buffer.data());

  source.upload(queue, host_source);
  scratch_buffer.fill_zero(queue);

  if (options.validate)
  {
    (void)vkpp::benchmarks::sycl_kernels::submit_scan_upsweep<Exclusive>(
      queue, source.data(), scratch, count);
    (void)vkpp::benchmarks::sycl_kernels::submit_scan_downsweep<Exclusive>(
      queue, source.data(), destination.data(), scratch, count);
    queue.wait_and_throw();

    const auto                 downloaded = destination.download(queue);
    std::vector<std::uint32_t> expected(count);
    if constexpr (Exclusive)
    {
      std::exclusive_scan(host_source.begin(), host_source.end(), expected.begin(), 0U);
    }
    else
    {
      std::inclusive_scan(host_source.begin(), host_source.end(), expected.begin());
    }
    const bool valid = std::ranges::equal(downloaded, expected);
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    environment,
    options,
    scratch_buffer.byte_size(),
    [](sycl::queue&) -> void {},
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event upsweep_event =
        vkpp::benchmarks::sycl_kernels::submit_scan_upsweep<Exclusive>(
          active_queue, source.data(), scratch, count);
      const sycl::event downsweep_event =
        vkpp::benchmarks::sycl_kernels::submit_scan_downsweep<Exclusive>(
          active_queue, source.data(), destination.data(), scratch, count);
      downsweep_event.wait_and_throw();
      return elapsed_event_nanoseconds({upsweep_event, downsweep_event});
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_scan_upsweep<Exclusive>(
        active_queue, source.data(), scratch, count);
      (void)vkpp::benchmarks::sycl_kernels::submit_scan_downsweep<Exclusive>(
        active_queue, source.data(), destination.data(), scratch, count);
    });

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    8.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

template<std::uint32_t Buckets>
auto run_w4_histogram_variant(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::string_view                              configuration,
  bool                                          single_value,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  const auto host_source =
    single_value
      ? vkpp::benchmarks::generate_constant_uint32(count, 42U)
      : vkpp::benchmarks::generate_uniform_buckets_uint32(
          count, Buckets, vkpp::benchmarks::default_seed);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<std::uint32_t> source {queue, count};
  device_buffer<std::uint32_t> histogram_output {queue, Buckets};
  source.upload(queue, host_source);

  if (options.validate)
  {
    histogram_output.fill_zero(queue);
    (void)vkpp::benchmarks::sycl_kernels::submit_histogram_privatized<Buckets>(
      queue, source.data(), histogram_output.data(), count);
    queue.wait_and_throw();

    const auto                 downloaded = histogram_output.download(queue);
    std::vector<std::uint32_t> expected(Buckets, 0U);
    std::ranges::for_each(host_source, [ & ](std::uint32_t bucket) -> void {
      if (bucket < Buckets)
      {
        ++expected[bucket];
      }
    });
    const bool valid = std::ranges::equal(downloaded, expected);
    report_validation_point(workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    environment,
    options,
    std::uint64_t {0},
    [ & ](sycl::queue& active_queue) -> void {
      histogram_output.fill_zero(active_queue);
    },
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event kernel_event =
        vkpp::benchmarks::sycl_kernels::submit_histogram_privatized<Buckets>(
          active_queue, source.data(), histogram_output.data(), count);
      kernel_event.wait_and_throw();
      return elapsed_event_nanoseconds({kernel_event});
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_histogram_privatized<Buckets>(
        active_queue, source.data(), histogram_output.data(), count);
    });

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    configuration,
    timing,
    4.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

template<std::uint32_t Mask>
auto run_w5_select(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::string_view                              workload,
  std::string_view                              configuration,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  using scratch_layout = vkpp::benchmarks::sycl_kernels::partial_scratch<std::uint32_t>;

  const auto host_source =
    vkpp::benchmarks::generate_raw_uint32(count, vkpp::benchmarks::default_seed, 10U);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<std::uint32_t> source {queue, count};
  device_buffer<std::uint32_t> flags {queue, count};
  device_buffer<std::uint32_t> indices {queue, count};
  device_buffer<std::uint32_t> values {queue, count};
  device_buffer<std::uint32_t> kept_count {queue, std::size_t {1}};
  raw_device_buffer            scratch_buffer {
    queue,
    vkpp::benchmarks::sycl_kernels::partial_scratch_bytes,
  };
  auto* scratch = static_cast<scratch_layout*>(scratch_buffer.data());

  source.upload(queue, host_source);
  scratch_buffer.fill_zero(queue);

  if (options.validate)
  {
    (void)vkpp::benchmarks::sycl_kernels::submit_predicate_mask(
      queue, source.data(), flags.data(), Mask, count);
    (void)vkpp::benchmarks::sycl_kernels::submit_scan_upsweep<true>(
      queue, flags.data(), scratch, count);
    (void)vkpp::benchmarks::sycl_kernels::submit_scan_downsweep<true>(
      queue, flags.data(), indices.data(), scratch, count);
    (void)vkpp::benchmarks::sycl_kernels::submit_scatter_compact(
      queue,
      source.data(),
      values.data(),
      flags.data(),
      indices.data(),
      kept_count.data(),
      count);
    queue.wait_and_throw();

    const auto downloaded_count  = kept_count.download(queue);
    const auto downloaded_values = values.download(queue);
    std::vector<std::uint32_t> expected {};
    std::ranges::copy_if(
      host_source,
      std::back_inserter(expected),
      [](std::uint32_t value) -> bool { return (value & Mask) == 0U; });
    const bool valid =
      downloaded_count.size() == std::size_t {1} &&
      downloaded_count.front() == expected.size() &&
      std::ranges::equal(
        std::span {downloaded_values}.first(expected.size()), expected);
    report_validation_point(workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const std::uint64_t workspace_bytes =
    scratch_buffer.byte_size() + kept_count.byte_size();

  const auto timing = measure_point(
    environment,
    options,
    workspace_bytes,
    [](sycl::queue&) -> void {},
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event predicate_event =
        vkpp::benchmarks::sycl_kernels::submit_predicate_mask(
          active_queue, source.data(), flags.data(), Mask, count);
      const sycl::event upsweep_event =
        vkpp::benchmarks::sycl_kernels::submit_scan_upsweep<true>(
          active_queue, flags.data(), scratch, count);
      const sycl::event downsweep_event =
        vkpp::benchmarks::sycl_kernels::submit_scan_downsweep<true>(
          active_queue, flags.data(), indices.data(), scratch, count);
      const sycl::event scatter_event =
        vkpp::benchmarks::sycl_kernels::submit_scatter_compact(
          active_queue,
          source.data(),
          values.data(),
          flags.data(),
          indices.data(),
          kept_count.data(),
          count);
      scatter_event.wait_and_throw();
      return elapsed_event_nanoseconds({
        predicate_event,
        upsweep_event,
        downsweep_event,
        scatter_event,
      });
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_predicate_mask(
        active_queue, source.data(), flags.data(), Mask, count);
      (void)vkpp::benchmarks::sycl_kernels::submit_scan_upsweep<true>(
        active_queue, flags.data(), scratch, count);
      (void)vkpp::benchmarks::sycl_kernels::submit_scan_downsweep<true>(
        active_queue, flags.data(), indices.data(), scratch, count);
      (void)vkpp::benchmarks::sycl_kernels::submit_scatter_compact(
        active_queue,
        source.data(),
        values.data(),
        flags.data(),
        indices.data(),
        kept_count.data(),
        count);
    });

  const auto          downloaded_count = kept_count.download(queue);
  const std::uint32_t kept =
    downloaded_count.empty() ? 0U : downloaded_count.front();
  const double algorithmic_bytes =
    4.0 * static_cast<double>(count) + 4.0 * static_cast<double>(kept);
  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    configuration,
    timing,
    algorithmic_bytes,
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto run_w8_normalise(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint32_t                                 count,
  std::optional<double>                         copy_ceiling_gigabytes_per_second,
  std::vector<vkpp::benchmarks::benchmark_row>& rows,
  bool&                                         all_valid) -> void
{
  constexpr std::string_view workload {"w8_normalise"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload))
  {
    return;
  }

  using scratch_layout = vkpp::benchmarks::sycl_kernels::partial_scratch<float>;

  const auto host_source = vkpp::benchmarks::generate_small_integer_floats(
    count, vkpp::benchmarks::default_seed, 11U);
  sycl::queue& queue = environment.timing_queue();

  device_buffer<float> source {queue, count};
  device_buffer<float> destination {queue, count};
  device_buffer<float> total_scalar {queue, std::size_t {1}};
  raw_device_buffer    scratch_buffer {
    queue,
    vkpp::benchmarks::sycl_kernels::partial_scratch_bytes,
  };
  auto* scratch = static_cast<scratch_layout*>(scratch_buffer.data());

  source.upload(queue, host_source);
  scratch_buffer.fill_zero(queue);

  if (options.validate)
  {
    (void)vkpp::benchmarks::sycl_kernels::submit_reduce_sum(
      queue, source.data(), total_scalar.data(), scratch, count);
    (void)vkpp::benchmarks::sycl_kernels::submit_transform_normalise(
      queue, source.data(), destination.data(), total_scalar.data(), count);
    queue.wait_and_throw();

    const auto        downloaded    = destination.download(queue);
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
      downloaded, expected, [](float actual, float target) -> bool {
        const float tolerance = 1.0e-5F * std::max(1.0e-7F, std::fabs(target));
        return std::fabs(actual - target) <= tolerance;
      });
    report_validation_point(workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    environment,
    options,
    scratch_buffer.byte_size(),
    [](sycl::queue&) -> void {},
    [ & ](sycl::queue& active_queue) -> double {
      const sycl::event reduce_event = vkpp::benchmarks::sycl_kernels::submit_reduce_sum(
        active_queue, source.data(), total_scalar.data(), scratch, count);
      const sycl::event normalise_event =
        vkpp::benchmarks::sycl_kernels::submit_transform_normalise(
          active_queue, source.data(), destination.data(), total_scalar.data(), count);
      normalise_event.wait_and_throw();
      return elapsed_event_nanoseconds({reduce_event, normalise_event});
    },
    [ & ](sycl::queue& active_queue) -> void {
      (void)vkpp::benchmarks::sycl_kernels::submit_reduce_sum(
        active_queue, source.data(), total_scalar.data(), scratch, count);
      (void)vkpp::benchmarks::sycl_kernels::submit_transform_normalise(
        active_queue, source.data(), destination.data(), total_scalar.data(), count);
    });

  append_timing_row(
    rows,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    12.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

} // namespace

auto main(int argument_count, char** arguments) -> int
{
  try
  {
    const auto options = parse_arguments_with_technique(argument_count, arguments);
    execution_environment environment {};

    std::vector<std::uint32_t> counts {};
    if (options.elements.has_value())
    {
      counts.push_back(*options.elements);
    }
    else
    {
      counts.assign(
        vkpp::benchmarks::default_element_counts.begin(),
        vkpp::benchmarks::default_element_counts.end());
    }

    std::vector<vkpp::benchmarks::benchmark_row> rows {};
    bool                                         all_valid {true};

    std::ranges::for_each(counts, [ & ](std::uint32_t count) -> void {
      std::optional<double> copy_ceiling_gigabytes_per_second {};
      run_w1_copy(
        environment, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
      run_w1_mul(
        environment, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
      run_w2_reduce_sum(
        environment, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
      run_w3_scan_sum<false>(
        environment, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
      run_w3_scan_sum<true>(
        environment, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
      run_w4_histogram_variant<256U>(
        environment,
        options,
        count,
        "w4_histogram_256_uniform",
        "256_uniform",
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid);
      run_w4_histogram_variant<256U>(
        environment,
        options,
        count,
        "w4_histogram_256_single",
        "256_single",
        true,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid);
      run_w4_histogram_variant<4'096U>(
        environment,
        options,
        count,
        "w4_histogram_4096_uniform",
        "4096_uniform",
        false,
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid);
      run_w5_select<3U>(
        environment,
        options,
        count,
        "w5_select_25",
        "25_percent",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid);
      run_w5_select<1U>(
        environment,
        options,
        count,
        "w5_select_50",
        "50_percent",
        copy_ceiling_gigabytes_per_second,
        rows,
        all_valid);
      run_w8_normalise(
        environment, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
    });

    if (options.validate)
    {
      return all_valid ? 0 : 1;
    }

    const auto  environment_record = build_environment_record(environment, options);
    std::string csv_output =
      vkpp::benchmarks::format_environment_comments(environment_record);
    std::ranges::for_each(rows, [ & ](const vkpp::benchmarks::benchmark_row& row) -> void {
      csv_output += vkpp::benchmarks::format_secondary_comment(row);
    });
    csv_output += vkpp::benchmarks::csv_header();
    csv_output += '\n';
    std::ranges::for_each(rows, [ & ](const vkpp::benchmarks::benchmark_row& row) -> void {
      csv_output += vkpp::benchmarks::format_csv_row(row);
      csv_output += '\n';
    });

    if (options.output_path.has_value())
    {
      std::ofstream output_file {*options.output_path, std::ios::binary};
      if (!output_file)
      {
        fail(std::format("Failed to open output file: {}", *options.output_path));
      }
      output_file << csv_output;
      if (!output_file)
      {
        fail(std::format("Failed to write output file: {}", *options.output_path));
      }
    }
    else
    {
      std::cout << csv_output;
    }

    return 0;
  }
  catch (const benchmark_error& error)
  {
    std::cerr << error.what() << '\n';
    return 1;
  }
  catch (const sycl::exception& error)
  {
    std::cerr << std::format("SYCL error: {}\n", error.what());
    return 1;
  }
  catch (const std::exception& error)
  {
    std::cerr << std::format("Unexpected error: {}\n", error.what());
    return 1;
  }
}
