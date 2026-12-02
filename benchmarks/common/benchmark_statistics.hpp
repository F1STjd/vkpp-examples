#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vkpp::benchmarks
{

inline constexpr std::uint32_t default_seed {20'261'124U};
inline constexpr std::size_t   default_warmup_iterations {10U};
inline constexpr std::size_t   default_timed_iterations {100U};
inline constexpr double default_specification_bandwidth_gigabytes_per_second {
  432.0
};
inline constexpr double default_maximum_relative_spread {0.03};

inline constexpr std::array default_element_counts {
  1U << 20U,
  1U << 22U,
  1U << 24U,
  1U << 26U,
  1U << 28U,
};

struct sample_summary
{
  double      median_nanoseconds {};
  double      percentile_95_nanoseconds {};
  double      median_confidence_low_nanoseconds {};
  double      median_confidence_high_nanoseconds {};
  std::size_t sample_count {};
};

struct benchmark_row
{
  std::string           technique {};
  std::string           level {};
  std::string           workload {};
  std::string           element_type {};
  std::uint32_t         elements {};
  std::string           configuration {};
  double                median_nanoseconds {};
  double                percentile_95_nanoseconds {};
  double                median_confidence_low_nanoseconds {};
  double                median_confidence_high_nanoseconds {};
  std::optional<double> end_to_end_median_nanoseconds {};
  double                effective_bandwidth_gigabytes_per_second {};
  std::optional<double> percent_of_copy_ceiling {};
  std::optional<double> percent_of_specification_peak {};
  bool                  valid {false};
  std::optional<double> pipeline_creation_nanoseconds {};
  std::uint64_t         workspace_bytes {};
};

struct environment_record
{
  std::string                  device_name {};
  std::string                  driver_version {};
  std::string                  vulkan_api_version {};
  float                        timestamp_period_nanoseconds {};
  std::vector<std::string>     enabled_instance_layers {};
  std::vector<std::string>     enabled_instance_extensions {};
  std::optional<std::string>   loader_layers_disable {};
  std::optional<std::string>   shader_disk_cache {};
  std::optional<std::string>   shader_disk_cache_path {};
  std::string                  compiler_version {};
  std::string                  vulkan_pp_commit {};
  std::string                  fiat_commit {};
  std::optional<std::uint32_t> pass_index {};
  std::uint32_t                seed {default_seed};
  double                       specification_bandwidth_gigabytes_per_second {
    default_specification_bandwidth_gigabytes_per_second,
  };
};

struct command_line_options
{
  bool                         validate {false};
  std::optional<std::string>   workload {};
  std::optional<std::uint32_t> elements {};
  std::size_t                  warmup_iterations {default_warmup_iterations};
  std::size_t                  timed_iterations {default_timed_iterations};
  std::optional<std::uint32_t> pass_index {};
  std::optional<std::string>   output_path {};
  double                       specification_bandwidth_gigabytes_per_second {
    default_specification_bandwidth_gigabytes_per_second,
  };
};

[[nodiscard]]
inline
auto
read_environment_variable(const char* name) -> std::optional<std::string>
{
  const char* value = std::getenv(name);
  if (value == nullptr) { return std::nullopt; }
  return std::string {value};
}

[[nodiscard]]
inline
auto
parse_unsigned_integer(std::string_view text) -> std::optional<std::uint64_t>
{
  if (text.empty()) { return std::nullopt; }
  std::uint64_t value {};
  const auto [ end, error ] =
    std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc {} || end != text.data() + text.size())
  {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]]
inline
auto
parse_double(std::string_view text) -> std::optional<double>
{
  if (text.empty()) { return std::nullopt; }
  double value {};
  const auto [ end, error ] =
    std::from_chars(text.data(), text.data() + text.size(), value);
  if (
    error != std::errc {} ||
    end != text.data() + text.size() ||
    !std::isfinite(value))
  {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]]
inline
auto
parse_command_line(int argument_count, char** arguments)
  -> std::optional<command_line_options>
{
  command_line_options options {};
  std::size_t          index {1UZ};
  const auto           total = static_cast<std::size_t>(argument_count);

  const auto require_value =
    [ & ](std::string_view flag) -> std::optional<std::string_view> {
    if (index + 1UZ >= total)
    {
      std::cerr << std::format("Missing value for option {}\n", flag);
      return std::nullopt;
    }
    ++index;
    return std::string_view {arguments[ index ]};
  };

  while (index < total)
  {
    const std::string_view argument {arguments[ index ]};
    if (argument == "--validate") { options.validate = true; }
    else if (argument == "--workload")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      options.workload = std::string {*value};
    }
    else if (argument == "--elements")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      const auto parsed = parse_unsigned_integer(*value);
      if (
        !parsed ||
        *parsed == 0ULL ||
        *parsed > std::numeric_limits<std::uint32_t>::max())
      {
        std::cerr << std::format("Invalid --elements value: {}\n", *value);
        return std::nullopt;
      }
      options.elements = static_cast<std::uint32_t>(*parsed);
    }
    else if (argument == "--warmup")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      const auto parsed = parse_unsigned_integer(*value);
      if (!parsed)
      {
        std::cerr << std::format("Invalid --warmup value: {}\n", *value);
        return std::nullopt;
      }
      options.warmup_iterations = static_cast<std::size_t>(*parsed);
    }
    else if (argument == "--iterations")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      const auto parsed = parse_unsigned_integer(*value);
      if (!parsed || *parsed == 0ULL)
      {
        std::cerr << std::format("Invalid --iterations value: {}\n", *value);
        return std::nullopt;
      }
      options.timed_iterations = static_cast<std::size_t>(*parsed);
    }
    else if (argument == "--pass")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      const auto parsed = parse_unsigned_integer(*value);
      if (!parsed || *parsed > std::numeric_limits<std::uint32_t>::max())
      {
        std::cerr << std::format("Invalid --pass value: {}\n", *value);
        return std::nullopt;
      }
      options.pass_index = static_cast<std::uint32_t>(*parsed);
    }
    else if (argument == "--output")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      options.output_path = std::string {*value};
    }
    else if (argument == "--specification-bandwidth")
    {
      const auto value = require_value(argument);
      if (!value) { return std::nullopt; }
      const auto parsed = parse_double(*value);
      if (!parsed || *parsed <= 0.0)
      {
        std::cerr << std::format(
          "Invalid --specification-bandwidth value: {}\n", *value);
        return std::nullopt;
      }
      options.specification_bandwidth_gigabytes_per_second = *parsed;
    }
    else
    {
      std::cerr << std::format("Unknown option: {}\n", argument);
      return std::nullopt;
    }
    ++index;
  }

  return options;
}

[[nodiscard]]
inline
auto
summarize_samples(std::span<const double> samples_nanoseconds)
  -> std::optional<sample_summary>
{
  if (samples_nanoseconds.empty()) { return std::nullopt; }

  std::vector<double> sorted {
    samples_nanoseconds.begin(),
    samples_nanoseconds.end(),
  };
  std::ranges::sort(sorted);

  const std::size_t count = sorted.size();
  const double      median =
    (count % 2 == 1U)
      ? sorted[ count / 2U ]
      : 0.5 * (sorted[ count / 2 - 1U ] + sorted[ count / 2 ]);

  const std::size_t percentile_95_index = std::min(
    count - 1U,
    static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(count))) - 1U);

  std::size_t low_index {};
  std::size_t high_index {count - 1U};
  if (count == 100U)
  {
    low_index  = 39U;
    high_index = 60U;
  }
  else if (count >= 2U)
  {
    const double half_width = 0.98 * std::sqrt(static_cast<double>(count));
    const double center     = 0.5 * static_cast<double>(count);
    const auto   raw_low =
      static_cast<std::ptrdiff_t>(std::floor(center - half_width));
    const auto raw_high =
      static_cast<std::ptrdiff_t>(std::ceil(center + half_width)) - 1;
    low_index  = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(
      raw_low, 0, static_cast<std::ptrdiff_t>(count - 1U)));
    high_index = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(
      raw_high, 0, static_cast<std::ptrdiff_t>(count - 1U)));
  }

  return sample_summary {
    .median_nanoseconds                 = median,
    .percentile_95_nanoseconds          = sorted[ percentile_95_index ],
    .median_confidence_low_nanoseconds  = sorted[ low_index ],
    .median_confidence_high_nanoseconds = sorted[ high_index ],
    .sample_count                       = count,
  };
}

[[nodiscard]]
inline
auto
pass_spread_exceeds(
  std::span<const double> pass_medians,
  double maximum_relative_spread = default_maximum_relative_spread) -> bool
{
  if (pass_medians.size() < 2UZ) { return false; }
  const auto [ minimum_position, maximum_position ] =
    std::ranges::minmax_element(pass_medians);
  if (*minimum_position <= 0.0) { return true; }
  return (*maximum_position - *minimum_position) / *minimum_position >
         maximum_relative_spread;
}
[[nodiscard]]
inline
auto
compute_effective_bandwidth_gigabytes_per_second(
  double algorithmic_bytes, double median_nanoseconds) -> double
{
  if (median_nanoseconds <= 0.0) { return 0.0; }
  return algorithmic_bytes / median_nanoseconds;
}

[[nodiscard]]
inline constexpr
auto
csv_header() noexcept -> std::string_view
{
  return "technique,level,workload,element_type,elements,configuration,"
         "median_nanoseconds,percentile_95_nanoseconds,"
         "median_confidence_low_nanoseconds,median_confidence_high_nanoseconds,"
         "end_to_end_median_nanoseconds,"
         "effective_bandwidth_gigabytes_per_second,percent_of_copy_ceiling,"
         "percent_of_specification_peak,valid";
}

[[nodiscard]]
inline
auto
format_joined_list(std::span<const std::string> items) -> std::string
{
  if (items.empty()) { return "none"; }
  return std::accumulate(
    std::next(items.begin()),
    items.end(),
    items.front(),
    [](std::string joined, const std::string& item) -> std::string {
      return std::move(joined) + ';' + item;
    });
}

[[nodiscard]]
inline
auto
format_environment_comments(const environment_record& record) -> std::string
{
  std::string output {};
  output += std::format("# device_name: {}\n", record.device_name);
  output += std::format("# driver_version: {}\n", record.driver_version);
  output +=
    std::format("# vulkan_api_version: {}\n", record.vulkan_api_version);
  output += std::format(
    "# timestamp_period_nanoseconds: {:.6f}\n",
    record.timestamp_period_nanoseconds);
  output += std::format(
    "# enabled_instance_layers: {}\n",
    format_joined_list(record.enabled_instance_layers));
  output += std::format(
    "# enabled_instance_extensions: {}\n",
    format_joined_list(record.enabled_instance_extensions));
  output += std::format(
    "# VK_LOADER_LAYERS_DISABLE: {}\n",
    record.loader_layers_disable.value_or("unset"));
  output += std::format(
    "# __GL_SHADER_DISK_CACHE: {}\n",
    record.shader_disk_cache.value_or("unset"));
  output += std::format(
    "# __GL_SHADER_DISK_CACHE_PATH: {}\n",
    record.shader_disk_cache_path.value_or("unset"));
  output += std::format("# compiler_version: {}\n", record.compiler_version);
  output += std::format("# vulkan_pp_commit: {}\n", record.vulkan_pp_commit);
  output += std::format("# fiat_commit: {}\n", record.fiat_commit);
  output += std::format(
    "# pass: {}\n",
    record.pass_index.has_value()
      ? std::to_string(*record.pass_index)
      : "unset");
  output += std::format("# seed: {}\n", record.seed);
  output += std::format(
    "# specification_bandwidth_gigabytes_per_second: {:.3f}\n",
    record.specification_bandwidth_gigabytes_per_second);
  return output;
}

[[nodiscard]]
inline
auto
format_csv_row(const benchmark_row& row) -> std::string
{
  const std::string copy_ceiling_text =
    row.percent_of_copy_ceiling.has_value()
      ? std::format("{:.4f}", *row.percent_of_copy_ceiling)
      : std::string {};
  const std::string end_to_end_text =
    row.end_to_end_median_nanoseconds.has_value()
      ? std::format("{:.3f}", *row.end_to_end_median_nanoseconds)
      : std::string {};
  const std::string specification_peak_text =
    row.percent_of_specification_peak.has_value()
      ? std::format("{:.4f}", *row.percent_of_specification_peak)
      : std::string {};
  return std::format(
    "{},{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.3f},{},{:.6f},{},{},{}",
    row.technique,
    row.level,
    row.workload,
    row.element_type,
    row.elements,
    row.configuration,
    row.median_nanoseconds,
    row.percentile_95_nanoseconds,
    row.median_confidence_low_nanoseconds,
    row.median_confidence_high_nanoseconds,
    end_to_end_text,
    row.effective_bandwidth_gigabytes_per_second,
    copy_ceiling_text,
    specification_peak_text,
    row.valid ? 1 : 0);
}

[[nodiscard]]
inline
auto
format_secondary_comment(const benchmark_row& row) -> std::string
{
  const std::string pipeline_creation_text =
    row.pipeline_creation_nanoseconds.has_value()
      ? std::format("{:.3f}", *row.pipeline_creation_nanoseconds)
      : std::string {"unset"};
  return std::format(
    "# secondary: "
    "{},{},{},{},pipeline_creation_nanoseconds={},workspace_bytes={}\n",
    row.workload,
    row.element_type,
    row.elements,
    row.configuration,
    pipeline_creation_text,
    row.workspace_bytes);
}

[[nodiscard]]
inline
auto
generate_small_integer_floats(
  std::uint32_t count,
  std::uint32_t seed          = default_seed,
  std::uint32_t stream_offset = 0U) -> std::vector<float>
{
  std::mt19937       engine {seed + stream_offset};
  std::vector<float> values(count);
  std::ranges::generate(values, [ & ]() -> float {
    return static_cast<float>((engine() % 8U) + 1U);
  });
  return values;
}

[[nodiscard]]
inline
auto
generate_raw_uint32(
  std::uint32_t count,
  std::uint32_t seed          = default_seed,
  std::uint32_t stream_offset = 0U) -> std::vector<std::uint32_t>
{
  std::mt19937               engine {seed + stream_offset};
  std::vector<std::uint32_t> values(count);
  std::ranges::generate(values, [ & ]() -> std::uint32_t {
    return static_cast<std::uint32_t>(engine());
  });
  return values;
}

[[nodiscard]]
inline
auto
generate_uniform_buckets_uint32(
  std::uint32_t count, std::uint32_t buckets, std::uint32_t seed = default_seed)
  -> std::vector<std::uint32_t>
{
  std::mt19937               engine {seed};
  std::vector<std::uint32_t> values(count);
  std::ranges::generate(values, [ & ]() -> std::uint32_t {
    return static_cast<std::uint32_t>(engine() % buckets);
  });
  return values;
}

[[nodiscard]]
inline
auto
generate_constant_uint32(std::uint32_t count, std::uint32_t constant_value)
  -> std::vector<std::uint32_t>
{
  std::vector<std::uint32_t> values(count);
  std::ranges::fill(values, constant_value);
  return values;
}

} // namespace vkpp::benchmarks
