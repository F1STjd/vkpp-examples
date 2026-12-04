// Entry point, CLI technique parsing, CUDA environment reporting and CSV output for benchmark_cuda.
#include "cuda_benchmarks.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace
{

enum class selected_techniques : std::uint8_t
{
  both,
  cuda_kernels,
  cuda_libraries,
};

struct parsed_cuda_arguments
{
  selected_techniques techniques {selected_techniques::both};
  vkpp::benchmarks::command_line_options options {};
};

[[nodiscard]]
auto
parse_technique_value(std::string_view value)
  -> std::optional<selected_techniques>
{
  if (value == "cuda_kernels") { return selected_techniques::cuda_kernels; }
  if (value == "cuda_libraries") { return selected_techniques::cuda_libraries; }
  return std::nullopt;
}

[[nodiscard]]
auto
parse_cuda_command_line(int argument_count, char** arguments)
  -> std::optional<parsed_cuda_arguments>
{
  std::optional<selected_techniques> chosen_technique {};
  std::vector<char*> forwarded_arguments {};
  forwarded_arguments.reserve(static_cast<std::size_t>(argument_count));
  if (argument_count > 0) { forwarded_arguments.push_back(arguments[0]); }

  const std::span<char*> raw_arguments {
    arguments,
    static_cast<std::size_t>(argument_count),
  };

  bool skip_next {false};
  for (const std::size_t index : std::views::iota(std::size_t {1}, raw_arguments.size()))
  {
    if (skip_next)
    {
      skip_next = false;
      continue;
    }
    const std::string_view token {raw_arguments[index]};
    if (token == "--technique")
    {
      if (index + std::size_t {1} >= raw_arguments.size())
      {
        std::cerr << "Missing value for option --technique\n";
        return std::nullopt;
      }
      const std::string_view value {raw_arguments[index + std::size_t {1}]};
      const auto parsed = parse_technique_value(value);
      if (!parsed.has_value())
      {
        std::cerr << std::format(
          "Invalid --technique value: {} (expected cuda_kernels or cuda_libraries)\n",
          value);
        return std::nullopt;
      }
      chosen_technique = *parsed;
      skip_next = true;
    }
    else
    {
      forwarded_arguments.push_back(raw_arguments[index]);
    }
  }

  const auto base_options = vkpp::benchmarks::parse_command_line(
    static_cast<int>(forwarded_arguments.size()),
    forwarded_arguments.data());
  if (!base_options.has_value()) { return std::nullopt; }

  return parsed_cuda_arguments {
    .techniques = chosen_technique.value_or(selected_techniques::both),
    .options = *base_options,
  };
}

[[nodiscard]]
auto
format_cuda_version(std::string_view prefix, int version_number) -> std::string
{
  const int major = version_number / 1000;
  const int minor = (version_number % 1000) / 10;
  return std::format("{}={}.{}", prefix, major, minor);
}

[[nodiscard]]
auto
compiler_version_string() -> std::string
{
#if defined(_MSC_VER)
  return std::format(
    "nvcc {}.{}.{} + MSVC {}",
    __CUDACC_VER_MAJOR__,
    __CUDACC_VER_MINOR__,
    __CUDACC_VER_BUILD__,
    _MSC_VER);
#elif defined(__VERSION__)
  return std::format(
    "nvcc {}.{}.{} + {}",
    __CUDACC_VER_MAJOR__,
    __CUDACC_VER_MINOR__,
    __CUDACC_VER_BUILD__,
    __VERSION__);
#else
  return std::format(
    "nvcc {}.{}.{}",
    __CUDACC_VER_MAJOR__,
    __CUDACC_VER_MINOR__,
    __CUDACC_VER_BUILD__);
#endif
}

[[nodiscard]]
auto
build_environment_record(
  int device_index,
  const vkpp::benchmarks::command_line_options& options)
  -> vkpp::benchmarks::environment_record
{
  cudaDeviceProp properties {};
  vkpp::benchmarks::cuda::check_cuda(
    cudaGetDeviceProperties(&properties, device_index),
    "cudaGetDeviceProperties");

  int driver_version {0};
  vkpp::benchmarks::cuda::check_cuda(
    cudaDriverGetVersion(&driver_version),
    "cudaDriverGetVersion");

  int runtime_version {0};
  vkpp::benchmarks::cuda::check_cuda(
    cudaRuntimeGetVersion(&runtime_version),
    "cudaRuntimeGetVersion");

  return vkpp::benchmarks::environment_record {
    .device_name = std::string {properties.name},
    .driver_version = format_cuda_version("cuda_driver", driver_version),
    .vulkan_api_version = format_cuda_version("cuda_runtime", runtime_version),
    .timestamp_period_nanoseconds = 0.0F,
    .enabled_instance_layers = {},
    .enabled_instance_extensions = {},
    .loader_layers_disable =
      vkpp::benchmarks::read_environment_variable("VK_LOADER_LAYERS_DISABLE"),
    .shader_disk_cache =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE"),
    .shader_disk_cache_path =
      vkpp::benchmarks::read_environment_variable("__GL_SHADER_DISK_CACHE_PATH"),
    .compiler_version = compiler_version_string(),
    .vulkan_pp_commit = "not_applicable",
    .fiat_commit = "not_applicable",
    .pass_index = options.pass_index,
    .seed = vkpp::benchmarks::default_seed,
    .specification_bandwidth_gigabytes_per_second =
      options.specification_bandwidth_gigabytes_per_second,
  };
}

} // namespace

auto
main(int argument_count, char** arguments) -> int
{
  try
  {
    const auto parsed = parse_cuda_command_line(argument_count, arguments);
    if (!parsed.has_value()) { return 1; }
    const auto& options = parsed->options;

    int device_index {0};
    vkpp::benchmarks::cuda::check_cuda(
      cudaGetDevice(&device_index), "cudaGetDevice");
    vkpp::benchmarks::cuda::check_cuda(
      cudaFree(nullptr), "cudaFree context initialization");

    vkpp::benchmarks::cuda::device_stream stream {};

    std::vector<std::uint32_t> counts {};
    if (options.elements.has_value()) { counts.push_back(*options.elements); }
    else
    {
      counts.assign(
        vkpp::benchmarks::default_element_counts.begin(),
        vkpp::benchmarks::default_element_counts.end());
    }

    std::vector<vkpp::benchmarks::benchmark_row> rows {};
    bool all_valid {true};

    for (const std::uint32_t count : counts)
    {
      if (
        parsed->techniques == selected_techniques::both ||
        parsed->techniques == selected_techniques::cuda_kernels)
      {
        vkpp::benchmarks::cuda::run_cuda_kernels_suite(
          stream.get(), options, count, rows, all_valid);
      }
      if (
        parsed->techniques == selected_techniques::both ||
        parsed->techniques == selected_techniques::cuda_libraries)
      {
        vkpp::benchmarks::cuda::run_cuda_libraries_suite(
          stream.get(), options, count, rows, all_valid);
      }
    }

    if (options.validate) { return all_valid ? 0 : 1; }

    const auto environment = build_environment_record(device_index, options);
    std::string csv_output =
      vkpp::benchmarks::format_environment_comments(environment);
    std::ranges::for_each(
      rows,
      [&](const vkpp::benchmarks::benchmark_row& row) -> void {
        csv_output += vkpp::benchmarks::format_secondary_comment(row);
      });
    csv_output += vkpp::benchmarks::csv_header();
    csv_output += '\n';
    std::ranges::for_each(
      rows,
      [&](const vkpp::benchmarks::benchmark_row& row) -> void {
        csv_output += vkpp::benchmarks::format_csv_row(row);
        csv_output += '\n';
      });

    if (options.output_path.has_value())
    {
      std::ofstream output_file {*options.output_path, std::ios::binary};
      if (!output_file)
      {
        std::cerr << std::format(
          "Failed to open output file: {}\n", *options.output_path);
        return 1;
      }
      output_file << csv_output;
      if (!output_file)
      {
        std::cerr << std::format(
          "Failed to write output file: {}\n", *options.output_path);
        return 1;
      }
    }
    else
    {
      std::cout << csv_output;
    }
    return 0;
  }
  catch (const vkpp::benchmarks::cuda::benchmark_error& error)
  {
    std::cerr << std::format("benchmark_cuda error: {}\n", error.what());
    return 1;
  }
  catch (const std::exception& error)
  {
    std::cerr << std::format("benchmark_cuda unexpected error: {}\n", error.what());
    return 1;
  }
}
