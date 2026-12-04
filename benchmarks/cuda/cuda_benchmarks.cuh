// Shared CUDA benchmark harness, RAII device wrappers, timing helpers and suite declarations.
#pragma once

#include "benchmark_statistics.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vkpp::benchmarks::cuda
{

inline constexpr std::string_view default_configuration {"default"};
inline constexpr std::uint32_t default_block_size {256U};
inline constexpr std::uint32_t partial_group_limit {1'024U};
inline constexpr std::size_t partial_scratch_bytes {
  std::size_t {8} + std::size_t {4} * static_cast<std::size_t>(partial_group_limit)
};
static_assert(partial_scratch_bytes == std::size_t {4'104});

class benchmark_error final : public std::runtime_error
{
public:
  explicit benchmark_error(const std::string& message)
    : std::runtime_error(message)
  {}
};

inline auto
check_cuda(cudaError_t status, std::string_view context) -> void
{
  if (status != cudaSuccess)
  {
    throw benchmark_error(std::format(
      "{}: {} ({})",
      context,
      cudaGetErrorString(status),
      cudaGetErrorName(status)));
  }
}

class device_stream final
{
public:
  device_stream()
  {
    check_cuda(
      cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
      "cudaStreamCreateWithFlags");
  }

  ~device_stream()
  {
    if (stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
  }

  device_stream(const device_stream&) = delete;
  auto operator=(const device_stream&) -> device_stream& = delete;

  device_stream(device_stream&& other) noexcept
    : stream_(std::exchange(other.stream_, nullptr))
  {}

  auto operator=(device_stream&& other) noexcept -> device_stream&
  {
    if (this != &other)
    {
      if (stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
      stream_ = std::exchange(other.stream_, nullptr);
    }
    return *this;
  }

  [[nodiscard]] auto get() const noexcept -> cudaStream_t { return stream_; }

private:
  cudaStream_t stream_ {nullptr};
};

class device_event final
{
public:
  device_event()
  {
    check_cuda(cudaEventCreate(&event_), "cudaEventCreate");
  }

  ~device_event()
  {
    if (event_ != nullptr) { (void)cudaEventDestroy(event_); }
  }

  device_event(const device_event&) = delete;
  auto operator=(const device_event&) -> device_event& = delete;

  device_event(device_event&& other) noexcept
    : event_(std::exchange(other.event_, nullptr))
  {}

  auto operator=(device_event&& other) noexcept -> device_event&
  {
    if (this != &other)
    {
      if (event_ != nullptr) { (void)cudaEventDestroy(event_); }
      event_ = std::exchange(other.event_, nullptr);
    }
    return *this;
  }

  [[nodiscard]] auto get() const noexcept -> cudaEvent_t { return event_; }

private:
  cudaEvent_t event_ {nullptr};
};

template<typename Element>
class device_buffer final
{
public:
  device_buffer() = default;

  explicit device_buffer(std::size_t element_count)
    : count_(element_count)
  {
    if (count_ > std::size_t {0})
    {
      const std::size_t byte_count = count_ * sizeof(Element);
      check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&pointer_), byte_count),
        "cudaMalloc");
    }
  }

  ~device_buffer()
  {
    if (pointer_ != nullptr) { (void)cudaFree(pointer_); }
  }

  device_buffer(const device_buffer&) = delete;
  auto operator=(const device_buffer&) -> device_buffer& = delete;

  device_buffer(device_buffer&& other) noexcept
    : pointer_(std::exchange(other.pointer_, nullptr))
    , count_(std::exchange(other.count_, std::size_t {0}))
  {}

  auto operator=(device_buffer&& other) noexcept -> device_buffer&
  {
    if (this != &other)
    {
      if (pointer_ != nullptr) { (void)cudaFree(pointer_); }
      pointer_ = std::exchange(other.pointer_, nullptr);
      count_ = std::exchange(other.count_, std::size_t {0});
    }
    return *this;
  }

  [[nodiscard]] auto data() const noexcept -> Element* { return pointer_; }
  [[nodiscard]] auto size() const noexcept -> std::size_t { return count_; }
  [[nodiscard]] auto bytes() const noexcept -> std::uint64_t
  {
    return static_cast<std::uint64_t>(count_) * sizeof(Element);
  }

  auto upload(std::span<const Element> source, cudaStream_t stream) -> void
  {
    if (source.size() != count_)
    {
      throw benchmark_error("device_buffer::upload size mismatch");
    }
    if (count_ > std::size_t {0})
    {
      check_cuda(
        cudaMemcpyAsync(
          pointer_,
          source.data(),
          count_ * sizeof(Element),
          cudaMemcpyHostToDevice,
          stream),
        "cudaMemcpyAsync HostToDevice");
      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize upload");
    }
  }

  [[nodiscard]] auto download(cudaStream_t stream) const -> std::vector<Element>
  {
    std::vector<Element> host_values(count_);
    if (count_ > std::size_t {0})
    {
      check_cuda(
        cudaMemcpyAsync(
          host_values.data(),
          pointer_,
          count_ * sizeof(Element),
          cudaMemcpyDeviceToHost,
          stream),
        "cudaMemcpyAsync DeviceToHost");
      check_cuda(
        cudaStreamSynchronize(stream), "cudaStreamSynchronize download");
    }
    return host_values;
  }

  auto zero_async(cudaStream_t stream) -> void
  {
    if (count_ > std::size_t {0})
    {
      check_cuda(
        cudaMemsetAsync(pointer_, 0, count_ * sizeof(Element), stream),
        "cudaMemsetAsync");
    }
  }

private:
  Element* pointer_ {nullptr};
  std::size_t count_ {0U};
};

struct point_timing_result
{
  sample_summary kernel_summary {};
  std::optional<sample_summary> host_summary {};
  std::uint64_t workspace_bytes {};
};

[[nodiscard]]
inline auto
should_run_workload(
  const command_line_options& options,
  std::string_view workload) -> bool
{
  return !options.workload.has_value() || *options.workload == workload;
}

inline auto
report_validation_point(
  std::string_view technique,
  std::string_view workload,
  std::string_view element_type,
  std::uint32_t elements,
  std::string_view configuration,
  bool valid) -> void
{
  std::cout << std::format(
    "[{}] {},{},{},{}: valid={}\n",
    technique,
    workload,
    element_type,
    elements,
    configuration,
    valid ? 1 : 0);
}

template<typename PrepareCallable, typename EnqueueCallable>
[[nodiscard]]
auto
measure_point(
  const command_line_options& options,
  cudaStream_t stream,
  std::uint64_t workspace_bytes,
  PrepareCallable&& prepare_iteration,
  EnqueueCallable&& enqueue_work) -> point_timing_result
{
  device_event start_event {};
  device_event stop_event {};

  for ([[maybe_unused]] const std::size_t iteration_index :
       std::views::iota(std::size_t {0}, options.warmup_iterations))
  {
    prepare_iteration(stream);
    enqueue_work(stream);
    check_cuda(cudaStreamSynchronize(stream), "warmup cudaStreamSynchronize");
  }

  std::vector<double> kernel_samples(options.timed_iterations);
  for (double& sample_nanoseconds : kernel_samples)
  {
    prepare_iteration(stream);
    check_cuda(
      cudaEventRecord(start_event.get(), stream),
      "cudaEventRecord start");
    enqueue_work(stream);
    check_cuda(
      cudaEventRecord(stop_event.get(), stream),
      "cudaEventRecord stop");
    check_cuda(
      cudaEventSynchronize(stop_event.get()),
      "cudaEventSynchronize stop");
    float elapsed_milliseconds {0.0F};
    check_cuda(
      cudaEventElapsedTime(
        &elapsed_milliseconds, start_event.get(), stop_event.get()),
      "cudaEventElapsedTime");
    sample_nanoseconds = static_cast<double>(elapsed_milliseconds) * 1.0e6;
  }

  const auto kernel_summary = summarize_samples(kernel_samples);
  if (!kernel_summary.has_value())
  {
    throw benchmark_error("summarize_samples returned nullopt for kernel samples");
  }

  for ([[maybe_unused]] const std::size_t iteration_index :
       std::views::iota(std::size_t {0}, options.warmup_iterations))
  {
    prepare_iteration(stream);
    enqueue_work(stream);
    check_cuda(
      cudaDeviceSynchronize(), "host warmup cudaDeviceSynchronize");
  }

  std::vector<double> host_samples(options.timed_iterations);
  for (double& sample_nanoseconds : host_samples)
  {
    prepare_iteration(stream);
    const auto start_time = std::chrono::steady_clock::now();
    enqueue_work(stream);
    check_cuda(cudaDeviceSynchronize(), "host timed cudaDeviceSynchronize");
    const auto stop_time = std::chrono::steady_clock::now();
    sample_nanoseconds =
      std::chrono::duration<double, std::nano> {stop_time - start_time}.count();
  }

  const auto host_summary = summarize_samples(host_samples);
  if (!host_summary.has_value())
  {
    throw benchmark_error("summarize_samples returned nullopt for host samples");
  }

  return point_timing_result {
    .kernel_summary = *kernel_summary,
    .host_summary = host_summary,
    .workspace_bytes = workspace_bytes,
  };
}

inline auto
append_timing_row(
  std::vector<benchmark_row>& rows,
  std::string_view technique,
  std::string_view level,
  std::string_view workload,
  std::string_view element_type,
  std::uint32_t elements,
  std::string_view configuration,
  const point_timing_result& timing,
  double algorithmic_bytes,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  double specification_bandwidth_gigabytes_per_second) -> void
{
  const double effective_bandwidth =
    compute_effective_bandwidth_gigabytes_per_second(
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
  const std::optional<double> end_to_end_median =
    timing.host_summary.has_value()
      ? std::optional<double> {timing.host_summary->median_nanoseconds}
      : std::nullopt;

  rows.push_back(benchmark_row {
    .technique = std::string {technique},
    .level = std::string {level},
    .workload = std::string {workload},
    .element_type = std::string {element_type},
    .elements = elements,
    .configuration = std::string {configuration},
    .median_nanoseconds = timing.kernel_summary.median_nanoseconds,
    .percentile_95_nanoseconds = timing.kernel_summary.percentile_95_nanoseconds,
    .median_confidence_low_nanoseconds =
      timing.kernel_summary.median_confidence_low_nanoseconds,
    .median_confidence_high_nanoseconds =
      timing.kernel_summary.median_confidence_high_nanoseconds,
    .end_to_end_median_nanoseconds = end_to_end_median,
    .effective_bandwidth_gigabytes_per_second = effective_bandwidth,
    .percent_of_copy_ceiling = percent_of_copy_ceiling,
    .percent_of_specification_peak = percent_of_specification_peak,
    .valid = true,
    .pipeline_creation_nanoseconds = std::nullopt,
    .workspace_bytes = timing.workspace_bytes,
  });
}

auto
run_cuda_kernels_suite(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void;

auto
run_cuda_libraries_suite(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void;

} // namespace vkpp::benchmarks::cuda
