// CUB and Thrust CUDA library benchmark implementations (cuda_libraries, level=library).
#include "cuda_benchmarks.cuh"

#include <cub/device/device_histogram.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

namespace vkpp::benchmarks::cuda
{
namespace
{

constexpr std::string_view technique_name {"cuda_libraries"};
constexpr std::string_view level_name {"library"};

struct multiply_by_scalar_functor
{
  float factor;

  __host__ __device__ auto operator()(float value) const -> float
  {
    return value * factor;
  }
};

struct divide_by_device_scalar_functor
{
  const float* divisor_pointer;

  __host__ __device__ auto operator()(float value) const -> float
  {
    return value / (*divisor_pointer);
  }
};

template<std::uint32_t Mask>
struct mask_equals_zero_predicate
{
  __host__ __device__ auto operator()(std::uint32_t value) const -> bool
  {
    return (value & Mask) == 0U;
  }
};

auto
run_w1_copy(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::optional<double>& copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  constexpr std::string_view workload {"w1_copy"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return; }

  const auto host_source =
    generate_small_integer_floats(count, default_seed, 0U);
  device_buffer<float> source(count);
  device_buffer<float> destination(count);
  source.upload(host_source, stream);
  destination.upload(host_source, stream);

  const thrust::device_ptr<const float> source_begin {source.data()};
  const thrust::device_ptr<const float> source_end {source.data() + count};
  const thrust::device_ptr<float> destination_begin {destination.data()};

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    thrust::copy(
      thrust::cuda::par_nosync.on(target_stream),
      source_begin,
      source_end,
      destination_begin);
    check_cuda(cudaGetLastError(), "thrust::copy");
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded = destination.download(stream);
    const bool valid = std::ranges::equal(
      downloaded,
      host_source,
      {},
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      },
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      });
    report_validation_point(
      technique_name, workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    0ULL,
    [](cudaStream_t) -> void {},
    enqueue);

  const double algorithmic_bytes = 8.0 * static_cast<double>(count);
  copy_ceiling_gigabytes_per_second =
    compute_effective_bandwidth_gigabytes_per_second(
      algorithmic_bytes, timing.kernel_summary.median_nanoseconds);
  append_timing_row(
    rows,
    technique_name,
    level_name,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    algorithmic_bytes,
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto
run_w1_mul(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  constexpr std::string_view workload {"w1_mul"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return; }

  constexpr float scalar {3.0F};
  const auto host_source =
    generate_small_integer_floats(count, default_seed, 1U);
  device_buffer<float> source(count);
  device_buffer<float> destination(count);
  source.upload(host_source, stream);

  const thrust::device_ptr<const float> source_begin {source.data()};
  const thrust::device_ptr<const float> source_end {source.data() + count};
  const thrust::device_ptr<float> destination_begin {destination.data()};
  const multiply_by_scalar_functor multiply_operation {.factor = scalar};

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    thrust::transform(
      thrust::cuda::par_nosync.on(target_stream),
      source_begin,
      source_end,
      destination_begin,
      multiply_operation);
    check_cuda(cudaGetLastError(), "thrust::transform w1_mul");
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded = destination.download(stream);
    std::vector<float> expected(count);
    std::ranges::transform(
      host_source,
      expected.begin(),
      [](float value) -> float { return scalar * value; });
    const bool valid = std::ranges::equal(
      downloaded,
      expected,
      {},
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      },
      [](float value) -> std::uint32_t {
        return std::bit_cast<std::uint32_t>(value);
      });
    report_validation_point(
      technique_name, workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    0ULL,
    [](cudaStream_t) -> void {},
    enqueue);

  append_timing_row(
    rows,
    technique_name,
    level_name,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    8.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto
run_w2_reduce_sum(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  constexpr std::string_view workload {"w2_reduce_sum"};
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return; }

  const auto host_source = generate_raw_uint32(count, default_seed, 8U);
  device_buffer<std::uint32_t> source(count);
  device_buffer<std::uint32_t> result(std::size_t {1});
  source.upload(host_source, stream);

  std::size_t temporary_bytes {0U};
  check_cuda(
    cub::DeviceReduce::Sum(
      nullptr, temporary_bytes, source.data(), result.data(), count, stream),
    "cub::DeviceReduce::Sum workspace query");
  device_buffer<std::uint8_t> temporary_storage(temporary_bytes);

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    check_cuda(
      cub::DeviceReduce::Sum(
        temporary_storage.data(),
        temporary_bytes,
        source.data(),
        result.data(),
        count,
        target_stream),
      "cub::DeviceReduce::Sum");
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded = result.download(stream);
    const std::uint32_t reference =
      std::reduce(host_source.begin(), host_source.end(), 0U);
    const bool valid = (!downloaded.empty() && downloaded.front() == reference);
    report_validation_point(
      technique_name, workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    static_cast<std::uint64_t>(temporary_bytes),
    [](cudaStream_t) -> void {},
    enqueue);

  append_timing_row(
    rows,
    technique_name,
    level_name,
    workload,
    element_type,
    count,
    default_configuration,
    timing,
    4.0 * static_cast<double>(count),
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto
run_w3_scan_sum(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  bool exclusive,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  const std::string_view workload =
    exclusive ? "w3_scan_exclusive" : "w3_scan_inclusive";
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return; }

  const auto host_source = generate_raw_uint32(count, default_seed, 9U);
  device_buffer<std::uint32_t> source(count);
  device_buffer<std::uint32_t> destination(count);
  source.upload(host_source, stream);

  std::size_t temporary_bytes {0U};
  if (exclusive)
  {
    check_cuda(
      cub::DeviceScan::ExclusiveSum(
        nullptr,
        temporary_bytes,
        source.data(),
        destination.data(),
        count,
        stream),
      "cub::DeviceScan::ExclusiveSum workspace query");
  }
  else
  {
    check_cuda(
      cub::DeviceScan::InclusiveSum(
        nullptr,
        temporary_bytes,
        source.data(),
        destination.data(),
        count,
        stream),
      "cub::DeviceScan::InclusiveSum workspace query");
  }
  device_buffer<std::uint8_t> temporary_storage(temporary_bytes);

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    if (exclusive)
    {
      check_cuda(
        cub::DeviceScan::ExclusiveSum(
          temporary_storage.data(),
          temporary_bytes,
          source.data(),
          destination.data(),
          count,
          target_stream),
        "cub::DeviceScan::ExclusiveSum");
    }
    else
    {
      check_cuda(
        cub::DeviceScan::InclusiveSum(
          temporary_storage.data(),
          temporary_bytes,
          source.data(),
          destination.data(),
          count,
          target_stream),
        "cub::DeviceScan::InclusiveSum");
    }
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded = destination.download(stream);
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
    const bool valid = std::ranges::equal(downloaded, expected);
    report_validation_point(
      technique_name, workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    static_cast<std::uint64_t>(temporary_bytes),
    [](cudaStream_t) -> void {},
    enqueue);

  append_timing_row(
    rows,
    technique_name,
    level_name,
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
auto
run_w4_histogram_variant(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::string_view workload,
  std::string_view configuration,
  bool single_value,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return; }

  const auto host_source =
    single_value
      ? generate_constant_uint32(count, 42U)
      : generate_uniform_buckets_uint32(count, Buckets, default_seed);
  device_buffer<std::uint32_t> source(count);
  device_buffer<unsigned int> histogram_output(Buckets);
  source.upload(host_source, stream);

  constexpr int number_of_levels {static_cast<int>(Buckets + 1U)};
  constexpr std::uint32_t lower_level {0U};
  constexpr std::uint32_t upper_level {Buckets};

  std::size_t temporary_bytes {0U};
  check_cuda(
    cub::DeviceHistogram::HistogramEven(
      nullptr,
      temporary_bytes,
      source.data(),
      histogram_output.data(),
      number_of_levels,
      lower_level,
      upper_level,
      static_cast<int>(count),
      stream),
    "cub::DeviceHistogram::HistogramEven workspace query");
  device_buffer<std::uint8_t> temporary_storage(temporary_bytes);

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    check_cuda(
      cub::DeviceHistogram::HistogramEven(
        temporary_storage.data(),
        temporary_bytes,
        source.data(),
        histogram_output.data(),
        number_of_levels,
        lower_level,
        upper_level,
        static_cast<int>(count),
        target_stream),
      "cub::DeviceHistogram::HistogramEven");
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded = histogram_output.download(stream);
    std::vector<unsigned int> expected(Buckets, 0U);
    std::ranges::for_each(host_source, [&](std::uint32_t bucket) -> void {
      if (bucket < Buckets) { ++expected[bucket]; }
    });
    const bool valid = std::ranges::equal(downloaded, expected);
    report_validation_point(
      technique_name, workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    static_cast<std::uint64_t>(temporary_bytes),
    [](cudaStream_t) -> void {},
    enqueue);

  append_timing_row(
    rows,
    technique_name,
    level_name,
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
auto
run_w5_select(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::string_view workload,
  std::string_view configuration,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  constexpr std::string_view element_type {"uint32"};
  if (!should_run_workload(options, workload)) { return; }

  const auto host_source = generate_raw_uint32(count, default_seed, 10U);
  device_buffer<std::uint32_t> source(count);
  device_buffer<std::uint32_t> values(count);
  device_buffer<std::uint32_t> kept_count(std::size_t {1});
  source.upload(host_source, stream);

  const mask_equals_zero_predicate<Mask> predicate {};
  std::size_t temporary_bytes {0U};
  check_cuda(
    cub::DeviceSelect::If(
      nullptr,
      temporary_bytes,
      source.data(),
      values.data(),
      kept_count.data(),
      count,
      predicate,
      stream),
    "cub::DeviceSelect::If workspace query");
  device_buffer<std::uint8_t> temporary_storage(temporary_bytes);

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    check_cuda(
      cub::DeviceSelect::If(
        temporary_storage.data(),
        temporary_bytes,
        source.data(),
        values.data(),
        kept_count.data(),
        count,
        predicate,
        target_stream),
      "cub::DeviceSelect::If");
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded_count = kept_count.download(stream);
    const auto downloaded_values = values.download(stream);
    std::vector<std::uint32_t> expected {};
    std::ranges::copy_if(
      host_source,
      std::back_inserter(expected),
      [](std::uint32_t value) -> bool { return (value & Mask) == 0U; });
    const bool valid =
      downloaded_count.size() == std::size_t {1} &&
      downloaded_count.front() == expected.size() &&
      std::ranges::equal(
        std::span {downloaded_values}.first(expected.size()),
        expected);
    report_validation_point(
      technique_name, workload, element_type, count, configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    static_cast<std::uint64_t>(temporary_bytes) + sizeof(std::uint32_t),
    [](cudaStream_t) -> void {},
    enqueue);

  const auto downloaded_count = kept_count.download(stream);
  const std::uint32_t kept =
    downloaded_count.empty() ? 0U : downloaded_count.front();
  const double algorithmic_bytes =
    4.0 * static_cast<double>(count) + 4.0 * static_cast<double>(kept);
  append_timing_row(
    rows,
    technique_name,
    level_name,
    workload,
    element_type,
    count,
    configuration,
    timing,
    algorithmic_bytes,
    copy_ceiling_gigabytes_per_second,
    options.specification_bandwidth_gigabytes_per_second);
}

auto
run_w8_normalise(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::optional<double> copy_ceiling_gigabytes_per_second,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  constexpr std::string_view workload {"w8_normalise"};
  constexpr std::string_view element_type {"float32"};
  if (!should_run_workload(options, workload)) { return; }

  const auto host_source =
    generate_small_integer_floats(count, default_seed, 11U);
  device_buffer<float> source(count);
  device_buffer<float> destination(count);
  device_buffer<float> total_sum(std::size_t {1});
  source.upload(host_source, stream);

  std::size_t temporary_bytes {0U};
  check_cuda(
    cub::DeviceReduce::Sum(
      nullptr,
      temporary_bytes,
      source.data(),
      total_sum.data(),
      count,
      stream),
    "cub::DeviceReduce::Sum w8_normalise workspace query");
  device_buffer<std::uint8_t> temporary_storage(temporary_bytes);

  const thrust::device_ptr<const float> source_begin {source.data()};
  const thrust::device_ptr<const float> source_end {source.data() + count};
  const thrust::device_ptr<float> destination_begin {destination.data()};
  const divide_by_device_scalar_functor divide_operation {
    .divisor_pointer = total_sum.data(),
  };

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    check_cuda(
      cub::DeviceReduce::Sum(
        temporary_storage.data(),
        temporary_bytes,
        source.data(),
        total_sum.data(),
        count,
        target_stream),
      "cub::DeviceReduce::Sum w8_normalise");
    thrust::transform(
      thrust::cuda::par_nosync.on(target_stream),
      source_begin,
      source_end,
      destination_begin,
      divide_operation);
    check_cuda(cudaGetLastError(), "thrust::transform w8_normalise");
  };

  if (options.validate)
  {
    enqueue(stream);
    const auto downloaded = destination.download(stream);
    const long double reference_sum = std::reduce(
      host_source.begin(),
      host_source.end(),
      0.0L,
      [](long double accumulator, float value) -> long double {
        return accumulator + static_cast<long double>(value);
      });
    std::vector<float> expected(count);
    std::ranges::transform(
      host_source,
      expected.begin(),
      [reference_sum](float value) -> float {
        return static_cast<float>(
          static_cast<long double>(value) / reference_sum);
      });
    const bool valid = std::ranges::equal(
      downloaded,
      expected,
      [](float actual, float target) -> bool {
        const float tolerance = 1.0e-5F * std::max(1.0e-7F, std::fabs(target));
        return std::fabs(actual - target) <= tolerance;
      });
    report_validation_point(
      technique_name, workload, element_type, count, default_configuration, valid);
    all_valid = all_valid && valid;
    return;
  }

  const auto timing = measure_point(
    options,
    stream,
    static_cast<std::uint64_t>(temporary_bytes) + sizeof(float),
    [](cudaStream_t) -> void {},
    enqueue);

  append_timing_row(
    rows,
    technique_name,
    level_name,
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

auto
run_cuda_libraries_suite(
  cudaStream_t stream,
  const command_line_options& options,
  std::uint32_t count,
  std::vector<benchmark_row>& rows,
  bool& all_valid) -> void
{
  std::optional<double> copy_ceiling_gigabytes_per_second {};
  run_w1_copy(
    stream, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
  run_w1_mul(
    stream, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
  run_w2_reduce_sum(
    stream, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
  run_w3_scan_sum(
    stream,
    options,
    count,
    false,
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w3_scan_sum(
    stream,
    options,
    count,
    true,
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w4_histogram_variant<256U>(
    stream,
    options,
    count,
    "w4_histogram_256_uniform",
    "256_uniform",
    false,
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w4_histogram_variant<256U>(
    stream,
    options,
    count,
    "w4_histogram_256_single",
    "256_single",
    true,
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w4_histogram_variant<4'096U>(
    stream,
    options,
    count,
    "w4_histogram_4096_uniform",
    "4096_uniform",
    false,
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w5_select<3U>(
    stream,
    options,
    count,
    "w5_select_25",
    "25_percent",
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w5_select<1U>(
    stream,
    options,
    count,
    "w5_select_50",
    "50_percent",
    copy_ceiling_gigabytes_per_second,
    rows,
    all_valid);
  run_w8_normalise(
    stream, options, count, copy_ceiling_gigabytes_per_second, rows, all_valid);
}

} // namespace vkpp::benchmarks::cuda
