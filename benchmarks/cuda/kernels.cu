// Hand-written CUDA kernels matching vkpp/fiat default algorithms (cuda_kernels, level=kernel).
#include "cuda_benchmarks.cuh"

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

constexpr std::string_view technique_name {"cuda_kernels"};
constexpr std::string_view level_name {"kernel"};

struct reduce_scratch_layout
{
  std::uint32_t counter;
  std::uint32_t result_bits;
  std::uint32_t partials[partial_group_limit];
};
static_assert(sizeof(reduce_scratch_layout) == partial_scratch_bytes);

template<typename Element>
__device__ auto
load_coherent(const Element* address) -> Element
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
  return __ldcg(address);
#else
  return *reinterpret_cast<const volatile Element*>(address);
#endif
}

__global__ auto
kernel_transform_copy(
  const float* __restrict__ input_elements,
  float* __restrict__ output_elements,
  std::uint32_t element_count) -> void
{
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < element_count)
  {
    output_elements[index] = input_elements[index];
  }
}

__global__ auto
kernel_transform_multiply(
  const float* __restrict__ input_elements,
  float* __restrict__ output_elements,
  std::uint32_t element_count,
  float factor) -> void
{
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < element_count)
  {
    output_elements[index] = input_elements[index] * factor;
  }
}

__global__ auto
kernel_transform_divide_by_device_scalar(
  const float* __restrict__ input_elements,
  float* __restrict__ output_elements,
  const float* __restrict__ divisor_pointer,
  std::uint32_t element_count) -> void
{
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < element_count)
  {
    const float divisor = *divisor_pointer;
    output_elements[index] = input_elements[index] / divisor;
  }
}

template<typename Element>
__device__ auto
block_tree_reduce_sum(Element local_value, Element* shared_values) -> Element
{
  const std::uint32_t local_index = threadIdx.x;
  __syncthreads();
  shared_values[local_index] = local_value;
  __syncthreads();

  for (std::uint32_t stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U)
  {
    if (local_index < stride)
    {
      shared_values[local_index] += shared_values[local_index + stride];
    }
    __syncthreads();
  }
  return shared_values[0];
}

template<typename Element>
__global__ auto
kernel_reduce_sum(
  const Element* __restrict__ input_elements,
  Element* __restrict__ result_element,
  void* __restrict__ scratch_storage,
  std::uint32_t element_count) -> void
{
  __shared__ Element shared_values[default_block_size];
  __shared__ std::uint32_t shared_is_last_block;

  auto* const scratch = static_cast<reduce_scratch_layout*>(scratch_storage);
  auto* const partials = reinterpret_cast<Element*>(scratch->partials);

  const std::uint32_t local_index = threadIdx.x;
  const std::uint32_t group_index = blockIdx.x;
  const std::uint32_t group_count = gridDim.x;
  const std::uint32_t stride = group_count * blockDim.x;

  Element accumulator {0};
  for (std::uint32_t index = group_index * blockDim.x + local_index;
       index < element_count;
       index += stride)
  {
    accumulator += input_elements[index];
  }

  const Element block_total = block_tree_reduce_sum(accumulator, shared_values);

  if (local_index == 0U)
  {
    partials[group_index] = block_total;
    __threadfence();
    const std::uint32_t ticket = atomicAdd(&scratch->counter, 1U);
    shared_is_last_block = (ticket == (group_count - 1U)) ? 1U : 0U;
  }
  __syncthreads();

  if (shared_is_last_block != 0U)
  {
    Element gather_accumulator {0};
    for (std::uint32_t gather_index = local_index;
         gather_index < group_count;
         gather_index += blockDim.x)
    {
      gather_accumulator += load_coherent(&partials[gather_index]);
    }

    const Element grand_total =
      block_tree_reduce_sum(gather_accumulator, shared_values);

    if (local_index == 0U)
    {
      *result_element = grand_total;
      __threadfence();
      atomicExch(&scratch->counter, 0U);
    }
  }
}

__device__ auto
block_kogge_stone_inclusive_scan(
  std::uint32_t local_value,
  std::uint32_t* shared_values) -> std::uint32_t
{
  const std::uint32_t local_index = threadIdx.x;
  __syncthreads();
  shared_values[local_index] = local_value;
  __syncthreads();

  std::uint32_t current = local_value;
  for (std::uint32_t offset = 1U; offset < blockDim.x; offset <<= 1U)
  {
    std::uint32_t next_value = current;
    if (local_index >= offset)
    {
      next_value = shared_values[local_index - offset] + current;
    }
    __syncthreads();
    shared_values[local_index] = next_value;
    __syncthreads();
    current = next_value;
  }
  return current;
}

__global__ auto
kernel_scan_upsweep(
  const std::uint32_t* __restrict__ input_elements,
  void* __restrict__ scratch_storage,
  std::uint32_t element_count) -> void
{
  __shared__ std::uint32_t shared_values[default_block_size];
  __shared__ std::uint32_t shared_is_last_block;

  auto* const scratch = static_cast<reduce_scratch_layout*>(scratch_storage);
  std::uint32_t* const partials = scratch->partials;

  const std::uint32_t local_index = threadIdx.x;
  const std::uint32_t group_index = blockIdx.x;
  const std::uint32_t group_count = gridDim.x;
  const std::uint32_t last_lane = blockDim.x - 1U;

  const std::uint32_t total_tiles = (element_count + last_lane) / blockDim.x;
  const std::uint32_t tiles_per_group =
    (total_tiles + group_count - 1U) / group_count;
  const std::uint32_t first_tile = group_index * tiles_per_group;
  const std::uint32_t end_tile =
    min(first_tile + tiles_per_group, total_tiles);

  std::uint32_t group_total {0U};
  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile)
  {
    const std::uint32_t index = tile * blockDim.x + local_index;
    const std::uint32_t item =
      (index < element_count) ? input_elements[index] : 0U;
    (void)block_kogge_stone_inclusive_scan(item, shared_values);
    const std::uint32_t tile_total = shared_values[last_lane];
    group_total = (tile == first_tile) ? tile_total : (group_total + tile_total);
  }

  if (local_index == 0U)
  {
    partials[group_index] = group_total;
    __threadfence();
    const std::uint32_t ticket = atomicAdd(&scratch->counter, 1U);
    shared_is_last_block = (ticket == (group_count - 1U)) ? 1U : 0U;
  }
  __syncthreads();

  if (shared_is_last_block != 0U)
  {
    const std::uint32_t run_length = (group_count + last_lane) / blockDim.x;
    const std::uint32_t run_first = min(local_index * run_length, group_count);
    const std::uint32_t run_end = min(run_first + run_length, group_count);

    std::uint32_t fold_total {0U};
    for (std::uint32_t fold_index = run_first;
         fold_index < run_end;
         ++fold_index)
    {
      const std::uint32_t item = load_coherent(&partials[fold_index]);
      fold_total = (fold_index == run_first) ? item : (fold_total + item);
    }

    (void)block_kogge_stone_inclusive_scan(fold_total, shared_values);
    std::uint32_t carry =
      (local_index > 0U) ? shared_values[local_index - 1U] : 0U;

    for (std::uint32_t write_index = run_first;
         write_index < run_end;
         ++write_index)
    {
      const std::uint32_t item = load_coherent(&partials[write_index]);
      partials[write_index] = carry;
      carry += item;
    }

    __syncthreads();
    if (local_index == 0U)
    {
      scratch->result_bits = shared_values[last_lane];
      __threadfence();
      atomicExch(&scratch->counter, 0U);
    }
  }
}

template<bool Exclusive>
__global__ auto
kernel_scan_downsweep(
  const std::uint32_t* __restrict__ input_elements,
  std::uint32_t* __restrict__ output_elements,
  const void* __restrict__ scratch_storage,
  std::uint32_t element_count) -> void
{
  __shared__ std::uint32_t shared_values[default_block_size];

  const auto* const scratch =
    static_cast<const reduce_scratch_layout*>(scratch_storage);
  const std::uint32_t* const partials = scratch->partials;

  const std::uint32_t local_index = threadIdx.x;
  const std::uint32_t group_index = blockIdx.x;
  const std::uint32_t group_count = gridDim.x;
  const std::uint32_t last_lane = blockDim.x - 1U;

  const std::uint32_t total_tiles = (element_count + last_lane) / blockDim.x;
  const std::uint32_t tiles_per_group =
    (total_tiles + group_count - 1U) / group_count;
  const std::uint32_t first_tile = group_index * tiles_per_group;
  const std::uint32_t end_tile =
    min(first_tile + tiles_per_group, total_tiles);

  std::uint32_t carry = partials[group_index];

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile)
  {
    const std::uint32_t index = tile * blockDim.x + local_index;
    const bool in_range = index < element_count;
    const std::uint32_t item = in_range ? input_elements[index] : 0U;
    const std::uint32_t inclusive =
      block_kogge_stone_inclusive_scan(item, shared_values);
    const std::uint32_t tile_total = shared_values[last_lane];

    std::uint32_t prefix {0U};
    if constexpr (Exclusive)
    {
      prefix = (local_index > 0U)
        ? (carry + shared_values[local_index - 1U])
        : carry;
    }
    else
    {
      prefix = carry + inclusive;
    }

    if (in_range)
    {
      output_elements[index] = prefix;
    }
    carry += tile_total;
  }
}

template<std::uint32_t Buckets>
__global__ auto
kernel_histogram_privatized(
  const std::uint32_t* __restrict__ input_elements,
  std::uint32_t* __restrict__ bucket_counts,
  std::uint32_t element_count) -> void
{
  __shared__ std::uint32_t shared_counts[Buckets];

  const std::uint32_t local_index = threadIdx.x;
  for (std::uint32_t slot = local_index; slot < Buckets; slot += blockDim.x)
  {
    shared_counts[slot] = 0U;
  }
  __syncthreads();

  const std::uint32_t index = blockIdx.x * blockDim.x + local_index;
  if (index < element_count)
  {
    const std::uint32_t bucket = input_elements[index];
    if (bucket < Buckets)
    {
      atomicAdd(&shared_counts[bucket], 1U);
    }
  }
  __syncthreads();

  for (std::uint32_t slot = local_index; slot < Buckets; slot += blockDim.x)
  {
    const std::uint32_t local_count = shared_counts[slot];
    atomicAdd(&bucket_counts[slot], local_count);
  }
}

template<std::uint32_t Mask>
__global__ auto
kernel_predicate_mask_zero(
  const std::uint32_t* __restrict__ input_elements,
  std::uint32_t* __restrict__ output_flags,
  std::uint32_t element_count) -> void
{
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < element_count)
  {
    output_flags[index] = ((input_elements[index] & Mask) == 0U) ? 1U : 0U;
  }
}

__global__ auto
kernel_scatter_compacted(
  const std::uint32_t* __restrict__ input_elements,
  std::uint32_t* __restrict__ output_elements,
  const std::uint32_t* __restrict__ flags,
  const std::uint32_t* __restrict__ indices,
  std::uint32_t* __restrict__ kept_count,
  std::uint32_t element_count) -> void
{
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < element_count)
  {
    const std::uint32_t flag = flags[index];
    const std::uint32_t destination = indices[index];
    if (flag != 0U)
    {
      output_elements[destination] = input_elements[index];
    }
    if ((index + 1U) == element_count)
    {
      kept_count[0] = destination + flag;
    }
  }
}

[[nodiscard]]
auto
elementwise_grid_size(std::uint32_t element_count) -> std::uint32_t
{
  return (element_count + default_block_size - 1U) / default_block_size;
}

[[nodiscard]]
auto
grid_stride_grid_size(std::uint32_t element_count) -> std::uint32_t
{
  const std::uint32_t needed_blocks = elementwise_grid_size(element_count);
  return std::max(1U, std::min(needed_blocks, partial_group_limit));
}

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

  const std::uint32_t blocks = elementwise_grid_size(count);
  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_transform_copy<<<blocks, default_block_size, 0, target_stream>>>(
      source.data(), destination.data(), count);
    check_cuda(cudaGetLastError(), "kernel_transform_copy launch");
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

  const std::uint32_t blocks = elementwise_grid_size(count);
  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_transform_multiply<<<blocks, default_block_size, 0, target_stream>>>(
      source.data(), destination.data(), count, scalar);
    check_cuda(cudaGetLastError(), "kernel_transform_multiply launch");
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
  device_buffer<std::uint8_t> scratch(partial_scratch_bytes);
  source.upload(host_source, stream);
  scratch.zero_async(stream);
  check_cuda(cudaStreamSynchronize(stream), "scratch zero sync");

  const std::uint32_t blocks = grid_stride_grid_size(count);
  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_reduce_sum<std::uint32_t>
      <<<blocks, default_block_size, 0, target_stream>>>(
        source.data(), result.data(), scratch.data(), count);
    check_cuda(cudaGetLastError(), "kernel_reduce_sum<uint32_t> launch");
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
    static_cast<std::uint64_t>(partial_scratch_bytes),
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
  device_buffer<std::uint8_t> scratch(partial_scratch_bytes);
  source.upload(host_source, stream);
  scratch.zero_async(stream);
  check_cuda(cudaStreamSynchronize(stream), "scratch zero sync");

  const std::uint32_t blocks = grid_stride_grid_size(count);
  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_scan_upsweep<<<blocks, default_block_size, 0, target_stream>>>(
      source.data(), scratch.data(), count);
    check_cuda(cudaGetLastError(), "kernel_scan_upsweep launch");
    if (exclusive)
    {
      kernel_scan_downsweep<true>
        <<<blocks, default_block_size, 0, target_stream>>>(
          source.data(), destination.data(), scratch.data(), count);
    }
    else
    {
      kernel_scan_downsweep<false>
        <<<blocks, default_block_size, 0, target_stream>>>(
          source.data(), destination.data(), scratch.data(), count);
    }
    check_cuda(cudaGetLastError(), "kernel_scan_downsweep launch");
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
    static_cast<std::uint64_t>(partial_scratch_bytes),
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
  device_buffer<std::uint32_t> histogram_output(Buckets);
  source.upload(host_source, stream);

  const std::uint32_t blocks = elementwise_grid_size(count);
  const auto prepare = [&](cudaStream_t target_stream) -> void {
    histogram_output.zero_async(target_stream);
  };
  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_histogram_privatized<Buckets>
      <<<blocks, default_block_size, 0, target_stream>>>(
        source.data(), histogram_output.data(), count);
    check_cuda(cudaGetLastError(), "kernel_histogram_privatized launch");
  };

  if (options.validate)
  {
    prepare(stream);
    enqueue(stream);
    const auto downloaded = histogram_output.download(stream);
    std::vector<std::uint32_t> expected(Buckets, 0U);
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
    0ULL,
    prepare,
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
  device_buffer<std::uint32_t> flags(count);
  device_buffer<std::uint32_t> indices(count);
  device_buffer<std::uint32_t> values(count);
  device_buffer<std::uint32_t> kept_count(std::size_t {1});
  device_buffer<std::uint8_t> scratch(partial_scratch_bytes);
  source.upload(host_source, stream);
  scratch.zero_async(stream);
  check_cuda(cudaStreamSynchronize(stream), "scratch zero sync");

  const std::uint32_t elementwise_blocks = elementwise_grid_size(count);
  const std::uint32_t scan_blocks = grid_stride_grid_size(count);

  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_predicate_mask_zero<Mask>
      <<<elementwise_blocks, default_block_size, 0, target_stream>>>(
        source.data(), flags.data(), count);
    check_cuda(cudaGetLastError(), "kernel_predicate_mask_zero launch");

    kernel_scan_upsweep<<<scan_blocks, default_block_size, 0, target_stream>>>(
      flags.data(), scratch.data(), count);
    check_cuda(cudaGetLastError(), "kernel_scan_upsweep launch");

    kernel_scan_downsweep<true>
      <<<scan_blocks, default_block_size, 0, target_stream>>>(
        flags.data(), indices.data(), scratch.data(), count);
    check_cuda(cudaGetLastError(), "kernel_scan_downsweep<true> launch");

    kernel_scatter_compacted
      <<<elementwise_blocks, default_block_size, 0, target_stream>>>(
        source.data(),
        values.data(),
        flags.data(),
        indices.data(),
        kept_count.data(),
        count);
    check_cuda(cudaGetLastError(), "kernel_scatter_compacted launch");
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
    static_cast<std::uint64_t>(partial_scratch_bytes),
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
  device_buffer<std::uint8_t> scratch(partial_scratch_bytes);
  source.upload(host_source, stream);
  scratch.zero_async(stream);
  check_cuda(cudaStreamSynchronize(stream), "scratch zero sync");

  const std::uint32_t reduce_blocks = grid_stride_grid_size(count);
  const std::uint32_t elementwise_blocks = elementwise_grid_size(count);
  const auto enqueue = [&](cudaStream_t target_stream) -> void {
    kernel_reduce_sum<float>
      <<<reduce_blocks, default_block_size, 0, target_stream>>>(
        source.data(), total_sum.data(), scratch.data(), count);
    check_cuda(cudaGetLastError(), "kernel_reduce_sum<float> launch");

    kernel_transform_divide_by_device_scalar
      <<<elementwise_blocks, default_block_size, 0, target_stream>>>(
        source.data(), destination.data(), total_sum.data(), count);
    check_cuda(
      cudaGetLastError(), "kernel_transform_divide_by_device_scalar launch");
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
    static_cast<std::uint64_t>(partial_scratch_bytes),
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
run_cuda_kernels_suite(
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
