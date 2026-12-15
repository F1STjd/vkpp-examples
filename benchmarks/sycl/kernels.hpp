// Hand-written SYCL 2020 kernels matching fiat templates and vkpp defaults.
#pragma once

#include "harness.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace vkpp::benchmarks::sycl_kernels
{

inline constexpr std::uint32_t default_block_size {256U};
inline constexpr std::uint32_t partial_group_limit {1'024U};
inline constexpr std::size_t   partial_scratch_bytes {
  std::size_t {8} + std::size_t {4} * std::size_t {partial_group_limit}
};
static_assert(partial_scratch_bytes == std::size_t {4'104}, "counter + result + partials");

template<typename Element>
struct alignas(4) partial_scratch
{
  std::uint32_t counter;
  Element       result;
  std::array<Element, partial_group_limit> partials;
};

static_assert(sizeof(partial_scratch<std::uint32_t>) == std::size_t {4'104});
static_assert(sizeof(partial_scratch<float>) == std::size_t {4'104});
static_assert(offsetof(partial_scratch<std::uint32_t>, counter) == std::size_t {0});
static_assert(offsetof(partial_scratch<std::uint32_t>, result) == std::size_t {4});
static_assert(offsetof(partial_scratch<std::uint32_t>, partials) == std::size_t {8});

[[nodiscard]] inline auto linear_group_count(std::uint32_t element_count) noexcept -> std::uint32_t
{
  if (element_count == 0U)
  {
    return 1U;
  }
  const std::uint64_t rounded =
    static_cast<std::uint64_t>(element_count) + static_cast<std::uint64_t>(default_block_size - 1U);
  return static_cast<std::uint32_t>(rounded / static_cast<std::uint64_t>(default_block_size));
}

[[nodiscard]] inline auto grid_stride_group_count(std::uint32_t element_count) noexcept
  -> std::uint32_t
{
  return std::min(partial_group_limit, linear_group_count(element_count));
}

template<typename Element>
[[nodiscard]] inline auto workgroup_tree_reduce(
  sycl::nd_item<1>                   item,
  const sycl::local_accessor<Element, 1>&  shared_values,
  Element                            local_value) -> Element
{
  const std::uint32_t local_index = static_cast<std::uint32_t>(item.get_local_id(0));
  sycl::group_barrier(item.get_group());
  shared_values[local_index] = local_value;
  sycl::group_barrier(item.get_group());

  for (std::uint32_t stride = default_block_size >> 1U; stride > 0U; stride >>= 1U)
  {
    if (local_index < stride)
    {
      shared_values[local_index] = shared_values[local_index] + shared_values[local_index + stride];
    }
    sycl::group_barrier(item.get_group());
  }

  return shared_values[0U];
}

template<typename Element>
[[nodiscard]] inline auto workgroup_kogge_stone_inclusive_scan(
  sycl::nd_item<1>                   item,
  const sycl::local_accessor<Element, 1>&  shared_values,
  Element                            local_value) -> Element
{
  const std::uint32_t local_index = static_cast<std::uint32_t>(item.get_local_id(0));
  sycl::group_barrier(item.get_group());
  shared_values[local_index] = local_value;
  sycl::group_barrier(item.get_group());

  Element current = local_value;
  for (std::uint32_t offset = 1U; offset < default_block_size; offset <<= 1U)
  {
    if (local_index >= offset)
    {
      const Element peer = shared_values[local_index - offset];
      current            = peer + current;
    }
    sycl::group_barrier(item.get_group());
    shared_values[local_index] = current;
    sycl::group_barrier(item.get_group());
  }

  return current;
}

class transform_copy_kernel;
class transform_multiply_kernel;
class reduce_sum_kernel;
template<bool Exclusive>
class scan_upsweep_kernel;
template<bool Exclusive>
class scan_downsweep_kernel;
template<std::uint32_t Buckets>
class histogram_privatized_kernel;
class predicate_mask_kernel;
class scatter_compact_kernel;
class transform_normalise_kernel;

inline auto submit_transform_copy(
  sycl::queue&  queue,
  const float*  input_elements,
  float*        output_elements,
  std::uint32_t element_count) -> sycl::event
{
  const std::size_t global_work_items =
    static_cast<std::size_t>(linear_group_count(element_count)) *
    static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    command_group.parallel_for<transform_copy_kernel>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t index = static_cast<std::uint32_t>(item.get_global_id(0));
        if (index < element_count)
        {
          output_elements[index] = input_elements[index];
        }
      });
  });
}

inline auto submit_transform_multiply(
  sycl::queue&  queue,
  const float*  input_elements,
  float*        output_elements,
  float         factor,
  std::uint32_t element_count) -> sycl::event
{
  const std::size_t global_work_items =
    static_cast<std::size_t>(linear_group_count(element_count)) *
    static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    command_group.parallel_for<transform_multiply_kernel>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t index = static_cast<std::uint32_t>(item.get_global_id(0));
        if (index < element_count)
        {
          output_elements[index] = input_elements[index] * factor;
        }
      });
  });
}

template<typename Element>
inline auto submit_reduce_sum(
  sycl::queue&              queue,
  const Element*            input_elements,
  Element*                  result_scalar,
  partial_scratch<Element>* scratch,
  std::uint32_t             element_count) -> sycl::event
{
  const std::uint32_t group_count = grid_stride_group_count(element_count);
  const std::size_t   global_work_items =
    static_cast<std::size_t>(group_count) * static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    sycl::local_accessor<Element, 1>       shared_values {
      sycl::range<1> {static_cast<std::size_t>(default_block_size)},
      command_group,
    };
    sycl::local_accessor<std::uint32_t, 1> shared_flag {
      sycl::range<1> {std::size_t {1}},
      command_group,
    };

    command_group.parallel_for<reduce_sum_kernel>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t local_index  = static_cast<std::uint32_t>(item.get_local_id(0));
        const std::uint32_t group_index  = static_cast<std::uint32_t>(item.get_group(0));
        const std::uint32_t active_groups = static_cast<std::uint32_t>(item.get_group_range(0));

        const Element       identity = Element {0};
        Element             accumulator = identity;
        const std::uint32_t start  = group_index * default_block_size + local_index;
        const std::uint32_t stride = active_groups * default_block_size;

        for (std::uint32_t index = start; index < element_count; index += stride)
        {
          accumulator = accumulator + input_elements[index];
        }

        const Element group_value = workgroup_tree_reduce(item, shared_values, accumulator);

        if (local_index == 0U)
        {
          sycl::atomic_ref<
            Element,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            partial_slot {scratch->partials[group_index]};
          partial_slot.store(group_value, sycl::memory_order::relaxed);

          sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);

          sycl::atomic_ref<
            std::uint32_t,
            sycl::memory_order::acq_rel,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            counter_ref {scratch->counter};
          const std::uint32_t ticket = counter_ref.fetch_add(1U, sycl::memory_order::acq_rel);
          shared_flag[0U]            = (ticket == (active_groups - 1U)) ? 1U : 0U;
        }

        sycl::group_barrier(item.get_group());

        if (shared_flag[0U] != 0U)
        {
          sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

          Element gather_accumulator = identity;
          for (std::uint32_t gather_index = local_index;
               gather_index < active_groups;
               gather_index += default_block_size)
          {
            sycl::atomic_ref<
              Element,
              sycl::memory_order::relaxed,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              gather_slot {scratch->partials[gather_index]};
            const Element partial_value = gather_slot.load(sycl::memory_order::relaxed);
            gather_accumulator          = gather_accumulator + partial_value;
          }

          const Element grand_total =
            workgroup_tree_reduce(item, shared_values, gather_accumulator);

          if (local_index == 0U)
          {
            *result_scalar = grand_total;
            sycl::atomic_ref<
              std::uint32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              counter_ref {scratch->counter};
            counter_ref.store(0U, sycl::memory_order::release);
          }
        }
      });
  });
}

template<bool Exclusive>
inline auto submit_scan_upsweep(
  sycl::queue&                    queue,
  const std::uint32_t*            input_elements,
  partial_scratch<std::uint32_t>* scratch,
  std::uint32_t                   element_count) -> sycl::event
{
  const std::uint32_t group_count = grid_stride_group_count(element_count);
  const std::size_t   global_work_items =
    static_cast<std::size_t>(group_count) * static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    sycl::local_accessor<std::uint32_t, 1> shared_values {
      sycl::range<1> {static_cast<std::size_t>(default_block_size)},
      command_group,
    };
    sycl::local_accessor<std::uint32_t, 1> shared_flag {
      sycl::range<1> {std::size_t {1}},
      command_group,
    };

    command_group.parallel_for<scan_upsweep_kernel<Exclusive>>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t local_index   = static_cast<std::uint32_t>(item.get_local_id(0));
        const std::uint32_t group_index   = static_cast<std::uint32_t>(item.get_group(0));
        const std::uint32_t active_groups = static_cast<std::uint32_t>(item.get_group_range(0));
        const std::uint32_t last_lane     = default_block_size - 1U;
        const std::uint32_t identity      = 0U;

        const std::uint32_t total_tiles = (element_count + last_lane) / default_block_size;
        const std::uint32_t tiles_per_group =
          (total_tiles + (active_groups - 1U)) / active_groups;
        const std::uint32_t first_tile = group_index * tiles_per_group;
        const std::uint32_t end_tile   = std::min(first_tile + tiles_per_group, total_tiles);

        std::uint32_t group_total = identity;
        for (std::uint32_t tile = first_tile; tile < end_tile; ++tile)
        {
          const std::uint32_t element_index = tile * default_block_size + local_index;
          const std::uint32_t loaded_value =
            (element_index < element_count) ? input_elements[element_index] : identity;
          (void)workgroup_kogge_stone_inclusive_scan(item, shared_values, loaded_value);
          const std::uint32_t tile_total = shared_values[last_lane];
          group_total = (tile == first_tile) ? tile_total : (group_total + tile_total);
        }

        if (local_index == 0U)
        {
          sycl::atomic_ref<
            std::uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            partial_slot {scratch->partials[group_index]};
          partial_slot.store(group_total, sycl::memory_order::relaxed);

          sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);

          sycl::atomic_ref<
            std::uint32_t,
            sycl::memory_order::acq_rel,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            counter_ref {scratch->counter};
          const std::uint32_t ticket = counter_ref.fetch_add(1U, sycl::memory_order::acq_rel);
          shared_flag[0U]            = (ticket == (active_groups - 1U)) ? 1U : 0U;
        }

        sycl::group_barrier(item.get_group());

        if (shared_flag[0U] != 0U)
        {
          sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

          const std::uint32_t run_length =
            (active_groups + last_lane) / default_block_size;
          const std::uint32_t run_first = std::min(local_index * run_length, active_groups);
          const std::uint32_t run_end   = std::min(run_first + run_length, active_groups);

          std::uint32_t fold_total = identity;
          for (std::uint32_t index = run_first; index < run_end; ++index)
          {
            sycl::atomic_ref<
              std::uint32_t,
              sycl::memory_order::relaxed,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              partial_slot {scratch->partials[index]};
            const std::uint32_t partial_value = partial_slot.load(sycl::memory_order::relaxed);
            fold_total = (index == run_first) ? partial_value : (fold_total + partial_value);
          }

          (void)workgroup_kogge_stone_inclusive_scan(item, shared_values, fold_total);
          const std::uint32_t seed =
            (local_index > 0U) ? shared_values[local_index - 1U] : identity;

          std::uint32_t carry = seed;
          for (std::uint32_t index = run_first; index < run_end; ++index)
          {
            sycl::atomic_ref<
              std::uint32_t,
              sycl::memory_order::relaxed,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              partial_slot {scratch->partials[index]};
            const std::uint32_t partial_value = partial_slot.load(sycl::memory_order::relaxed);
            partial_slot.store(carry, sycl::memory_order::relaxed);
            carry = carry + partial_value;
          }

          sycl::group_barrier(item.get_group());

          if (local_index == 0U)
          {
            scratch->result = shared_values[last_lane];
            sycl::atomic_ref<
              std::uint32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              counter_ref {scratch->counter};
            counter_ref.store(0U, sycl::memory_order::release);
          }
        }
      });
  });
}

template<bool Exclusive>
inline auto submit_scan_downsweep(
  sycl::queue&                    queue,
  const std::uint32_t*            input_elements,
  std::uint32_t*                  output_elements,
  partial_scratch<std::uint32_t>* scratch,
  std::uint32_t                   element_count) -> sycl::event
{
  const std::uint32_t group_count = grid_stride_group_count(element_count);
  const std::size_t   global_work_items =
    static_cast<std::size_t>(group_count) * static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    sycl::local_accessor<std::uint32_t, 1> shared_values {
      sycl::range<1> {static_cast<std::size_t>(default_block_size)},
      command_group,
    };

    command_group.parallel_for<scan_downsweep_kernel<Exclusive>>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t local_index   = static_cast<std::uint32_t>(item.get_local_id(0));
        const std::uint32_t group_index   = static_cast<std::uint32_t>(item.get_group(0));
        const std::uint32_t active_groups = static_cast<std::uint32_t>(item.get_group_range(0));
        const std::uint32_t last_lane     = default_block_size - 1U;
        const std::uint32_t identity      = 0U;

        const std::uint32_t total_tiles = (element_count + last_lane) / default_block_size;
        const std::uint32_t tiles_per_group =
          (total_tiles + (active_groups - 1U)) / active_groups;
        const std::uint32_t first_tile = group_index * tiles_per_group;
        const std::uint32_t end_tile   = std::min(first_tile + tiles_per_group, total_tiles);

        std::uint32_t carry = scratch->partials[group_index];

        for (std::uint32_t tile = first_tile; tile < end_tile; ++tile)
        {
          const std::uint32_t element_index = tile * default_block_size + local_index;
          const bool          in_range      = element_index < element_count;
          const std::uint32_t loaded_value  = in_range ? input_elements[element_index] : identity;

          const std::uint32_t inclusive_local =
            workgroup_kogge_stone_inclusive_scan(item, shared_values, loaded_value);
          const std::uint32_t tile_total = shared_values[last_lane];

          std::uint32_t prefix_value = identity;
          if constexpr (Exclusive)
          {
            prefix_value =
              (local_index > 0U) ? (carry + shared_values[local_index - 1U]) : carry;
          }
          else
          {
            prefix_value = carry + inclusive_local;
          }

          if (in_range)
          {
            output_elements[element_index] = prefix_value;
          }

          carry = carry + tile_total;
        }
      });
  });
}

template<std::uint32_t Buckets>
inline auto submit_histogram_privatized(
  sycl::queue&         queue,
  const std::uint32_t* input_elements,
  std::uint32_t*       bucket_counts,
  std::uint32_t        element_count) -> sycl::event
{
  const std::size_t global_work_items =
    static_cast<std::size_t>(linear_group_count(element_count)) *
    static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    sycl::local_accessor<std::uint32_t, 1> shared_counts {
      sycl::range<1> {static_cast<std::size_t>(Buckets)},
      command_group,
    };

    command_group.parallel_for<histogram_privatized_kernel<Buckets>>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t local_index = static_cast<std::uint32_t>(item.get_local_id(0));
        const std::uint32_t global_index = static_cast<std::uint32_t>(item.get_global_id(0));

        for (std::uint32_t slot = local_index; slot < Buckets; slot += default_block_size)
        {
          shared_counts[slot] = 0U;
        }
        sycl::group_barrier(item.get_group());

        if (global_index < element_count)
        {
          const std::uint32_t bucket = input_elements[global_index];
          if (bucket < Buckets)
          {
            sycl::atomic_ref<
              std::uint32_t,
              sycl::memory_order::relaxed,
              sycl::memory_scope::work_group,
              sycl::access::address_space::local_space>
              local_bucket {shared_counts[bucket]};
            (void)local_bucket.fetch_add(1U, sycl::memory_order::relaxed);
          }
        }

        sycl::group_barrier(item.get_group());

        for (std::uint32_t slot = local_index; slot < Buckets; slot += default_block_size)
        {
          const std::uint32_t local_count = shared_counts[slot];
          sycl::atomic_ref<
            std::uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            global_bucket {bucket_counts[slot]};
          (void)global_bucket.fetch_add(local_count, sycl::memory_order::relaxed);
        }
      });
  });
}

inline auto submit_predicate_mask(
  sycl::queue&         queue,
  const std::uint32_t* input_elements,
  std::uint32_t*       flags,
  std::uint32_t        mask,
  std::uint32_t        element_count) -> sycl::event
{
  const std::size_t global_work_items =
    static_cast<std::size_t>(linear_group_count(element_count)) *
    static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    command_group.parallel_for<predicate_mask_kernel>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t index = static_cast<std::uint32_t>(item.get_global_id(0));
        if (index < element_count)
        {
          flags[index] = ((input_elements[index] & mask) == 0U) ? 1U : 0U;
        }
      });
  });
}

inline auto submit_scatter_compact(
  sycl::queue&         queue,
  const std::uint32_t* input_elements,
  std::uint32_t*       output_elements,
  const std::uint32_t* flags,
  const std::uint32_t* indices,
  std::uint32_t*       kept_count,
  std::uint32_t        element_count) -> sycl::event
{
  const std::size_t global_work_items =
    static_cast<std::size_t>(linear_group_count(element_count)) *
    static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    command_group.parallel_for<scatter_compact_kernel>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t index = static_cast<std::uint32_t>(item.get_global_id(0));
        if (index < element_count)
        {
          const std::uint32_t flag        = flags[index];
          const std::uint32_t destination = indices[index];
          if (flag != 0U)
          {
            output_elements[destination] = input_elements[index];
          }
          if ((index + 1U) == element_count)
          {
            kept_count[0U] = destination + flag;
          }
        }
      });
  });
}

inline auto submit_transform_normalise(
  sycl::queue&  queue,
  const float*  input_elements,
  float*        output_elements,
  const float*  total_scalar,
  std::uint32_t element_count) -> sycl::event
{
  const std::size_t global_work_items =
    static_cast<std::size_t>(linear_group_count(element_count)) *
    static_cast<std::size_t>(default_block_size);
  const sycl::nd_range<1> launch_range {
    sycl::range<1> {global_work_items},
    sycl::range<1> {static_cast<std::size_t>(default_block_size)},
  };

  return queue.submit([ & ](sycl::handler& command_group) -> void {
    command_group.parallel_for<transform_normalise_kernel>(
      launch_range,
      [ = ](sycl::nd_item<1> item) -> void {
        const std::uint32_t index = static_cast<std::uint32_t>(item.get_global_id(0));
        if (index < element_count)
        {
          const float divisor    = *total_scalar;
          output_elements[index] = input_elements[index] / divisor;
        }
      });
  });
}

} // namespace vkpp::benchmarks::sycl_kernels
