// SYCL 2020 device management, USM RAII buffers, and metric measurement helpers.
#pragma once

#include "benchmark_statistics.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vkpp::benchmarks::sycl_harness
{

class benchmark_error final : public std::runtime_error
{
public:
  explicit benchmark_error(const std::string& message)
    : std::runtime_error {message}
  {}
};

[[noreturn]] inline auto fail(std::string_view message) -> void
{
  throw benchmark_error {std::string {message}};
}

template<typename Element>
class device_buffer
{
public:
  device_buffer() noexcept = default;

  device_buffer(sycl::queue& queue, std::size_t element_count)
    : context_ {queue.get_context()}
    , element_count_ {element_count}
  {
    if (element_count_ == std::size_t {0})
    {
      return;
    }
    if (element_count_ > std::numeric_limits<std::size_t>::max() / sizeof(Element))
    {
      fail("Device buffer byte size overflow");
    }
    const std::size_t allocation_bytes = element_count_ * sizeof(Element);
    pointer_ = sycl::malloc_device<Element>(element_count_, queue);
    if (pointer_ == nullptr)
    {
      fail(std::format("sycl::malloc_device failed for {} bytes", allocation_bytes));
    }
  }

  device_buffer(const device_buffer&) = delete;
  auto operator=(const device_buffer&) -> device_buffer& = delete;

  device_buffer(device_buffer&& other) noexcept
    : context_ {std::move(other.context_)}
    , pointer_ {std::exchange(other.pointer_, nullptr)}
    , element_count_ {std::exchange(other.element_count_, std::size_t {0})}
  {}

  auto operator=(device_buffer&& other) noexcept -> device_buffer&
  {
    if (this != &other)
    {
      release();
      context_       = std::move(other.context_);
      pointer_       = std::exchange(other.pointer_, nullptr);
      element_count_ = std::exchange(other.element_count_, std::size_t {0});
    }
    return *this;
  }

  ~device_buffer()
  {
    release();
  }

  [[nodiscard]] auto data() noexcept -> Element*
  {
    return pointer_;
  }

  [[nodiscard]] auto data() const noexcept -> const Element*
  {
    return pointer_;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    return element_count_;
  }

  [[nodiscard]] auto byte_size() const noexcept -> std::uint64_t
  {
    return static_cast<std::uint64_t>(element_count_) * sizeof(Element);
  }

  auto upload(sycl::queue& queue, std::span<const Element> source) -> void
  {
    if (source.size() != element_count_)
    {
      fail("Upload element count mismatch");
    }
    if (element_count_ == std::size_t {0})
    {
      return;
    }
    queue.memcpy(pointer_, source.data(), element_count_ * sizeof(Element));
    queue.wait_and_throw();
  }

  [[nodiscard]] auto download(sycl::queue& queue) const -> std::vector<Element>
  {
    std::vector<Element> result(element_count_);
    if (element_count_ == std::size_t {0})
    {
      return result;
    }
    queue.memcpy(result.data(), pointer_, element_count_ * sizeof(Element));
    queue.wait_and_throw();
    return result;
  }

  auto fill_zero(sycl::queue& queue) -> void
  {
    if (element_count_ == std::size_t {0})
    {
      return;
    }
    queue.memset(pointer_, 0, element_count_ * sizeof(Element));
    queue.wait_and_throw();
  }

private:
  auto release() noexcept -> void
  {
    if (pointer_ != nullptr && context_.has_value())
    {
      sycl::free(pointer_, *context_);
      pointer_ = nullptr;
    }
  }

  std::optional<sycl::context> context_ {};
  Element*                     pointer_ {nullptr};
  std::size_t                  element_count_ {0};
};

class raw_device_buffer
{
public:
  raw_device_buffer() noexcept = default;

  raw_device_buffer(sycl::queue& queue, std::size_t allocation_bytes)
    : context_ {queue.get_context()}
    , allocation_bytes_ {allocation_bytes}
  {
    if (allocation_bytes_ == std::size_t {0})
    {
      return;
    }
    pointer_ = sycl::malloc_device(allocation_bytes_, queue);
    if (pointer_ == nullptr)
    {
      fail(std::format("sycl::malloc_device failed for {} bytes", allocation_bytes_));
    }
  }

  raw_device_buffer(const raw_device_buffer&) = delete;
  auto operator=(const raw_device_buffer&) -> raw_device_buffer& = delete;

  raw_device_buffer(raw_device_buffer&& other) noexcept
    : context_ {std::move(other.context_)}
    , pointer_ {std::exchange(other.pointer_, nullptr)}
    , allocation_bytes_ {std::exchange(other.allocation_bytes_, std::size_t {0})}
  {}

  auto operator=(raw_device_buffer&& other) noexcept -> raw_device_buffer&
  {
    if (this != &other)
    {
      release();
      context_          = std::move(other.context_);
      pointer_          = std::exchange(other.pointer_, nullptr);
      allocation_bytes_ = std::exchange(other.allocation_bytes_, std::size_t {0});
    }
    return *this;
  }

  ~raw_device_buffer()
  {
    release();
  }

  [[nodiscard]] auto data() noexcept -> void*
  {
    return pointer_;
  }

  [[nodiscard]] auto data() const noexcept -> const void*
  {
    return pointer_;
  }

  [[nodiscard]] auto byte_size() const noexcept -> std::uint64_t
  {
    return static_cast<std::uint64_t>(allocation_bytes_);
  }

  auto fill_zero(sycl::queue& queue) -> void
  {
    if (allocation_bytes_ == std::size_t {0})
    {
      return;
    }
    queue.memset(pointer_, 0, allocation_bytes_);
    queue.wait_and_throw();
  }

private:
  auto release() noexcept -> void
  {
    if (pointer_ != nullptr && context_.has_value())
    {
      sycl::free(pointer_, *context_);
      pointer_ = nullptr;
    }
  }

  std::optional<sycl::context> context_ {};
  void*                        pointer_ {nullptr};
  std::size_t                  allocation_bytes_ {0};
};

class execution_environment
{
public:
  execution_environment()
    : device_ {select_gpu_device()}
    , context_ {device_}
    , profiling_queue_ {
        context_,
        device_,
        sycl::property_list {
          sycl::property::queue::in_order {},
          sycl::property::queue::enable_profiling {},
        },
      }
    , timing_queue_ {
        context_,
        device_,
        sycl::property_list {
          sycl::property::queue::in_order {},
        },
      }
  {}

  [[nodiscard]] auto device() const noexcept -> const sycl::device&
  {
    return device_;
  }

  [[nodiscard]] auto profiling_queue() noexcept -> sycl::queue&
  {
    return profiling_queue_;
  }

  [[nodiscard]] auto timing_queue() noexcept -> sycl::queue&
  {
    return timing_queue_;
  }

private:
  [[nodiscard]] static auto select_gpu_device() -> sycl::device
  {
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devices.empty())
    {
      fail(
        "No SYCL GPU device is visible; set ACPP_VISIBILITY_MASK (for example "
        "ACPP_VISIBILITY_MASK=cuda) so the runtime does not select the OpenMP CPU device");
    }
    return devices.front();
  }

  sycl::device  device_;
  sycl::context context_;
  sycl::queue   profiling_queue_;
  sycl::queue   timing_queue_;
};

struct point_timing_result
{
  vkpp::benchmarks::sample_summary                kernel_summary {};
  std::optional<vkpp::benchmarks::sample_summary> host_summary {};
  std::optional<double>                           pipeline_creation_nanoseconds {};
  std::uint64_t                                   workspace_bytes {};
};

[[nodiscard]] inline auto elapsed_event_nanoseconds(std::initializer_list<sycl::event> events)
  -> double
{
  double total_nanoseconds {0.0};
  std::ranges::for_each(events, [ & ](const sycl::event& event_item) -> void {
    const auto start_ticks =
      event_item.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end_ticks =
      event_item.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (end_ticks < start_ticks)
    {
      fail("SYCL event profiling end timestamp preceded start timestamp");
    }
    total_nanoseconds += static_cast<double>(end_ticks - start_ticks);
  });
  return total_nanoseconds;
}

template<typename PrepareCallable, typename ProfiledSubmitCallable, typename UnprofiledSubmitCallable>
[[nodiscard]] auto measure_point(
  execution_environment&                        environment,
  const vkpp::benchmarks::command_line_options& options,
  std::uint64_t                                 workspace_bytes,
  PrepareCallable&&                             prepare_iteration,
  ProfiledSubmitCallable&&                      submit_profiled,
  UnprofiledSubmitCallable&&                    submit_unprofiled) -> point_timing_result
{
  sycl::queue& profiling_queue = environment.profiling_queue();
  sycl::queue& timing_queue    = environment.timing_queue();

  profiling_queue.wait_and_throw();
  timing_queue.wait_and_throw();

  std::ranges::for_each(
    std::views::iota(std::size_t {0}, options.warmup_iterations),
    [ & ](std::size_t) -> void {
      prepare_iteration(profiling_queue);
      (void)submit_profiled(profiling_queue);
      profiling_queue.wait_and_throw();
    });

  std::vector<double> kernel_samples(options.timed_iterations);
  std::ranges::for_each(kernel_samples, [ & ](double& sample_nanoseconds) -> void {
    prepare_iteration(profiling_queue);
    sample_nanoseconds = submit_profiled(profiling_queue);
  });
  profiling_queue.wait_and_throw();

  const auto kernel_summary = vkpp::benchmarks::summarize_samples(kernel_samples);
  if (!kernel_summary.has_value())
  {
    fail("Failed to summarize SYCL event profiling samples");
  }

  std::ranges::for_each(
    std::views::iota(std::size_t {0}, options.warmup_iterations),
    [ & ](std::size_t) -> void {
      prepare_iteration(timing_queue);
      submit_unprofiled(timing_queue);
      timing_queue.wait_and_throw();
    });

  std::vector<double> host_samples(options.timed_iterations);
  std::ranges::for_each(host_samples, [ & ](double& sample_nanoseconds) -> void {
    prepare_iteration(timing_queue);
    const auto start_time = std::chrono::steady_clock::now();
    submit_unprofiled(timing_queue);
    timing_queue.wait_and_throw();
    const auto stop_time = std::chrono::steady_clock::now();
    sample_nanoseconds =
      std::chrono::duration<double, std::nano> {stop_time - start_time}.count();
  });

  const auto host_summary = vkpp::benchmarks::summarize_samples(host_samples);
  if (!host_summary.has_value())
  {
    fail("Failed to summarize end-to-end host timing samples");
  }

  return point_timing_result {
    .kernel_summary                = *kernel_summary,
    .host_summary                  = *host_summary,
    .pipeline_creation_nanoseconds = std::nullopt,
    .workspace_bytes               = workspace_bytes,
  };
}

} // namespace vkpp::benchmarks::sycl_harness
