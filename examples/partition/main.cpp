import std;

import vkpp.diagnostics;
import vkpp.gpu;
import fiat;

namespace
{

constexpr std::uint32_t bucket_count {256U};
constexpr std::uint32_t element_count {256U * 1'024U + 17U};

constexpr auto partition_graph = fiat::stable_bucket_partition<bucket_count, 1U>(
  element_count, fiat::digit<8U> {}, 0U);
constexpr auto workgroup_partition_graph = fiat::stable_bucket_partition<
  bucket_count,
  1U,
  fiat::forced_path_t<fiat::collective_method::workgroup>
>(element_count, fiat::digit<8U> {}, 0U);
constexpr auto chained_partition_graph = fiat::stable_bucket_partition<
  bucket_count,
  1U,
  fiat::device_chosen_t,
  fiat::default_items_per_invocation,
  fiat::forced_scan_method_t<fiat::scan_method::chained_scan>
>(element_count, fiat::digit<8U> {}, 0U);

constexpr auto wide_partition_graph =
  fiat::stable_bucket_partition<std::uint64_t, bucket_count, 1U>(
    element_count, fiat::digit<8U> {}, 0U);

static_assert(partition_graph.analysis.requirements.table_bytes == 66'560UZ);
static_assert(partition_graph.analysis.requirements.scratch_bytes == 4'104UZ);
static_assert(partition_graph.analysis.requirements.ping_pong_bytes == 0UZ);
static_assert(
  partition_graph.analysis.requirements.chained_bytes == 4'194'308UZ);
static_assert(partition_graph.analysis.dispatch_count == 4UZ);
static_assert(partition_graph.analysis.barrier_count == 3UZ);
static_assert(
  chained_partition_graph.analysis.requirements.table_bytes == 133'120UZ);
static_assert(
  chained_partition_graph.analysis.requirements.scratch_bytes == 0UZ);
static_assert(
  chained_partition_graph.analysis.requirements.ping_pong_bytes == 0UZ);
static_assert(
  chained_partition_graph.analysis.requirements.chained_bytes == 4'194'308UZ);
static_assert(chained_partition_graph.analysis.dispatch_count == 3UZ);
static_assert(chained_partition_graph.analysis.barrier_count == 2UZ);

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  const auto source           = [] -> auto { return partition_graph; };
  const auto workgroup_source = [] -> auto {
    return workgroup_partition_graph;
  };
  const auto chained_source = [] -> auto { return chained_partition_graph; };
  const auto wide_source    = [] -> auto { return wide_partition_graph; };

  auto host_keys =
    std::views::iota(0U, element_count) |
    std::views::transform([](std::uint32_t index) -> std::uint32_t {
      return index % bucket_count;
    }) |
    std::ranges::to<std::vector>();
  auto host_companions =
    std::views::iota(0U, element_count) | std::ranges::to<std::vector>();

  auto keys_input            = context.upload<std::uint32_t>(host_keys);
  auto companions_input      = context.upload<std::uint32_t>(host_companions);
  auto keys_output           = context.allocate<std::uint32_t>(element_count);
  auto companions_output     = context.allocate<std::uint32_t>(element_count);
  auto workgroup_keys_output = context.allocate<std::uint32_t>(element_count);
  auto workgroup_companions_output =
    context.allocate<std::uint32_t>(element_count);
  auto chained_keys_output = context.allocate<std::uint32_t>(element_count);
  auto chained_companions_output =
    context.allocate<std::uint32_t>(element_count);
  if (
    !keys_input ||
    !companions_input ||
    !keys_output ||
    !companions_output ||
    !workgroup_keys_output ||
    !workgroup_companions_output ||
    !chained_keys_output ||
    !chained_companions_output)
  {
    return false;
  }

  const auto sizes = vkpp::gpu::workspace_requirements(
    context,
    source,
    *keys_input,
    *companions_input,
    *keys_output,
    *companions_output);
  std::println(
    "workspace: table {}, ping_pong {}, scratch {}, chained {}",
    sizes.table_bytes,
    sizes.ping_pong_bytes,
    sizes.scratch_bytes,
    sizes.chained_bytes);

  auto workspace = context.allocate_workspace(sizes);
  if (!workspace) { return false; }
  const auto chained_sizes = vkpp::gpu::workspace_requirements(
    context,
    chained_source,
    *keys_input,
    *companions_input,
    *chained_keys_output,
    *chained_companions_output);
  std::println(
    "chained workspace: table {}, ping_pong {}, scratch {}, chained {}",
    chained_sizes.table_bytes,
    chained_sizes.ping_pong_bytes,
    chained_sizes.scratch_bytes,
    chained_sizes.chained_bytes);

  auto chained_workspace = context.allocate_workspace(chained_sizes);
  if (!chained_workspace) { return false; }

  const auto status = vkpp::gpu::run(
    context,
    source,
    *workspace,
    vkpp::gpu::zip(*keys_input, *companions_input),
    *keys_output,
    *companions_output);
  if (!status) { return false; }

  const auto workgroup_status = vkpp::gpu::run(
    context,
    workgroup_source,
    *workspace,
    vkpp::gpu::zip(*keys_input, *companions_input),
    *workgroup_keys_output,
    *workgroup_companions_output);
  if (!workgroup_status) { return false; }

  const auto chained_status = vkpp::gpu::run(
    context,
    chained_source,
    *chained_workspace,
    vkpp::gpu::zip(*keys_input, *companions_input),
    *chained_keys_output,
    *chained_companions_output);
  if (!chained_status) { return false; }

  auto downloaded_keys           = context.download(*keys_output);
  auto downloaded_companions     = context.download(*companions_output);
  auto downloaded_workgroup_keys = context.download(*workgroup_keys_output);
  auto downloaded_workgroup_companions =
    context.download(*workgroup_companions_output);
  auto downloaded_chained_keys = context.download(*chained_keys_output);
  auto downloaded_chained_companions =
    context.download(*chained_companions_output);
  if (
    !downloaded_keys ||
    !downloaded_companions ||
    !downloaded_workgroup_keys ||
    !downloaded_workgroup_companions ||
    !downloaded_chained_keys ||
    !downloaded_chained_companions)
  {
    return false;
  }
  if (
    downloaded_keys->size() != element_count ||
    downloaded_companions->size() != element_count ||
    downloaded_workgroup_keys->size() != element_count ||
    downloaded_workgroup_companions->size() != element_count ||
    downloaded_chained_keys->size() != element_count ||
    downloaded_chained_companions->size() != element_count)
  {
    return false;
  }

  const auto& result_keys       = *downloaded_keys;
  const auto& result_companions = *downloaded_companions;

  const bool wide_exact = [ & ] -> bool {
    auto wide_host_keys =
      std::views::iota(std::uint64_t {0}, std::uint64_t {element_count}) |
      std::views::transform([](std::uint64_t index) -> std::uint64_t {
        return (index << 32U) | (index % bucket_count);
      }) |
      std::ranges::to<std::vector>();
    auto wide_keys_input  = context.upload<std::uint64_t>(wide_host_keys);
    auto wide_keys_output = context.allocate<std::uint64_t>(element_count);
    auto wide_companions_output =
      context.allocate<std::uint32_t>(element_count);
    if (!wide_keys_input || !wide_keys_output || !wide_companions_output)
    {
      return false;
    }
    const auto wide_sizes = vkpp::gpu::workspace_requirements(
      context,
      wide_source,
      *wide_keys_input,
      *companions_input,
      *wide_keys_output,
      *wide_companions_output);
    auto wide_workspace = context.allocate_workspace(wide_sizes);
    if (!wide_workspace) { return false; }
    const auto wide_status = vkpp::gpu::run(
      context,
      wide_source,
      *wide_workspace,
      vkpp::gpu::zip(*wide_keys_input, *companions_input),
      *wide_keys_output,
      *wide_companions_output);
    if (!wide_status) { return false; }
    auto downloaded_wide_keys       = context.download(*wide_keys_output);
    auto downloaded_wide_companions = context.download(*wide_companions_output);
    if (!downloaded_wide_keys || !downloaded_wide_companions) { return false; }
    return std::ranges::equal(
             *downloaded_wide_keys,
             result_keys,
             {},
             [](std::uint64_t key) -> std::uint64_t {
               return key & 0xFF'FF'FF'FFULL;
             }) &&
           std::ranges::equal(*downloaded_wide_companions, result_companions);
  }();

  const bool exact = std::ranges::all_of(
    std::views::indices(bucket_count), [ & ](std::uint32_t bucket) -> bool {
      const std::uint32_t bucket_size {1'024U + (bucket < 17U ? 1U : 0U)};
      const std::uint32_t bucket_base {
        1'024U * bucket + std::min(bucket, 17U),
      };
      return std::ranges::all_of(
        std::views::indices(bucket_size), [ & ](std::uint32_t rank) -> bool {
          const std::uint32_t position {bucket_base + rank};
          return result_keys[ position ] == bucket &&
                 result_companions[ position ] == bucket + bucket_count * rank;
        });
    });

  return exact &&
         wide_exact &&
         std::ranges::equal(result_keys, *downloaded_workgroup_keys) &&
         std::ranges::equal(
           result_companions, *downloaded_workgroup_companions) &&
         std::ranges::equal(result_keys, *downloaded_chained_keys) &&
         std::ranges::equal(result_companions, *downloaded_chained_companions);
}

} // namespace

auto
main() -> int
{
  std::array<vkpp::diagnostic_record, 64> records {};
  vkpp::diagnostic_buffer                 diagnostics {
    records,
    vkpp::diagnostic_severity::warning,
  };

  bool exact {false};
  {
    auto context = vkpp::gpu::context::create({
      .name              = "partition",
      .enable_validation = true,
      .diagnostics       = diagnostics,
      .group_size        = 256U,
    });
    if (!context) { return 1; }
    exact = run_checks(*context);
  }

  std::ranges::for_each(
    std::span {records}.first(std::min(diagnostics.size(), records.size())),
    [](const vkpp::diagnostic_record& record) -> void {
      std::println(
        "diagnostic: {}",
        std::string_view {record.text.data(), record.text_size});
    });
  return exact && diagnostics.size() == 0UZ ? 0 : 1;
}
