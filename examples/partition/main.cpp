import std;

import vkpp.diagnostics;
import vkpp.gpu;
import fiat;

namespace
{

constexpr std::uint32_t bucket_count {256U};
constexpr std::uint32_t element_count {256U * 1'024U + 17U};

constexpr auto by_low_digit =
  vkpp::gpu::stable_bucket_partition<fiat::digit<8U>, 0U>();
constexpr auto by_low_byte =
  vkpp::gpu::stable_bucket_partition<bucket_count, fiat::digit<8U>, 0U>();
constexpr auto by_low_byte_workgroup = vkpp::gpu::stable_bucket_partition<
  bucket_count,
  fiat::digit<8U>,
  0U,
  fiat::forced_path<fiat::collective_method::workgroup>
>();
constexpr auto by_low_byte_chained = vkpp::gpu::stable_bucket_partition<
  bucket_count,
  fiat::digit<8U>,
  0U,
  fiat::device_chosen,
  fiat::forced_scan_method<fiat::scan_method::chained_scan>
>();

static_assert(std::same_as<decltype(by_low_digit), decltype(by_low_byte)>);

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  auto host_keys =
    std::views::iota(0U, element_count) |
    std::views::transform([](std::uint32_t index) -> std::uint32_t {
      return index % bucket_count;
    }) |
    std::ranges::to<std::vector>();
  auto host_companions =
    std::views::iota(0U, element_count) | std::ranges::to<std::vector>();

  auto keys       = context.upload(host_keys);
  auto companions = context.upload(host_companions);
  if (!keys || !companions) { return false; }

  auto result           = by_low_byte(context, *keys, *companions);
  auto workgroup_result = by_low_byte_workgroup(context, *keys, *companions);
  auto chained_result   = by_low_byte_chained(context, *keys, *companions);
  auto digit_result     = by_low_digit(context, *keys, *companions);
  if (!result || !workgroup_result || !chained_result || !digit_result)
  {
    return false;
  }

  auto downloaded_keys           = context.download(result->keys);
  auto downloaded_companions     = context.download(result->companions);
  auto downloaded_workgroup_keys = context.download(workgroup_result->keys);
  auto downloaded_workgroup_companions =
    context.download(workgroup_result->companions);
  auto downloaded_chained_keys = context.download(chained_result->keys);
  auto downloaded_chained_companions =
    context.download(chained_result->companions);
  auto downloaded_digit_keys       = context.download(digit_result->keys);
  auto downloaded_digit_companions = context.download(digit_result->companions);
  if (
    !downloaded_keys ||
    !downloaded_companions ||
    !downloaded_workgroup_keys ||
    !downloaded_workgroup_companions ||
    !downloaded_chained_keys ||
    !downloaded_chained_companions ||
    !downloaded_digit_keys ||
    !downloaded_digit_companions)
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
    auto wide_keys = context.upload(wide_host_keys);
    if (!wide_keys) { return false; }

    auto wide = by_low_byte(context, *wide_keys, *companions);
    if (!wide) { return false; }

    auto downloaded_wide_keys       = context.download(wide->keys);
    auto downloaded_wide_companions = context.download(wide->companions);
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
         std::ranges::equal(result_companions, *downloaded_chained_companions) &&
         std::ranges::equal(result_keys, *downloaded_digit_keys) &&
         std::ranges::equal(result_companions, *downloaded_digit_companions);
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
