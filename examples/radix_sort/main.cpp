import std;

import vkpp.diagnostics;
import vkpp.gpu;
import fiat;

namespace
{

constexpr std::uint32_t element_count {256U * 1'024U + 17U};

template<std::unsigned_integral Key>
auto
sorts(vkpp::gpu::context& context, Key multiplier) -> bool
{
  const auto host_keys =
    std::views::iota(0U, element_count) |
    std::views::transform([ multiplier ](std::uint32_t index) -> Key {
      return Key {index} * multiplier;
    }) |
    std::ranges::to<std::vector>();
  const auto host_companions =
    std::views::iota(0U, element_count) | std::ranges::to<std::vector>();

  auto keys       = context.upload(host_keys);
  auto companions = context.upload(host_companions);
  if (!keys || !companions) { return false; }

  auto sorted    = vkpp::gpu::radix_sort(context, *keys, *companions);
  auto keys_only = vkpp::gpu::radix_sort(context, *keys);
  auto workgroup =
    vkpp::gpu::radix_sort(context, *keys, *companions, fiat::workgroup);
  auto chained =
    vkpp::gpu::radix_sort(context, *keys, *companions, fiat::chained_scan);
  auto nine_bit =
    vkpp::gpu::radix_sort(context, *keys, *companions, fiat::digit<9U> {});
  auto nine_bit_keys_only =
    vkpp::gpu::radix_sort(context, *keys, fiat::digit<9U> {});
  if (
    !sorted ||
    !keys_only ||
    !workgroup ||
    !chained ||
    !nine_bit ||
    !nine_bit_keys_only)
  {
    return false;
  }

  auto sorted_keys             = context.download(sorted->keys);
  auto sorted_companions       = context.download(sorted->companions);
  auto keys_only_keys          = context.download(*keys_only);
  auto workgroup_keys          = context.download(workgroup->keys);
  auto workgroup_companions    = context.download(workgroup->companions);
  auto chained_keys            = context.download(chained->keys);
  auto chained_companions      = context.download(chained->companions);
  auto nine_bit_keys           = context.download(nine_bit->keys);
  auto nine_bit_companions     = context.download(nine_bit->companions);
  auto nine_bit_keys_only_keys = context.download(*nine_bit_keys_only);
  auto input_keys              = context.download(*keys);
  auto input_companions        = context.download(*companions);
  if (
    !sorted_keys ||
    !sorted_companions ||
    !keys_only_keys ||
    !workgroup_keys ||
    !workgroup_companions ||
    !chained_keys ||
    !chained_companions ||
    !nine_bit_keys ||
    !nine_bit_companions ||
    !nine_bit_keys_only_keys ||
    !input_keys ||
    !input_companions)
  {
    return false;
  }

  const bool strictly_increasing =
    sorted_keys->size() == element_count &&
    std::ranges::adjacent_find(*sorted_keys, std::ranges::greater_equal {}) ==
      sorted_keys->end();
  const bool companions_map_back =
    sorted_companions->size() == element_count &&
    std::ranges::all_of(
      std::views::zip(*sorted_keys, *sorted_companions),
      [ & ](const auto& entry) -> bool {
        const auto& [ key, companion ] = entry;
        return companion < element_count && host_keys[ companion ] == key;
      });
  return strictly_increasing &&
         companions_map_back &&
         std::ranges::equal(*input_keys, host_keys) &&
         std::ranges::equal(*input_companions, host_companions) &&
         std::ranges::equal(*sorted_keys, *keys_only_keys) &&
         std::ranges::equal(*sorted_keys, *workgroup_keys) &&
         std::ranges::equal(*sorted_companions, *workgroup_companions) &&
         std::ranges::equal(*sorted_keys, *chained_keys) &&
         std::ranges::equal(*sorted_companions, *chained_companions) &&
         std::ranges::equal(*sorted_keys, *nine_bit_keys) &&
         std::ranges::equal(*sorted_companions, *nine_bit_companions) &&
         std::ranges::equal(*sorted_keys, *nine_bit_keys_only_keys);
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
      .name              = "radix_sort",
      .enable_validation = true,
      .diagnostics       = diagnostics,
      .group_size        = 256U,
    });
    if (!context) { return 1; }
    exact =
      sorts<std::uint32_t>(*context, 2'654'435'761U) &&
      sorts<std::uint64_t>(*context, 0x9E'37'79'B9'7F'4A'7C'15ULL);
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
