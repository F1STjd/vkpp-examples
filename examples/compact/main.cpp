import std;

import vkpp.diagnostics;
import vkpp.error;
import vkpp.gpu;
import fiat;

namespace
{

template<fiat::scalar Element>
auto
matches(
  vkpp::gpu::context&                            context,
  vkpp::gpu::compacted<Element>&                 result,
  std::type_identity_t<std::span<const Element>> expected) -> bool
{
  auto count  = context.download(result.count);
  auto values = context.download(result.values);
  if (!count || !values) { return false; }
  if (count->size() != 1UZ || (*count)[ 0 ] != expected.size())
  {
    return false;
  }
  return std::ranges::equal(
    std::span {*values}.first(expected.size()), expected);
}

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  const std::vector<float> floats {
    -2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 3.0F, -4.0F, 5.0F
  };
  const std::vector<float>         expected_floats {1.0F, 2.0F, 3.0F, 5.0F};
  const std::vector<std::int32_t>  ints {-2, -1, 0, 1, 2, 3, -4, 5};
  const std::vector<std::int32_t>  expected_ints {1, 2, 3, 5};
  const std::vector<std::int32_t>  expected_magnitudes {-2, 2, 3, -4, 5};
  const std::vector<std::uint32_t> uints {0U, 1U, 0U, 2U, 3U, 0U};
  const std::vector<std::uint32_t> expected_uints {1U, 2U, 3U};
  auto                             many =
    std::views::iota(0, 4'096) |
    std::views::transform([](int index) -> float {
      return static_cast<float>(index % 5) - 2.0F;
    }) |
    std::ranges::to<std::vector>();
  const auto expected_many = many | std::views::filter([](float value) -> bool {
    return value > 0.0F;
  }) | std::ranges::to<std::vector>();

  auto gpu_floats = context.upload<float>(floats);
  auto gpu_ints   = context.upload<std::int32_t>(ints);
  auto gpu_uints  = context.upload<std::uint32_t>(uints);
  auto gpu_many   = context.upload<float>(many);
  if (!gpu_floats || !gpu_ints || !gpu_uints || !gpu_many) { return false; }

  auto float_out =
    *gpu_floats |
    vkpp::gpu::select(fiat::greater {}, 0.0F) |
    vkpp::gpu::execute(context);
  auto int_out =
    *gpu_ints |
    vkpp::gpu::select(fiat::greater {}, 0) |
    vkpp::gpu::execute(context);
  auto uint_out =
    *gpu_uints |
    vkpp::gpu::select(fiat::not_equal {}, 0U) |
    vkpp::gpu::execute(context);
  auto many_out =
    *gpu_many |
    vkpp::gpu::select(fiat::greater {}, 0.0F) |
    vkpp::gpu::execute(context);
  auto magnitude_out =
    *gpu_ints |
    vkpp::gpu::select(
      [](const fiat::value<std::int32_t>& element) -> fiat::value<bool> {
        return fiat::select(element < 0, -element, element) > 1;
      }) |
    vkpp::gpu::execute(context);
  if (!float_out || !int_out || !uint_out || !many_out || !magnitude_out)
  {
    return false;
  }

  auto float_count     = context.download(float_out->count);
  auto int_count       = context.download(int_out->count);
  auto uint_count      = context.download(uint_out->count);
  auto many_count      = context.download(many_out->count);
  auto magnitude_count = context.download(magnitude_out->count);
  if (
    !float_count || !int_count || !uint_count || !many_count || !magnitude_count)
  {
    return false;
  }

  std::println("float > 0: {}", (*float_count)[ 0 ]);
  std::println("int > 0: {}", (*int_count)[ 0 ]);
  std::println("uint != 0: {}", (*uint_count)[ 0 ]);
  std::println("float 4096 > 0: {}", (*many_count)[ 0 ]);
  std::println("int |x| > 1: {}", (*magnitude_count)[ 0 ]);

  constexpr auto fused =
    fiat::forced_compact_method<fiat::compact_method::fused_single_pass>;
  constexpr auto fallback =
    fiat::forced_compact_method<fiat::compact_method::fallback_chain>;
  constexpr auto workgroup =
    fiat::forced_path<fiat::collective_method::workgroup>;
  constexpr auto subgroup =
    fiat::forced_path<fiat::collective_method::subgroup>;

  auto fused_float =
    *gpu_floats |
    vkpp::gpu::select(fiat::greater {}, 0.0F) |
    fused |
    vkpp::gpu::execute(context);
  auto fused_many =
    *gpu_many |
    vkpp::gpu::select(fiat::greater {}, 0.0F) |
    fused |
    vkpp::gpu::execute(context);
  auto fused_magnitude =
    *gpu_ints |
    vkpp::gpu::select(
      [](const fiat::value<std::int32_t>& element) -> fiat::value<bool> {
        return fiat::select(element < 0, -element, element) > 1;
      }) |
    fused |
    vkpp::gpu::execute(context);
  if (!fused_float || !fused_many || !fused_magnitude) { return false; }

  constexpr std::uint32_t tile_elements {
    fiat::tile_group_size * fiat::default_items_per_invocation
  };
  const auto tail_uints =
    std::views::iota(1U, tile_elements + 2U) | std::ranges::to<std::vector>();
  const auto expected_tail =
    tail_uints |
    std::views::filter([](std::uint32_t value) -> bool {
      return (value & 3U) == 0U;
    }) |
    std::ranges::to<std::vector>();
  const auto multi_tile =
    std::views::iota(1U, tile_elements * 4U + 18U) |
    std::ranges::to<std::vector>();
  const auto expected_multi_tile =
    multi_tile |
    std::views::filter([](std::uint32_t value) -> bool {
      return (value & 1U) == 0U;
    }) |
    std::ranges::to<std::vector>();

  auto gpu_single = context.upload<std::uint32_t>(std::array {7U});
  auto gpu_tail   = context.upload<std::uint32_t>(tail_uints);
  auto gpu_multi  = context.upload<std::uint32_t>(multi_tile);
  if (!gpu_single || !gpu_tail || !gpu_multi) { return false; }

  auto single_kept =
    *gpu_single |
    vkpp::gpu::select(fiat::greater {}, 0U) |
    fused |
    vkpp::gpu::execute(context);
  auto single_dropped =
    *gpu_single |
    vkpp::gpu::select(fiat::greater {}, 10U) |
    fused |
    vkpp::gpu::execute(context);
  auto all_kept =
    *gpu_tail |
    vkpp::gpu::select(fiat::greater {}, 0U) |
    fused |
    vkpp::gpu::execute(context);
  auto none_kept =
    *gpu_tail |
    vkpp::gpu::select(fiat::equal {}, 0U) |
    fused |
    vkpp::gpu::execute(context);
  auto tail_kept =
    *gpu_tail |
    vkpp::gpu::select(
      [](const fiat::value<std::uint32_t>& element) -> fiat::value<bool> {
        return (element & 3U) == 0U;
      }) |
    fused |
    vkpp::gpu::execute(context);
  auto workgroup_multi =
    *gpu_multi |
    vkpp::gpu::select(
      [](const fiat::value<std::uint32_t>& element) -> fiat::value<bool> {
        return (element & 1U) == 0U;
      }) |
    fused |
    workgroup |
    vkpp::gpu::execute(context);
  auto fallback_multi =
    *gpu_multi |
    vkpp::gpu::select(
      [](const fiat::value<std::uint32_t>& element) -> fiat::value<bool> {
        return (element & 1U) == 0U;
      }) |
    fallback |
    vkpp::gpu::execute(context);
  if (
    !single_kept ||
    !single_dropped ||
    !all_kept ||
    !none_kept ||
    !tail_kept ||
    !workgroup_multi ||
    !fallback_multi)
  {
    return false;
  }

  const bool subgroup_supported =
    vkpp::gpu::select_collective_method(
      context.capabilities(),
      fiat::tile_group_size,
      fiat::skeleton_kind::compact) == fiat::collective_method::subgroup;
  auto subgroup_multi =
    *gpu_multi |
    vkpp::gpu::select(
      [](const fiat::value<std::uint32_t>& element) -> fiat::value<bool> {
        return (element & 1U) == 0U;
      }) |
    fused |
    subgroup |
    vkpp::gpu::execute(context);
  bool subgroup_exact {false};
  if (subgroup_supported)
  {
    subgroup_exact =
      subgroup_multi.has_value() &&
      matches(context, *subgroup_multi, expected_multi_tile);
  }
  else
  {
    subgroup_exact =
      !subgroup_multi.has_value() &&
      subgroup_multi.error().domain == vkpp::error_domain::application &&
      subgroup_multi.error().code ==
        std::to_underlying(vkpp::app_error_code::feature_not_supported);
  }

  const auto wide_uints =
    std::views::iota(std::uint64_t {1}, std::uint64_t {5'001}) |
    std::views::transform([](std::uint64_t element) -> std::uint64_t {
      return (element << 32U) | element;
    }) |
    std::ranges::to<std::vector>();
  constexpr std::uint64_t wide_threshold {
    (std::uint64_t {2'500} << 32U) | 2'500U
  };
  const auto expected_wide =
    wide_uints |
    std::views::filter([](std::uint64_t element) -> bool {
      return element > wide_threshold;
    }) |
    std::ranges::to<std::vector>();
  auto gpu_wide = context.upload<std::uint64_t>(wide_uints);
  if (!gpu_wide) { return false; }
  auto fused_wide =
    *gpu_wide |
    vkpp::gpu::select(fiat::greater {}, wide_threshold) |
    fused |
    vkpp::gpu::execute(context);
  if (!fused_wide) { return false; }

  const std::vector<double> doubles {-2.5, -0.5, 0.0, 1.25, 3.5};
  const std::vector<double> expected_doubles {1.25, 3.5};
  auto                      gpu_doubles = context.upload<double>(doubles);
  if (!gpu_doubles) { return false; }
  auto fused_doubles =
    *gpu_doubles |
    vkpp::gpu::select(fiat::greater {}, 0.0) |
    fused |
    vkpp::gpu::execute(context);
  bool double_exact {false};
  if (fused_doubles)
  {
    double_exact = matches(context, *fused_doubles, expected_doubles);
  }
  else if (
    fused_doubles.error().domain == vkpp::error_domain::application &&
    fused_doubles.error().code ==
      std::to_underlying(vkpp::app_error_code::feature_not_supported))
  {
    std::println("double compact skipped: device has no shaderFloat64");
    double_exact = true;
  }

  const auto empty_upload   = context.upload<std::uint32_t>({});
  const auto empty_allocate = context.allocate<std::uint32_t>(0U);
  const bool empty_rejected =
    !empty_upload &&
    !empty_allocate &&
    empty_upload.error().code ==
      std::to_underlying(vkpp::app_error_code::invalid_count) &&
    empty_allocate.error().code ==
      std::to_underlying(vkpp::app_error_code::invalid_count);

  return matches(context, *float_out, expected_floats) &&
         matches(context, *int_out, expected_ints) &&
         matches(context, *uint_out, expected_uints) &&
         matches(context, *many_out, expected_many) &&
         matches(context, *magnitude_out, expected_magnitudes) &&
         matches(context, *fused_float, expected_floats) &&
         matches(context, *fused_many, expected_many) &&
         matches(context, *fused_magnitude, expected_magnitudes) &&
         matches(context, *single_kept, std::array {7U}) &&
         matches(context, *single_dropped, std::span<const std::uint32_t> {}) &&
         matches(context, *all_kept, tail_uints) &&
         matches(context, *none_kept, std::span<const std::uint32_t> {}) &&
         matches(context, *tail_kept, expected_tail) &&
         matches(context, *workgroup_multi, expected_multi_tile) &&
         matches(context, *fallback_multi, expected_multi_tile) &&
         subgroup_exact &&
         matches(context, *fused_wide, expected_wide) &&
         double_exact &&
         empty_rejected;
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
      .name              = "compact",
      .enable_validation = true,
      .diagnostics       = diagnostics,
      .group_size        = 256U,
    });
    if (!context) { return 1; }
    exact = run_checks(*context);
  }

  for (
    const auto& record :
    std::span {records}.first(std::min(diagnostics.size(), records.size())))
  {
    std::println(
      "diagnostic: {}",
      std::string_view {record.text.data(), record.text_size});
  }
  return exact && diagnostics.size() == 0UZ ? 0 : 1;
}
