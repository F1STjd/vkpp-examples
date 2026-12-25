import std;

import vkpp.diagnostics;
import vkpp.error;
import vkpp.gpu;
import fiat;

namespace
{

template<class Element>
auto
iota_values(std::uint32_t count) -> std::vector<Element>
{
  return std::views::iota(std::uint32_t {1}, count + std::uint32_t {1}) |
         std::views::transform(
           [](std::uint32_t value) -> Element
           { return static_cast<Element>(value); }) |
         std::ranges::to<std::vector>();
}

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  constexpr std::uint32_t uint_count {65'535U};
  constexpr std::uint32_t float_count {4'096U};
  constexpr std::uint32_t square_count {1'000U};

  auto uints =
    context.upload<std::uint32_t>(iota_values<std::uint32_t>(uint_count));
  auto floats = context.upload<float>(
    std::views::repeat(0.5F, float_count) | std::ranges::to<std::vector>());
  auto ints =
    context.upload<std::int32_t>(iota_values<std::int32_t>(square_count));
  if (!uints || !floats || !ints) { return false; }

  auto uint_sum =
    *uints | fiat::reduce(fiat::plus {}, 0U) | vkpp::gpu::execute(context);
  auto float_sum =
    *floats | fiat::reduce(fiat::plus {}, 0.0F) | vkpp::gpu::execute(context);
  auto square_sum =
    *ints |
    fiat::transform(fiat::square {}) |
    fiat::reduce(fiat::plus {}, 0) |
    vkpp::gpu::execute(context);

  if (!uint_sum || !float_sum || !square_sum) { return false; }

  constexpr std::uint32_t expected_uint {2'147'450'880U};
  constexpr float         expected_float {2'048.0F};
  constexpr std::int32_t  expected_squares {333'833'500};

  std::println("uint sum 1..65535: {}", *uint_sum);
  std::println("float sum 0.5 * 4096: {}", *float_sum);
  std::println("int squares 1..1000: {}", *square_sum);

  const auto computation = *uints | fiat::reduce(fiat::plus {}, 0U);
  const auto sizes = vkpp::gpu::workspace_requirements(context, computation);
  std::println(
    "workspace: table {}, ping_pong {}, scratch {}",
    sizes.table_bytes,
    sizes.ping_pong_bytes,
    sizes.scratch_bytes);
  auto workspace  = context.allocate_workspace(sizes);
  auto undersized = context.allocate_workspace({.scratch_bytes = 8UZ});
  if (!workspace || !undersized) { return false; }
  const auto first   = vkpp::gpu::run(context, computation, *workspace);
  const auto second  = vkpp::gpu::run(context, computation, *workspace);
  const auto guarded = vkpp::gpu::run(context, computation, *undersized);
  const bool rejected =
    !guarded &&
    guarded.error().domain == vkpp::error_domain::application &&
    guarded.error().code ==
      std::to_underlying(vkpp::app_error_code::invalid_data_size);
  std::println(
    "explicit workspace: {} {}, undersized rejected: {}",
    first.value_or(0U),
    second.value_or(0U),
    rejected);

  constexpr std::uint32_t large_count {(1U << 24U) + 1U};
  auto                    ones = context.upload<std::uint32_t>(
    std::views::repeat(1U, large_count) | std::ranges::to<std::vector>());
  if (!ones) { return false; }
  const auto large_sum =
    *ones | fiat::reduce(fiat::plus {}, 0U) | vkpp::gpu::execute(context);
  std::println("uint ones 2^24 + 1: {}", large_sum.value_or(0U));

  constexpr auto workgroup =
    fiat::forced_path<fiat::collective_method::workgroup>;
  const auto workgroup_uint =
    *uints |
    fiat::reduce(fiat::plus {}, 0U) |
    workgroup |
    vkpp::gpu::execute(context);
  const auto workgroup_float =
    *floats |
    fiat::reduce(fiat::plus {}, 0.0F) |
    workgroup |
    vkpp::gpu::execute(context);
  const auto workgroup_squares =
    *ints |
    fiat::transform(fiat::square {}) |
    fiat::reduce(fiat::plus {}, 0) |
    workgroup |
    vkpp::gpu::execute(context);
  const auto workgroup_large =
    *ones |
    fiat::reduce(fiat::plus {}, 0U) |
    workgroup |
    vkpp::gpu::execute(context);
  if (
    !workgroup_uint ||
    !workgroup_float ||
    !workgroup_squares ||
    !workgroup_large)
  {
    return false;
  }
  const bool paths_agree =
    *workgroup_uint == *uint_sum &&
    std::bit_cast<std::uint32_t>(*workgroup_float) ==
      std::bit_cast<std::uint32_t>(*float_sum) &&
    *workgroup_squares == *square_sum &&
    large_sum &&
    *workgroup_large == *large_sum;
  std::println("forced workgroup path agrees: {}", paths_agree);

  auto wide_uints =
    context.upload<std::uint64_t>(iota_values<std::uint64_t>(uint_count));
  auto doubles = context.upload<double>(
    std::views::repeat(0.5, float_count) | std::ranges::to<std::vector>());
  if (!wide_uints || !doubles) { return false; }

  auto wide_uint_sum =
    *wide_uints |
    fiat::reduce(fiat::plus {}, std::uint64_t {0}) |
    vkpp::gpu::execute(context);
  if (!wide_uint_sum) { return false; }

  constexpr std::uint64_t expected_wide_uint {2'147'450'880ULL};
  std::println("uint64 sum 1..65535: {}", *wide_uint_sum);

  auto double_sum =
    *doubles | fiat::reduce(fiat::plus {}, 0.0) | vkpp::gpu::execute(context);
  constexpr double expected_double {2'048.0};
  bool             double_exact {true};
  if (double_sum)
  {
    std::println("double sum 0.5 * 4096: {}", *double_sum);
    double_exact = *double_sum == expected_double;
  }
  else if (
    double_sum.error().domain == vkpp::error_domain::application &&
    double_sum.error().code ==
      std::to_underlying(vkpp::app_error_code::feature_not_supported))
  {
    std::println("double sum skipped: device has no shaderFloat64");
  }
  else
  {
    return false;
  }

  auto dot_left  = context.upload<float>(iota_values<float>(float_count));
  auto dot_short = context.upload<float>(iota_values<float>(square_count));
  auto wide_ints =
    context.upload<std::int64_t>(iota_values<std::int64_t>(uint_count));
  if (!dot_left || !dot_short || !wide_ints) { return false; }

  const auto dot_float =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *dot_left, *floats) |
    fiat::reduce(fiat::plus {}, 0.0F) |
    vkpp::gpu::execute(context);
  const auto dot_workgroup =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *dot_left, *floats) |
    fiat::reduce(fiat::plus {}, 0.0F) |
    workgroup |
    vkpp::gpu::execute(context);
  const auto dot_epilogue =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *dot_left, *floats) |
    fiat::reduce(fiat::plus {}, 0.0F) |
    fiat::transform(fiat::plus {}, 2.0F) |
    vkpp::gpu::execute(context);
  const auto dot_uint64 =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *wide_uints, *wide_uints) |
    fiat::reduce(fiat::plus {}, std::uint64_t {0}) |
    vkpp::gpu::execute(context);
  const auto dot_int64 =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *wide_ints, *wide_ints) |
    fiat::reduce(fiat::plus {}, std::int64_t {0}) |
    vkpp::gpu::execute(context);
  const auto dot_mismatch =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *dot_left, *dot_short) |
    fiat::reduce(fiat::plus {}, 0.0F) |
    vkpp::gpu::execute(context);
  const auto dot_double =
    vkpp::gpu::zip_transform(fiat::multiplies {}, *doubles, *doubles) |
    fiat::reduce(fiat::plus {}, 0.0) |
    vkpp::gpu::execute(context);
  if (!dot_float || !dot_workgroup || !dot_epilogue || !dot_uint64 || !dot_int64)
  {
    return false;
  }

  constexpr float         expected_dot {4'195'328.0F};
  constexpr std::uint64_t expected_wide_dot {93'822'844'764'160U};
  constexpr double        expected_double_dot {1'024.0};

  const bool dot_rejected =
    !dot_mismatch &&
    dot_mismatch.error().domain == vkpp::error_domain::application &&
    dot_mismatch.error().code ==
      std::to_underlying(vkpp::app_error_code::invalid_data_size);
  bool dot_double_exact {true};
  if (dot_double) { dot_double_exact = *dot_double == expected_double_dot; }
  else if (
    dot_double.error().domain == vkpp::error_domain::application &&
    dot_double.error().code ==
      std::to_underlying(vkpp::app_error_code::feature_not_supported))
  {
    std::println("double dot skipped: device has no shaderFloat64");
  }
  else
  {
    return false;
  }
  const bool dot_exact =
    *dot_float == expected_dot &&
    *dot_workgroup == expected_dot &&
    *dot_epilogue == expected_dot + 2.0F &&
    *dot_uint64 == expected_wide_dot &&
    std::cmp_equal(*dot_int64, expected_wide_dot) &&
    dot_rejected &&
    dot_double_exact;
  std::println("float dot: {}, with epilogue: {}", *dot_float, *dot_epilogue);
  std::println("uint64 dot: {}, int64 dot: {}", *dot_uint64, *dot_int64);
  std::println("mismatched dot rejected: {}", dot_rejected);

  return *uint_sum == expected_uint &&
         *float_sum == expected_float &&
         *square_sum == expected_squares &&
         first == expected_uint &&
         second == expected_uint &&
         rejected &&
         large_sum == large_count &&
         paths_agree &&
         *wide_uint_sum == expected_wide_uint &&
         double_exact &&
         dot_exact;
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
      .name              = "reduce",
      .enable_validation = true,
      .diagnostics       = diagnostics,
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
