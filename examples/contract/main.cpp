import std;

import vkpp.diagnostics;
import vkpp.error;
import vkpp.gpu;
import fiat;

namespace
{

constexpr auto contraction = [] consteval -> auto {
  constexpr fiat::graph_buffer<float> left {
    .identity            = 0UZ,
    .allocation_identity = 0UZ,
  };
  constexpr fiat::graph_buffer<float> right {
    .identity            = 1UZ,
    .allocation_identity = 1UZ,
  };
  constexpr fiat::graph_buffer<float> output {
    .identity            = 2UZ,
    .allocation_identity = 2UZ,
    .initially_available = false,
  };
  return fiat::make_graph(
    fiat::make_node(fiat::contract(), left, right, output));
};

auto
check_product(
  vkpp::gpu::context& context,
  std::uint32_t       output_rows,
  std::uint32_t       output_columns,
  std::uint32_t       inner_size,
  bool                acceptance) -> bool
{
  std::vector<float> left(std::size_t {output_rows} * inner_size);
  std::vector<float> right(std::size_t {inner_size} * output_columns);
  for (const auto index : std::views::indices(left.size()))
  {
    left[ index ] = acceptance ? 1.0F : static_cast<float>(index % 7UZ) - 3.0F;
  }
  for (const auto index : std::views::indices(right.size()))
  {
    const std::uint32_t column =
      static_cast<std::uint32_t>(index % output_columns);
    right[ index ] =
      acceptance ? static_cast<float>(column) : static_cast<float>(index % 5UZ);
  }

  auto left_array   = context.upload<float>(left);
  auto right_array  = context.upload<float>(right);
  auto output_array = context.allocate<float>(output_rows * output_columns);
  if (!left_array || !right_array || !output_array) { return false; }

  const auto ran = vkpp::gpu::execute(
    context,
    contraction,
    vkpp::gpu::matrix(*left_array, output_rows, inner_size),
    vkpp::gpu::matrix(*right_array, inner_size, output_columns),
    vkpp::gpu::matrix(*output_array, output_rows, output_columns));
  if (!ran) { return false; }

  auto result = context.download(*output_array);
  if (!result) { return false; }

  bool exact {true};
  for (const auto row : std::views::indices(output_rows))
  {
    for (const auto column : std::views::indices(output_columns))
    {
      float expected {0.0F};
      for (const auto inner : std::views::indices(inner_size))
      {
        expected +=
          left[ std::size_t {row} * inner_size + inner ] *
          right[ std::size_t {inner} * output_columns + column ];
      }
      if (acceptance)
      {
        expected = static_cast<float>(inner_size) * static_cast<float>(column);
      }
      if ((*result)[ std::size_t {row} * output_columns + column ] != expected)
      {
        exact = false;
      }
    }
  }
  return exact;
}

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  const bool small_exact      = check_product(context, 3U, 5U, 2U, false);
  const bool tile_exact       = check_product(context, 16U, 16U, 16U, false);
  const bool edge_exact       = check_product(context, 17U, 19U, 18U, false);
  const bool acceptance_exact = check_product(context, 8U, 8U, 256U, true);
  std::println("small product exact: {}", small_exact);
  std::println("tile product exact: {}", tile_exact);
  std::println("edge product exact: {}", edge_exact);
  std::println("acceptance product exact: {}", acceptance_exact);

  auto left   = context.allocate<float>(6U);
  auto right  = context.allocate<float>(10U);
  auto output = context.allocate<float>(15U);
  if (!left || !right || !output) { return false; }
  const auto mismatched = vkpp::gpu::execute(
    context,
    contraction,
    vkpp::gpu::matrix(*left, 3U, 2U),
    vkpp::gpu::matrix(*right, 3U, 5U),
    vkpp::gpu::matrix(*output, 3U, 5U));
  const bool rejected =
    !mismatched &&
    mismatched.error().domain == vkpp::error_domain::application &&
    mismatched.error().code ==
      std::to_underlying(vkpp::app_error_code::invalid_data_size);
  std::println("mismatched matrix rejected: {}", rejected);
  return small_exact && tile_exact && edge_exact && acceptance_exact && rejected;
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
      .name              = "contract",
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
