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

constexpr auto contraction_epilogue = [] consteval -> auto {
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
    fiat::make_node(
      fiat::contract() | fiat::transform(fiat::plus {}, 2.0F),
      left,
      right,
      output));
};

template<bool Epilogue = false>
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

  const auto ran = [ & ] {
    if constexpr (Epilogue)
    {
      return vkpp::gpu::execute(
        context,
        contraction_epilogue,
        vkpp::gpu::matrix(*left_array, output_rows, inner_size),
        vkpp::gpu::matrix(*right_array, inner_size, output_columns),
        vkpp::gpu::matrix(*output_array, output_rows, output_columns));
    }
    else
    {
      return vkpp::gpu::execute(
        context,
        contraction,
        vkpp::gpu::matrix(*left_array, output_rows, inner_size),
        vkpp::gpu::matrix(*right_array, inner_size, output_columns),
        vkpp::gpu::matrix(*output_array, output_rows, output_columns));
    }
  }();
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
      if constexpr (Epilogue) { expected += 2.0F; }
      if ((*result)[ std::size_t {row} * output_columns + column ] != expected)
      {
        exact = false;
      }
    }
  }
  return exact;
}

constexpr auto contraction_float16 = [] consteval -> auto {
  constexpr fiat::graph_buffer<fiat::float16> left {
    .identity            = 0UZ,
    .allocation_identity = 0UZ,
  };
  constexpr fiat::graph_buffer<fiat::float16> right {
    .identity            = 1UZ,
    .allocation_identity = 1UZ,
  };
  constexpr fiat::graph_buffer<float> output {
    .identity            = 2UZ,
    .allocation_identity = 2UZ,
    .initially_available = false,
  };
  return fiat::make_graph(
    fiat::make_node(fiat::contract<fiat::float16>(), left, right, output));
};

constexpr auto contraction_float16_epilogue = [] consteval -> auto {
  constexpr fiat::graph_buffer<fiat::float16> left {
    .identity            = 0UZ,
    .allocation_identity = 0UZ,
  };
  constexpr fiat::graph_buffer<fiat::float16> right {
    .identity            = 1UZ,
    .allocation_identity = 1UZ,
  };
  constexpr fiat::graph_buffer<float> output {
    .identity            = 2UZ,
    .allocation_identity = 2UZ,
    .initially_available = false,
  };
  return fiat::make_graph(
    fiat::make_node(
      fiat::contract<fiat::float16>() | fiat::transform(fiat::plus {}, 2.0F),
      left,
      right,
      output));
};

template<bool Epilogue = false>
auto
check_float16_product(
  vkpp::gpu::context& context,
  std::uint32_t       output_rows,
  std::uint32_t       output_columns,
  std::uint32_t       inner_size,
  bool                acceptance) -> std::optional<bool>
{
  std::vector<fiat::float16> left(std::size_t {output_rows} * inner_size);
  std::vector<fiat::float16> right(std::size_t {inner_size} * output_columns);
  for (const auto index : std::views::indices(left.size()))
  {
    left[ index ] = static_cast<fiat::float16>(
      acceptance ? 1.0F : static_cast<float>(index % 7UZ) - 3.0F);
  }
  for (const auto index : std::views::indices(right.size()))
  {
    const std::uint32_t column =
      static_cast<std::uint32_t>(index % output_columns);
    right[ index ] = static_cast<fiat::float16>(
      acceptance ? static_cast<float>(column) : static_cast<float>(index % 5UZ));
  }

  auto left_array   = context.upload<fiat::float16>(left);
  auto right_array  = context.upload<fiat::float16>(right);
  auto output_array = context.allocate<float>(output_rows * output_columns);
  if (!left_array || !right_array || !output_array) { return false; }

  const auto ran = [ & ] {
    if constexpr (Epilogue)
    {
      return vkpp::gpu::execute(
        context,
        contraction_float16_epilogue,
        vkpp::gpu::matrix(*left_array, output_rows, inner_size),
        vkpp::gpu::matrix(*right_array, inner_size, output_columns),
        vkpp::gpu::matrix(*output_array, output_rows, output_columns));
    }
    else
    {
      return vkpp::gpu::execute(
        context,
        contraction_float16,
        vkpp::gpu::matrix(*left_array, output_rows, inner_size),
        vkpp::gpu::matrix(*right_array, inner_size, output_columns),
        vkpp::gpu::matrix(*output_array, output_rows, output_columns));
    }
  }();
  if (!ran)
  {
    if (
      ran.error().domain == vkpp::error_domain::application &&
      ran.error().code ==
        std::to_underlying(vkpp::app_error_code::feature_not_supported))
    {
      return std::nullopt;
    }
    return false;
  }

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
          static_cast<float>(left[ std::size_t {row} * inner_size + inner ]) *
          static_cast<float>(
            right[ std::size_t {inner} * output_columns + column ]);
      }
      if (acceptance)
      {
        expected = static_cast<float>(inner_size) * static_cast<float>(column);
      }
      if constexpr (Epilogue) { expected += 2.0F; }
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

  const bool epilogue_small_exact =
    check_product<true>(context, 3U, 5U, 2U, false);
  const bool epilogue_edge_exact =
    check_product<true>(context, 17U, 19U, 18U, false);
  std::println("epilogue small product exact: {}", epilogue_small_exact);
  std::println("epilogue edge product exact: {}", epilogue_edge_exact);

  const std::array<std::optional<bool>, 4> float16_results {
    check_float16_product(context, 3U, 5U, 2U, false),
    check_float16_product(context, 16U, 16U, 16U, false),
    check_float16_product(context, 17U, 19U, 18U, false),
    check_float16_product(context, 8U, 8U, 256U, true),
  };
  const bool float16_skipped = std::ranges::all_of(
    float16_results, [](const std::optional<bool>& result) -> bool {
      return !result.has_value();
    });
  const bool float16_exact =
    float16_skipped ||
    std::ranges::all_of(
      float16_results, [](const std::optional<bool>& result) -> bool {
        return result.value_or(false);
      });
  if (float16_skipped)
  {
    std::println("float16 cooperative matrix unavailable: true");
  }
  else
  {
    std::println(
      "float16 small product exact: {}", float16_results[ 0 ].value_or(false));
    std::println(
      "float16 tile product exact: {}", float16_results[ 1 ].value_or(false));
    std::println(
      "float16 edge product exact: {}", float16_results[ 2 ].value_or(false));
    std::println(
      "float16 acceptance product exact: {}",
      float16_results[ 3 ].value_or(false));
  }
  const std::array<std::optional<bool>, 2> float16_epilogue_results {
    check_float16_product<true>(context, 3U, 5U, 2U, false),
    check_float16_product<true>(context, 17U, 19U, 18U, false),
  };
  const bool float16_epilogue_skipped = std::ranges::all_of(
    float16_epilogue_results, [](const std::optional<bool>& result) -> bool {
      return !result.has_value();
    });
  const bool float16_epilogue_exact =
    float16_epilogue_skipped ||
    std::ranges::all_of(
      float16_epilogue_results, [](const std::optional<bool>& result) -> bool {
        return result.value_or(false);
      });
  if (float16_epilogue_skipped)
  {
    std::println("float16 epilogue cooperative matrix unavailable: true");
  }
  else
  {
    std::println(
      "float16 epilogue small product exact: {}",
      float16_epilogue_results[ 0 ].value_or(false));
    std::println(
      "float16 epilogue edge product exact: {}",
      float16_epilogue_results[ 1 ].value_or(false));
  }
  return small_exact &&
         tile_exact &&
         edge_exact &&
         acceptance_exact &&
         rejected &&
         epilogue_small_exact &&
         epilogue_edge_exact &&
         float16_exact &&
         float16_epilogue_exact;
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
