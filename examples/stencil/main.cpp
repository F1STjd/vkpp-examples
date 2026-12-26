import std;

import vkpp.diagnostics;
import vkpp.error;
import vkpp.gpu;
import fiat;

namespace
{

constexpr std::uint32_t grid_width {37U};
constexpr std::uint32_t grid_height {29U};
constexpr std::uint32_t cell_count {grid_width * grid_height};

constexpr std::uint32_t acceptance_width {1'024U};
constexpr std::uint32_t acceptance_height {1'024U};
constexpr std::uint32_t acceptance_count {acceptance_width * acceptance_height};
constexpr std::uint32_t iteration_count {100U};

constexpr auto stencil_iterations = [] consteval -> auto {
  return fiat::repeat<iteration_count>([](std::uint32_t pass) -> auto {
    const std::size_t               pass_index {pass};
    const bool                      even_pass {pass % 2U == 0U};
    const fiat::graph_buffer<float> input {
      .identity            = pass_index,
      .allocation_identity = even_pass ? 0UZ : 1UZ,
      .region =
        even_pass
          ? fiat::graph_buffer_region::external
          : fiat::graph_buffer_region::ping_pong,
      .initially_available = pass == 0U,
    };
    const fiat::graph_buffer<float> output {
      .identity            = pass_index + 1UZ,
      .allocation_identity = even_pass ? 1UZ : 0UZ,
      .region =
        even_pass
          ? fiat::graph_buffer_region::ping_pong
          : fiat::graph_buffer_region::external,
      .initially_available = false,
    };
    return std::tuple {
      fiat::make_node(fiat::stencil(0.25F), input, output),
    };
  });
};

constexpr auto stencil_once = [] consteval -> auto {
  constexpr fiat::graph_buffer<float> input {
    .identity            = 0UZ,
    .allocation_identity = 0UZ,
  };
  constexpr fiat::graph_buffer<float> output {
    .identity            = 1UZ,
    .allocation_identity = 1UZ,
    .initially_available = false,
  };
  return fiat::make_graph(fiat::make_node(fiat::stencil(0.25F), input, output));
};

auto
cell_value(std::uint32_t column, std::uint32_t row, bool quadratic) -> float
{
  if (quadratic) { return static_cast<float>(column * column); }
  return static_cast<float>(column + 2U * row);
}

auto
check_field(vkpp::gpu::context& context, bool quadratic) -> bool
{
  std::vector<float> host(cell_count);
  for (const auto index : std::views::indices(cell_count))
  {
    host[ index ] =
      cell_value(index % grid_width, index / grid_width, quadratic);
  }
  auto input  = context.upload<float>(host);
  auto output = context.allocate<float>(cell_count);
  if (!input || !output) { return false; }

  const auto ran = vkpp::gpu::execute(
    context,
    stencil_once,
    vkpp::gpu::grid(*input, grid_width, grid_height),
    vkpp::gpu::grid(*output, grid_width, grid_height));
  if (!ran) { return false; }

  auto result = context.download(*output);
  if (!result) { return false; }

  bool exact {true};
  for (const auto index : std::views::indices(cell_count))
  {
    const std::uint32_t column = index % grid_width;
    const std::uint32_t row    = index / grid_width;
    const bool          boundary =
      column == 0U ||
      row == 0U ||
      column + 1U == grid_width ||
      row + 1U == grid_height;
    float expected = host[ index ];
    if (!boundary && quadratic) { expected = host[ index ] + 0.5F; }
    if ((*result)[ index ] != expected) { exact = false; }
  }
  return exact;
}

auto
check_iterations(vkpp::gpu::context& context, bool quadratic) -> bool
{
  std::vector<float> host(acceptance_count);
  for (const auto index : std::views::indices(acceptance_count))
  {
    host[ index ] =
      cell_value(index % acceptance_width, index / acceptance_width, quadratic);
  }
  auto field = context.upload<float>(host);
  if (!field) { return false; }
  const auto sizes = vkpp::gpu::workspace_requirements(
    context,
    stencil_iterations,
    vkpp::gpu::grid(*field, acceptance_width, acceptance_height));
  auto workspace = context.allocate_workspace(sizes);
  if (!workspace) { return false; }
  const auto ran = vkpp::gpu::run(
    context,
    stencil_iterations,
    *workspace,
    vkpp::gpu::grid(*field, acceptance_width, acceptance_height));
  if (!ran) { return false; }
  auto result = context.download(*field);
  if (!result) { return false; }

  bool exact {true};
  for (const auto index : std::views::indices(acceptance_count))
  {
    const std::uint32_t column   = index % acceptance_width;
    const std::uint32_t row      = index / acceptance_width;
    const std::uint32_t distance = std::ranges::min(
      std::array {
        column,
        row,
        acceptance_width - 1U - column,
        acceptance_height - 1U - row,
      });
    float expected = host[ index ];
    if (quadratic && distance >= iteration_count)
    {
      expected = host[ index ] + static_cast<float>(iteration_count) * 0.5F;
    }
    if (quadratic && distance < iteration_count) { continue; }
    if ((*result)[ index ] != expected) { exact = false; }
  }
  return exact;
}

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  const bool linear_exact    = check_field(context, false);
  const bool quadratic_exact = check_field(context, true);
  std::println("linear field unchanged: {}", linear_exact);
  std::println("quadratic field plus one half: {}", quadratic_exact);

  auto small  = context.allocate<float>(cell_count);
  auto output = context.allocate<float>(cell_count);
  if (!small || !output) { return false; }
  const auto mismatched = vkpp::gpu::execute(
    context,
    stencil_once,
    vkpp::gpu::grid(*small, grid_width, grid_height - 1U),
    vkpp::gpu::grid(*output, grid_width, grid_height));
  const bool rejected =
    !mismatched &&
    mismatched.error().domain == vkpp::error_domain::application &&
    mismatched.error().code ==
      std::to_underlying(vkpp::app_error_code::invalid_data_size);
  std::println("mismatched grid rejected: {}", rejected);
  const bool linear_iterations    = check_iterations(context, false);
  const bool quadratic_iterations = check_iterations(context, true);
  std::println(
    "linear field unchanged after 100 iterations: {}", linear_iterations);
  std::println(
    "quadratic field plus 50 after 100 iterations: {}", quadratic_iterations);
  return linear_exact &&
         quadratic_exact &&
         rejected &&
         linear_iterations &&
         quadratic_iterations;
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
      .name              = "stencil",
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
