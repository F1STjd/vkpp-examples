import std;

import vkpp.diagnostics;
import vkpp.gpu;
import fiat;

namespace
{

constexpr std::uint32_t count {1'024U};
constexpr float         expected_sum {524'800.0F};

constexpr fiat::graph_buffer<float> values_buffer {
  .identity            = 0UZ,
  .allocation_identity = 0UZ,
  .bytes               = 0UZ,
};

constexpr fiat::graph_buffer<float> total_buffer {
  .identity            = 1UZ,
  .allocation_identity = 1UZ,
  .bytes               = sizeof(float),
  .region              = fiat::graph_buffer_region::scratch,
  .initially_available = false,
};

constexpr fiat::graph_buffer<float> normalised_buffer {
  .identity            = 2UZ,
  .allocation_identity = 2UZ,
  .bytes               = 0UZ,
  .initially_available = false,
};

constexpr auto normalise_graph = fiat::make_graph(
  fiat::make_node(
    fiat::reduce(fiat::plus {}, 0.0F), values_buffer, total_buffer),
  fiat::make_node(
    fiat::transform_with<float>(fiat::divides {}),
    values_buffer,
    normalised_buffer,
    total_buffer));

auto
run_checks(vkpp::gpu::context& context) -> bool
{
  const auto inputs =
    std::views::iota(1U, count + 1U) |
    std::views::transform([](std::uint32_t index) -> float {
      return static_cast<float>(index);
    }) |
    std::ranges::to<std::vector>();

  auto values = context.upload<float>(inputs);
  if (!values) { return false; }

  auto normalised = context.allocate<float>(count);
  if (!normalised) { return false; }

  const auto executed = vkpp::gpu::execute(
    context, [] -> auto { return normalise_graph; }, *values, *normalised);
  if (!executed) { return false; }

  auto host = context.download(*normalised);
  if (!host) { return false; }

  const float first = host->front();
  const float last  = host->back();
  const float sum   = std::ranges::fold_left(*host, 0.0F, std::plus<float> {});

  const float expected_first = 1.0F / expected_sum;
  const float expected_last  = static_cast<float>(count) / expected_sum;
  const float relative       = std::fabs(sum - 1.0F);

  std::println("first: {} (expected {})", first, expected_first);
  std::println("last: {} (expected {})", last, expected_last);
  std::println("sum: {} (relative error {})", sum, relative);

  constexpr float tolerance {1.0e-6F};
  return std::fabs(first - expected_first) <= tolerance * expected_first &&
         std::fabs(last - expected_last) <= tolerance * expected_last &&
         relative <= tolerance;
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

  bool ok {false};
  {
    auto context = vkpp::gpu::context::create({
      .name              = "normalise",
      .enable_validation = true,
      .diagnostics       = diagnostics,
    });
    if (!context) { return 1; }
    ok = run_checks(*context);
  }

  for (
    const auto& record :
    std::span {records}.first(std::min(diagnostics.size(), records.size())))
  {
    std::println(
      "diagnostic: {}",
      std::string_view {record.text.data(), record.text_size});
  }
  return ok && diagnostics.size() == 0UZ ? 0 : 1;
}
