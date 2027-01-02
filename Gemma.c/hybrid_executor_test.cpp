#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mdspan>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>
#include <stdexec/execution.hpp>

import hybrid_executor;
import ops;

namespace ex = STDEXEC;

static_assert(std::same_as<ex::schedule_result_t<hybrid_executor>, hybrid_sender>);
static_assert(std::same_as<ex::env_of_t<hybrid_sender>, hybrid_executor>);
static_assert(std::same_as<decltype(ex::get_completion_domain<ex::set_value_t>(
    std::declval<hybrid_executor>())), hybrid_domain>);

int check_scheduler(auto scheduler);

bool check_layernorm(hybrid_executor executor) {
  // Row 0 has mean 3 and variance 4, row 1 is constant.
  std::array<float, 4> input{1, 5, 7, 7};
  std::array<float, 4> output{};
  const float weight[]{2, 3};
  const float bias[]{1, -1};
  const std::array<float, 4> expected{-0.6f, 1.4f, 1, -1};
  std::mdspan src(input.data(), 2u, 2u);
  std::mdspan dst(output.data(), 2u, 2u);
  auto pending = layernorm(executor, dst, src, weight, bias, 2.25f);
  if (output != std::array<float, 4>{} || !ex::sync_wait(std::move(pending))) return false;
  if (input != std::array<float, 4>{1, 5, 7, 7}) return false;
  auto in_place = execute(std::move(executor), layernorm_op<float>{src, src, weight, bias, 2.25f});
  if (!ex::sync_wait(std::move(in_place))) return false;
  for (std::size_t i = 0; i < input.size(); ++i) {
    if (!(std::abs(output[i] - expected[i]) < 1e-5f) || input[i] != output[i]) return false;
  }
  return true;
}

bool check_gemv_fpx(hybrid_executor executor, std::size_t rows) {
  const std::array<float, 5> vec{1, -2, 0.5f, 0, 3};
  std::vector<float> weights(rows * vec.size()), output(rows, -999);
  std::mdspan mat(weights.data(), rows, vec.size());
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < vec.size(); ++j)
      mat[i, j] = static_cast<float>(i + j);

  auto pending = gemv_fpx(std::move(executor), std::span(output), mat, vec.data());
  for (float value : output) if (value != -999) return false;
  if (!ex::sync_wait(std::move(pending))) return false;
  for (std::size_t i = 0; i < rows; ++i)
    if (output[i] != 2.5f * static_cast<float>(i) + 11.0f) return false;
  return true;
}

bool check_gemm_fpx(hybrid_executor executor, std::size_t m, std::size_t n, std::size_t k) {
  // Padded inputs exercise the strided views used by attention heads.
  std::vector<float> a(m * (k + 1), 99), b(n * (k + 2), 99), out(m * n, 99);
  std::mdspan dst(out.data(), m, n);
  const auto cols = std::pair{std::size_t{0}, k};
  auto src = std::submdspan(std::mdspan(a.data(), m, k + 1), std::full_extent, cols);
  auto mat = std::submdspan(std::mdspan(b.data(), n, k + 2), std::full_extent, cols);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t l = 0; l < k; ++l)
      src[i, l] = static_cast<int>((i + 3 * l) % 11) - 5;
  for (std::size_t j = 0; j < n; ++j)
    for (std::size_t l = 0; l < k; ++l)
      mat[j, l] = static_cast<int>((2 * j + l) % 7) - 3;

  auto pending = gemm_fpx(std::move(executor), dst, mat, src);
  if (out.front() != 99 || !ex::sync_wait(std::move(pending))) return false;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float expected = 0;
      for (std::size_t l = 0; l < k; ++l) expected += src[i, l] * mat[j, l];
      if (dst[i, j] != expected) return false;
    }
  return true;
}

int main() {
  try {
    hybrid_executor invalid{0};
    return 1;
  } catch (const std::invalid_argument&) {
  }

  auto scheduler = [] {
    hybrid_executor executor{4};
    auto copy = executor;
    if (copy != executor || copy == hybrid_executor{1}) {
      throw std::runtime_error("incorrect pool identity");
    }
    return ex::task_scheduler(copy);
  }();

  auto pending = ex::schedule(hybrid_executor{2});
  if (!ex::sync_wait(std::move(pending))) return 7;
  using policy = execution_policy;
  hybrid_executor base{4};
  auto manual = base.with_policy(policy::manual, hybrid_executor::default_resource);
  auto cooperative = manual.with_policy(policy::cooperative);
  if (base.policy() != policy::automatic || manual.policy() != policy::manual ||
      cooperative.policy() != policy::cooperative || manual == base ||
      manual != base.with_policy(policy::manual) ||
      cooperative.with_policy(policy::automatic) != base) return 8;

  try {
    (void)base.with_policy(policy::manual, compute_resource_id{1});
    return 9;
  } catch (const std::invalid_argument&) {
  }
  try {
    (void)base.with_policy(policy::automatic, hybrid_executor::default_resource);
    return 10;
  } catch (const std::invalid_argument&) {
  }

  for (auto selected : {base, manual, cooperative}) {
    for (auto rows : {0, 1, 63, 64, 65, 257})
      if (!check_gemv_fpx(selected, rows)) return 14;
    if (!check_gemm_fpx(selected, 3, 11, 5) || !check_gemm_fpx(selected, 8, 8, 9) ||
        !check_gemm_fpx(selected, 10, 3, 7) || !check_gemm_fpx(selected, 137, 265, 259))
      return 13;
    if (!check_layernorm(selected)) return 12;
    if (ex::get_env(ex::schedule(selected)) != selected) return 11;
    if (int result = check_scheduler(selected)) return result;
    if (int result = check_scheduler(ex::task_scheduler(selected))) return result;
  }
  return check_scheduler(scheduler);
}

int check_scheduler(auto scheduler) {
  const auto caller = std::this_thread::get_id();
  bool on_worker = false;
  if (!ex::sync_wait(ex::schedule(scheduler) | ex::then([&] {
        on_worker = std::this_thread::get_id() != caller;
      })) || !on_worker) return 2;

  for (bool chunked : {false, true}) {
    std::array<std::atomic<int>, 256> visits{};
    std::atomic<int> active{};
    std::atomic<bool> overlap{};
    auto visit = [&](int i) noexcept {
      if (++active > 1) overlap = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      ++visits.at(i);
      --active;
    };
    if (chunked) {
      if (!ex::sync_wait(ex::schedule(scheduler) |
          ex::bulk_chunked(ex::par, 256, [&](int begin, int end) noexcept {
            for (int i = begin; i < end; ++i) visit(i);
          }))) return 3;
    } else if (!ex::sync_wait(ex::schedule(scheduler) | ex::bulk(ex::par, 256, visit))) {
      return 4;
    }
    for (auto& count : visits) if (count != 1) return 5;
    if (!overlap) return 6;
  }
  return 0;
}
