#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mdspan>
#include <stdexcept>
#include <thread>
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
