#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mdspan>
#include <span>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <cstdint>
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
  if (out.front() != 99) return false;
  const auto start = std::chrono::steady_clock::now();
  if (!ex::sync_wait(std::move(pending))) return false;
  if (std::getenv("GEMMA_CUDA_TIMING")) {
    std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    std::fprintf(stderr, "GEMM %zux%zux%zu end-to-end %.3f ms\n", m, n, k, elapsed.count());
  }
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float expected = 0;
      for (std::size_t l = 0; l < k; ++l) expected += src[i, l] * mat[j, l];
      if (dst[i, j] != expected) return false;
    }
  return true;
}

#ifdef GEMMA_ENABLE_CUDA
// Probe the backend selected by the executor without exposing its internals.
struct gemm_count {};
auto execute_on(const cpu_backend&, gemm_count) { return ex::just(std::uint64_t{0}); }
auto execute_on(const cuda_backend& gpu, gemm_count) { return ex::just(gpu.completed_gemms()); }

bool check_cuda(hybrid_executor base, compute_resource_id id) {
  auto gpu = base.with_policy(execution_policy::manual, id);
  auto cpu = base.with_policy(execution_policy::manual);
  auto count = [&] { return std::get<0>(ex::sync_wait(execute(base, gemm_count{})).value()); };
  auto initial = count();
  if (!check_gemm_fpx(cpu, 3, 5, 7) || count() != initial) return false;
  if (!check_gemm_fpx(base, 3, 5, 7) || count() != initial + 1) return false;
  try {
    (void)check_layernorm(gpu);
    return false;
  } catch (const std::invalid_argument&) {
  }

  // Non-unit column stride and simultaneous submissions sharing one stream.
  std::array<float, 8> data{1, 99, 2, 99, 3, 99, 4, 99};
  std::layout_stride::mapping<std::dims<2>> mapping(
      std::dims<2>(2, 2), std::array<std::size_t, 2>{4, 2});
  cuda_backend::input input(data.data(), mapping);
  std::array<float, 4> a{}, b{};
  std::array<float, 4> identity{1, 0, 0, 1};
  if (!ex::sync_wait(ex::when_all(
          gemm_fpx(gpu, std::mdspan(a.data(), 2, 2), input, input),
          gemm_fpx(gpu, std::mdspan(b.data(), 2, 2),
                   std::mdspan(identity.data(), 2, 2), input)))) return false;
  std::array<float, 4> zero{1, 2, 3, 4};
  std::mdspan empty(data.data(), 2, 0);
  if (!ex::sync_wait(gemm_fpx(gpu, std::mdspan(zero.data(), 2, 2), empty, empty)) ||
      zero != std::array<float, 4>{}) return false;
  try {
    (void)ex::sync_wait(gemm_fpx(gpu, std::mdspan(zero.data(), 1, 2), input, input));
    return false;
  } catch (const std::invalid_argument&) {
  }

  std::array<float, 6> fractions{0.3f, 0.6f, -0.7f, 0.2f, -0.5f, 0.1f};
  std::mdspan x(fractions.data(), 2, 3);
  std::array<float, 4> reference{}, actual{};
  if (!ex::sync_wait(gemm_fpx(cpu, std::mdspan(reference.data(), 2, 2), x, x)) ||
      !ex::sync_wait(gemm_fpx(gpu, std::mdspan(actual.data(), 2, 2), x, x))) return false;
  for (std::size_t i = 0; i < actual.size(); ++i)
    if (!(std::abs(actual[i] - reference[i]) < 1e-5f)) return false;
  return count() == initial + 4 && a == std::array<float, 4>{5, 11, 11, 25}
      && b == std::array<float, 4>{1, 2, 3, 4};
}
#endif

using fp16 = tensor_type_t<TensorType::FP16>;
static_assert(sizeof(fp16) == 2);
static_assert(std::same_as<tensor_traits<TensorType::FP16>::accumulation_type, float>);
static_assert(!fpx_element<tensor_type_t<TensorType::BF16>> && !fpx_element<std::int8_t>);

bool check_views() {
  alignas(float) std::array<fp16, 8> data{};
  auto bytes = std::as_bytes(std::span(data));
  tensor_view<2> valid{TensorType::FP16, bytes, {2, 2}, {4, 2}};
  auto v = valid.as<TensorType::FP16>();
  static_assert(std::same_as<decltype(v[0, 0]), const fp16&>);
  if (&v[1, 1] != &data[6]) return false;
  auto rejected = [](tensor_view<2> view) {
    try { (void)view.as<TensorType::FP16>(); }
    catch (const std::logic_error&) { return true; }
    return false;
  };
  return rejected({TensorType::FP32, bytes, {1, 1}, {1, 1}}) &&
         rejected({TensorType::FP16, bytes.subspan(1), {1, 1}, {1, 1}}) &&
         rejected({TensorType::FP16, bytes.first(6), {2, 2}, {2, 1}}) &&
         rejected({TensorType::FP16, bytes, {2, 2}, {1, 1}}) &&
         rejected({TensorType::FP16, bytes, {SIZE_MAX, 2}, {2, 1}});
}

bool check_half_gemm(hybrid_executor executor, std::size_t m, std::size_t n) {
  constexpr auto half = TensorType::FP16;
  // 2048 + 1 - 2048 distinguishes FP32 accumulation from FP16 accumulation.
  std::vector<fp16> x(m * 4), w(n * 6), y(m * n);
  for (std::size_t i = 0; i < m; ++i) {
    x[i*4] = 2048; x[i*4+1] = static_cast<fp16>(i + 1); x[i*4+2] = -2048;
  }
  for (std::size_t j = 0; j < n; ++j) {
    w[j*6] = 1; w[j*6+2] = static_cast<fp16>(j + 1); w[j*6+4] = 1;
  }
  tensor_view<2> src{half, std::as_bytes(std::span(x)), {m, 3}, {4, 1}};
  tensor_view<2> mat{half, std::as_bytes(std::span(w)), {n, 3}, {6, 2}};
  writable_tensor_view<2> dst{half, std::as_writable_bytes(std::span(y)), {m, n}, {n, 1}};
  auto wrong = mat;
  wrong.type = TensorType::FP32;
  try {
    (void)gemm_fpx(executor, dst, wrong, src);
    return false;
  } catch (const std::invalid_argument&) {
  }
  auto work = gemm_fpx(executor, dst, mat, src);
  if (!ex::sync_wait(std::move(work))) return false;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j)
      if (y[i*n+j] != static_cast<fp16>((i+1)*(j+1))) return false;
  return true;
}

bool check_half_cpu(hybrid_executor executor) {
  std::array<fp16, 6> weights{2048, 1, -2048, 3, 4, 5};
  std::array<fp16, 3> vec{1, 1, 1};
  std::array<fp16, 2> out{};
  constexpr auto half = TensorType::FP16;
  auto mv = gemv_fpx(executor,
      writable_tensor_view<1>{half, std::as_writable_bytes(std::span(out)), {2}, {1}},
      tensor_view<2>{half, std::as_bytes(std::span(weights)), {2, 3}, {3, 1}},
      tensor_view<1>{half, std::as_bytes(std::span(vec)), {3}, {1}});
  if (!ex::sync_wait(std::move(mv))
      || out[0] != 1 || out[1] != 12) return false;
  std::array<fp16, 4> x{1, 5, 7, 7};
  const fp16 scale[]{2, 3}, bias[]{1, -1};
  auto norm = layernorm(executor,
      writable_tensor_view<2>{half, std::as_writable_bytes(std::span(x)), {2, 2}, {2, 1}},
      tensor_view<2>{half, std::as_bytes(std::span(x)), {2, 2}, {2, 1}},
      tensor_view<1>{half, std::as_bytes(std::span(scale)), {2}, {1}},
      tensor_view<1>{half, std::as_bytes(std::span(bias)), {2}, {1}}, 2.25f);
  if (!ex::sync_wait(std::move(norm))) return false;
  return std::abs(float(x[0]) + 0.6f) < 0.001f && std::abs(float(x[1]) - 1.4f) < 0.001f
      && x[2] == 1 && x[3] == -1;
}

int main(int argc, char** argv) {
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
  if (!base.cuda_resource() && argc > 1 && std::string_view(argv[1]) == "--require-cuda") {
    std::fprintf(stderr, "CUDA test requires a usable GPU\n");
    return 15;
  }
#ifdef GEMMA_ENABLE_CUDA
  if (auto id = base.cuda_resource()) {
    if (!check_cuda(base, *id)) return 16;
  } else {
    std::fprintf(stderr, "CUDA unavailable, testing CPU fallback only\n");
  }
#endif
  auto manual = base.with_policy(policy::manual, hybrid_executor::default_resource);
  if (!check_views() || !check_half_cpu(manual) || !check_half_gemm(manual, 3, 5)
      || !check_half_gemm(manual, 11, 13)) return 17;
#ifdef GEMMA_ENABLE_CUDA
  if (auto id = base.cuda_resource()) {
    auto count = [&] { return std::get<0>(ex::sync_wait(execute(base, gemm_count{})).value()); };
    const auto before = count();
    if (!check_gemm_fpx(base, 3, 5, 3) || !check_half_gemm(base, 3, 5) || !check_half_gemm(base.with_policy(policy::manual, *id), 11, 13)
        || count() != before + 3) return 18;
  }
#endif
  auto cooperative = manual.with_policy(policy::cooperative);
  if (base.policy() != policy::automatic || manual.policy() != policy::manual ||
      cooperative.policy() != policy::cooperative || manual == base ||
      manual != base.with_policy(policy::manual) ||
      cooperative.with_policy(policy::automatic) != base) return 8;

  try {
    (void)base.with_policy(policy::manual, compute_resource_id{99});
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
