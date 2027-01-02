module;
#include <cstdint>
#include <cstdio>
#include <optional>
#include <memory>
#include <stdexcept>
#include <stdexec/execution.hpp>
#include <exec/static_thread_pool.hpp>

module hybrid_executor;

namespace ex = STDEXEC;

struct hybrid_executor::impl {
  explicit impl(std::uint32_t count) : cpu(count) {
#ifdef GEMMA_ENABLE_CUDA
    try {
      gpu.emplace(0, cpu.scheduler);
    } catch (const std::runtime_error& error) {
      std::fprintf(stderr, "CUDA unavailable, using CPU: %s\n", error.what());
    }
#endif
  }
  cpu_backend cpu;
#ifdef GEMMA_ENABLE_CUDA
  std::optional<cuda_backend> gpu;
#endif
};

#ifdef GEMMA_ENABLE_CUDA
const cuda_backend* hybrid_executor::gpu() const noexcept {
  return state_->gpu ? &*state_->gpu : nullptr;
}
#endif

std::optional<compute_resource_id> hybrid_executor::cuda_resource() const noexcept {
#ifdef GEMMA_ENABLE_CUDA
  if (gpu()) return compute_resource_id{1};
#endif
  return std::nullopt;
}

hybrid_executor::hybrid_executor(std::uint32_t thread_count) {
  if (thread_count == 0) {
    throw std::invalid_argument("hybrid_executor requires at least one thread");
  }
  state_ = std::make_shared<impl>(thread_count);
}

hybrid_sender hybrid_executor::schedule() const noexcept { return {*this}; }

hybrid_executor hybrid_executor::with_policy(execution_policy policy) const {
  if (policy == execution_policy::manual) return with_policy(policy, default_resource);
  if (policy != execution_policy::automatic && policy != execution_policy::cooperative) {
    throw std::invalid_argument("unknown execution policy");
  }
  auto copy = *this;
  copy.policy_ = policy;
  copy.target_ = default_resource;
  return copy;
}

hybrid_executor hybrid_executor::with_policy(execution_policy policy, compute_resource_id target) const {
  if (policy != execution_policy::manual) {
    throw std::invalid_argument("only manual execution accepts a resource ID");
  }
  if (target != default_resource && cuda_resource() != target) {
    throw std::invalid_argument("unknown compute resource");
  }
  auto copy = *this;
  copy.policy_ = policy;
  copy.target_ = target;
  return copy;
}

auto hybrid_executor::dispatch() const noexcept -> const backend& {
  // Generic schedule and bulk always run on the host.
  return state_->cpu;
}

auto hybrid_executor::query(ex::get_forward_progress_guarantee_t tag) const noexcept
    -> ex::forward_progress_guarantee {
  return tag(dispatch().scheduler);
}

auto hybrid_executor::query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept
    -> hybrid_executor {
  return *this;
}

hybrid_domain hybrid_executor::query(ex::get_completion_domain_t<ex::set_value_t>) const noexcept {
  return {};
}

static_assert(ex::scheduler<hybrid_executor>);
static_assert(std::constructible_from<ex::task_scheduler, hybrid_executor>);
