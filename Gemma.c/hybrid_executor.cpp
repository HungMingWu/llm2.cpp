module;
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <stdexec/execution.hpp>
#include <exec/static_thread_pool.hpp>

module hybrid_executor;

namespace ex = STDEXEC;

cpu_backend::cpu_backend(std::uint32_t count) : pool(count), scheduler(pool.get_scheduler()) {}

struct hybrid_executor::impl {
  explicit impl(std::uint32_t count) : cpu(count) {}

  cpu_backend cpu;

  const backend* find(compute_resource_id id) const noexcept {
    return id == default_resource ? &cpu : nullptr;
  }
};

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
  if (!state_->find(target)) {
    throw std::invalid_argument("unknown compute resource");
  }
  auto copy = *this;
  copy.policy_ = policy;
  copy.target_ = target;
  return copy;
}

auto hybrid_executor::dispatch() const noexcept -> const backend& {
  // Manual targets are validated at selection. With a single resource both
  // automatic selection and cooperative execution use the entire CPU pool.
  return *state_->find(policy_ == execution_policy::manual ? target_ : default_resource);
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
