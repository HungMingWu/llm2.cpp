module;
#include <cstdint>
#include <memory>
#include <utility>
#include <stdexec/execution.hpp>
#include <exec/env.hpp>
#include <exec/static_thread_pool.hpp>

export module cpu_backend;

export struct cpu_backend {
  using scheduler_type = exec::static_thread_pool::scheduler;
  explicit cpu_backend(std::uint32_t count);
private:
  exec::static_thread_pool pool;

public:
  scheduler_type scheduler;

  template<class Sender>
  auto transform_bulk(Sender&& sender) const {
    auto& [tag, data, child] = sender;
    auto& [policy, shape, fn] = data;
    // Preserve the upstream work and let the selected backend partition the bulk range.
    auto native = exec::write_attrs(std::forward_like<Sender>(child), scheduler);
    return tag(std::move(native), policy.__get(), shape, std::forward_like<Sender>(fn));
  }
};
