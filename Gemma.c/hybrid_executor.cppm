module;
#include <cstdint>
#include <memory>
#include <utility>
#include <stdexec/execution.hpp>
#include <exec/env.hpp>
#include <exec/static_thread_pool.hpp>

export module hybrid_executor;

export enum class execution_policy { manual, automatic, cooperative };

// Resource IDs are local to the shared execution context.
export struct compute_resource_id {
  std::uint32_t value;
  bool operator==(const compute_resource_id&) const noexcept = default;
};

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

export struct hybrid_sender;
export struct hybrid_domain;

export class hybrid_executor {
  // Keep the executor and operation alive until the selected kernel completes.
  // Backend overloads are found by ADL when the operation is instantiated.
  template<class Operation>
  friend auto execute(hybrid_executor executor, Operation op) {
    return STDEXEC::just(std::move(executor), std::move(op))
         | STDEXEC::let_value([](hybrid_executor& owner, Operation& operation) {
             return execute_on(owner.dispatch(), operation);
           });
  }

  friend struct hybrid_sender;
  friend struct hybrid_domain;
  struct impl;
  std::shared_ptr<impl> state_;
  execution_policy policy_ = execution_policy::automatic;
  compute_resource_id target_ = default_resource;
  using backend = cpu_backend;
  [[nodiscard]] const backend& dispatch() const noexcept;

public:
  using scheduler_concept = STDEXEC::scheduler_tag;

  static constexpr compute_resource_id default_resource{0};

  explicit hybrid_executor(std::uint32_t thread_count);
  [[nodiscard]] execution_policy policy() const noexcept { return policy_; }
  [[nodiscard]] hybrid_executor with_policy(execution_policy policy) const;
  [[nodiscard]] hybrid_executor with_policy(execution_policy policy, compute_resource_id target) const;
  bool operator==(const hybrid_executor&) const noexcept = default;
  [[nodiscard]] hybrid_sender schedule() const noexcept;
  [[nodiscard]] STDEXEC::forward_progress_guarantee
  query(STDEXEC::get_forward_progress_guarantee_t) const noexcept;
  [[nodiscard]] hybrid_executor
  query(STDEXEC::get_completion_scheduler_t<STDEXEC::set_value_t>) const noexcept;
  [[nodiscard]] hybrid_domain
  query(STDEXEC::get_completion_domain_t<STDEXEC::set_value_t>) const noexcept;
};

export struct hybrid_sender {
private:
  using native_sender = STDEXEC::schedule_result_t<hybrid_executor::backend::scheduler_type>;

public:
  using sender_concept = STDEXEC::sender_tag;
  hybrid_executor executor;

  [[nodiscard]] hybrid_executor get_env() const noexcept { return executor; }

  template<class Self, class Env>
  static consteval auto get_completion_signatures() noexcept {
    return STDEXEC::get_completion_signatures<native_sender, Env>();
  }

  template<class Receiver>
  struct operation {
    hybrid_executor owner;
    STDEXEC::connect_result_t<native_sender, Receiver> inner;

    void start() & noexcept { STDEXEC::start(inner); }
  };

  template<class Receiver>
  auto connect(Receiver receiver) const noexcept {
    return operation<Receiver>{executor, STDEXEC::connect(
        executor.dispatch().scheduler.schedule(), std::move(receiver))};
  }
};

export struct hybrid_domain : STDEXEC::default_domain {
  template<class Sender, class Env, class Tag = STDEXEC::tag_of_t<Sender>>
    requires (std::same_as<Tag, STDEXEC::bulk_chunked_t> ||
              std::same_as<Tag, STDEXEC::bulk_unchunked_t>)
  static auto transform_sender(STDEXEC::set_value_t, Sender&& sender, const Env& env) {
    auto executor = STDEXEC::get_completion_scheduler<STDEXEC::set_value_t>(
        STDEXEC::get_env(sender), env);
    return executor.dispatch().transform_bulk(std::forward<Sender>(sender));
  }
};
