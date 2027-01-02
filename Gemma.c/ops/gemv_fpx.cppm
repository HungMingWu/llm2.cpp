module;
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mdspan>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <stdexec/execution.hpp>

export module ops:gemv_fpx;
import hybrid_executor;
import tensor;

namespace gemv_fpx_detail {
namespace ex = STDEXEC;

struct bulk_counter {
    std::atomic<std::size_t> next{0};

    bulk_counter() noexcept = default;

    bulk_counter(bulk_counter&& other) noexcept
        : next(other.next.load(std::memory_order_relaxed))
    {}

    bulk_counter(const bulk_counter&) = delete;
};

template <class F>
auto bulk_dynamic(
    std::size_t n,
    std::size_t chunk_size,
    F f)
{
    if (chunk_size == 0)
        throw std::invalid_argument("invalid chunk size");

    auto chunks = n / chunk_size + (n % chunk_size != 0);

    return ex::then([] {
        return bulk_counter{};
    })
    | ex::bulk_chunked(ex::par, chunks,
        [n, chunks, chunk_size, f = std::move(f)]
        (auto, auto, bulk_counter& counter) {
            while (true) {
                auto id = counter.next.fetch_add(
                    1, std::memory_order_relaxed);

                if (id >= chunks)
                    break;

                auto begin = id * chunk_size;
                auto end = begin + std::min(chunk_size, n - begin);

                for (auto i = begin; i < end; ++i)
                    f(i);
            }
        })
    | ex::then([](auto&&) {});
}

} // namespace gemv_fpx_detail

export {

// dst[m] = mat[m,n] @ vec[n]. All views are borrowed until completion.
template<class T, class Weight = T, class Src = T>
struct gemv_fpx_op {
  std::span<T> dst;
  std::mdspan<const Weight, std::dims<2>> mat;
  std::span<const Src> vec;
};

template<fpx_element T>
STDEXEC::sender auto execute_on(const cpu_backend& backend, gemv_fpx_op<T> op) {
  return STDEXEC::schedule(backend.scheduler)
       | gemv_fpx_detail::bulk_dynamic(op.mat.extent(0), 64, [op](std::size_t i) noexcept {
           float sum = 0.0f;
           for (std::size_t j = 0; j < op.mat.extent(1); ++j)
             sum += static_cast<float>(op.mat[i, j]) * static_cast<float>(op.vec[j]);
           op.dst[i] = static_cast<T>(sum);
         });
}

template<fpx_element T>
STDEXEC::sender auto gemv_fpx(hybrid_executor executor,
    std::span<std::type_identity_t<T>> dst,
    std::mdspan<const std::type_identity_t<T>, std::dims<2>> mat,
    const T* vec) {
  return execute(std::move(executor), gemv_fpx_op<T>{dst, mat, {vec, mat.extent(1)}});
}

}
