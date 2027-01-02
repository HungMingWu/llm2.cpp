module;
#include <cmath>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <utility>
#include <stdexec/execution.hpp>

export module ops:layernorm;
import hybrid_executor;
import tensor;

export {

// Views are borrowed through completion. The source may alias the destination.
template<class T, class Weight = T, class Src = T>
struct layernorm_op {
  std::mdspan<T, std::dims<2>> dst;
  std::mdspan<const Src, std::dims<2>> src;
  const Weight* weight;
  const Weight* bias;
  float eps;
};

template<fpx_element T>
STDEXEC::sender auto execute_on(const cpu_backend& backend, layernorm_op<T> op) {
  return STDEXEC::schedule(backend.scheduler)
       | STDEXEC::bulk(STDEXEC::par, op.dst.extent(0), [op](std::size_t i) noexcept {
           const auto cols = op.src.extent(1);
           float mean = 0.0f;
           for (std::size_t j = 0; j < cols; ++j) {
             mean += static_cast<float>(op.src[i, j]);
           }
           mean /= static_cast<float>(cols);

           float variance = 0.0f;
           for (std::size_t j = 0; j < cols; ++j) {
             float diff = static_cast<float>(op.src[i, j]) - mean;
             variance += diff * diff;
           }
           variance /= static_cast<float>(cols);

           float inv_std = 1.0f / std::sqrt(variance + op.eps);
           for (std::size_t j = 0; j < cols; ++j) {
             op.dst[i, j] = static_cast<T>((static_cast<float>(op.src[i, j]) - mean)
                 * inv_std * static_cast<float>(op.weight[j]) + static_cast<float>(op.bias[j]));
           }
         });
}

template<fpx_element T>
STDEXEC::sender auto layernorm(hybrid_executor executor,
    std::mdspan<T, std::dims<2>> dst,
    std::mdspan<const std::type_identity_t<T>, std::dims<2>> src,
    const T* weight, const T* bias, float eps) {
  return execute(std::move(executor), layernorm_op<T>{dst, src, weight, bias, eps});
}

}
