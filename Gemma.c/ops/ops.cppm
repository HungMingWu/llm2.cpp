module;
#include <exec/variant_sender.hpp>
#include <stdexcept>
#include <span>

export module ops;
import hybrid_executor;
export import tensor;
export import :layernorm;
export import :gemm_fpx;
export import :gemv_fpx;

// Dispatch once per operation. Keep a single sender type for both specializations.
export {
template<class Factory, class... Inputs>
auto dispatch_fpx(Factory make, const auto& dst, const Inputs&... inputs) {
  if (((inputs.type != dst.type) || ...))
    throw std::invalid_argument("mixed tensor types are not supported");
  using result = exec::variant_sender<
      decltype(make.template operator()<TensorType::FP32>()),
      decltype(make.template operator()<TensorType::FP16>())>;
  return visit_fpx(dst.type, [&]<TensorType Type>() -> result {
    return result{make.template operator()<Type>()};
  });
}

inline auto gemm_fpx(hybrid_executor executor, writable_tensor_view<2> dst,
                     tensor_view<2> mat, tensor_view<2> src) {
  if (dst.shape[0] != src.shape[0] || dst.shape[1] != mat.shape[0] ||
      mat.shape[1] != src.shape[1]) throw std::invalid_argument("incompatible GEMM shapes");
  return dispatch_fpx([&]<TensorType Type> {
    return gemm_fpx(executor, dst.contiguous<Type>(), mat.as<Type>(), src.as<Type>());
  }, dst, mat, src);
}

inline auto gemv_fpx(hybrid_executor executor, writable_tensor_view<1> dst,
                     tensor_view<2> mat, tensor_view<1> vec) {
  if (dst.shape[0] != mat.shape[0] || vec.shape[0] != mat.shape[1])
    throw std::invalid_argument("incompatible GEMV shapes");
  return dispatch_fpx([&]<TensorType Type> {
    auto out = dst.contiguous<Type>();
    return gemv_fpx(executor, std::span(out.data_handle(), out.size()),
                    mat.contiguous<Type>(), vec.contiguous<Type>().data_handle());
  }, dst, mat, vec);
}

inline auto layernorm(hybrid_executor executor, writable_tensor_view<2> dst,
                      tensor_view<2> src, tensor_view<1> weight, tensor_view<1> bias, float eps) {
  if (dst.shape != src.shape || !src.shape[1] || weight.shape[0] != src.shape[1] ||
      bias.shape != weight.shape) throw std::invalid_argument("incompatible LayerNorm shapes");
  return dispatch_fpx([&]<TensorType Type> {
    return layernorm(executor, dst.contiguous<Type>(), src.contiguous<Type>(),
                     weight.contiguous<Type>().data_handle(), bias.contiguous<Type>().data_handle(), eps);
  }, dst, src, weight, bias);
}
}
