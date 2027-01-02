module;
#include <algorithm>
#include <climits>
#include <cstddef>
#include <mdspan>
#include <stdexcept>
#include <vector>
#include <type_traits>
#include <stdfloat>
module cuda_backend;
import tensor;

template<fpx_element T>
void cuda_backend::gemm(std::mdspan<T, std::dims<2>> dst, matrix<T> mat, matrix<T> src) const {
  const auto m = dst.extent(0), n = dst.extent(1), k = src.extent(1);
  if (src.extent(0) != m || mat.extent(0) != n || mat.extent(1) != k)
    throw std::invalid_argument("incompatible GEMM extents");
  if (!m || !n) return;
  if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
    throw std::length_error("cuBLAS GEMM dimension exceeds INT_MAX");
  if (!k) {
    std::fill_n(dst.data_handle(), dst.size(), T{});
    return;
  }

  auto pack = [k](matrix<T> view, std::vector<T>& storage) -> matrix<T> {
    if (view.stride(1) == 1) return view;
    storage.resize(view.size());
    std::mdspan packed(storage.data(), view.extent(0), k);
    for (std::size_t i = 0; i < view.extent(0); ++i)
      for (std::size_t j = 0; j < k; ++j) packed[i, j] = view[i, j];
    return packed;
  };
  std::vector<T> weights, activations;
  mat = pack(mat, weights);
  src = pack(src, activations);
  multiply(std::is_same_v<T, float> ? TensorType::FP32 : TensorType::FP16,
           dst.data_handle(), mat.data_handle(), mat.stride(0),
           src.data_handle(), src.stride(0), m, n, k);
}

template void cuda_backend::gemm<float>(std::mdspan<float, std::dims<2>>, input, input) const;
template void cuda_backend::gemm<std::float16_t>(std::mdspan<std::float16_t, std::dims<2>>,
    matrix<std::float16_t>, matrix<std::float16_t>) const;
