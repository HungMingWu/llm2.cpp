module;
#include <algorithm>
#include <climits>
#include <cstddef>
#include <mdspan>
#include <stdexcept>
#include <vector>
module cuda_backend;

void cuda_backend::gemm(std::mdspan<float, std::dims<2>> dst, input mat, input src) const {
  const auto m = dst.extent(0), n = dst.extent(1), k = src.extent(1);
  if (src.extent(0) != m || mat.extent(0) != n || mat.extent(1) != k)
    throw std::invalid_argument("incompatible GEMM extents");
  if (!m || !n) return;
  if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
    throw std::length_error("cuBLAS GEMM dimension exceeds INT_MAX");
  if (!k) {
    std::fill_n(dst.data_handle(), dst.size(), 0.0f);
    return;
  }

  auto pack = [k](input view, std::vector<float>& storage) -> input {
    if (view.stride(1) == 1) return view;
    storage.resize(view.size());
    std::mdspan packed(storage.data(), view.extent(0), k);
    for (std::size_t i = 0; i < view.extent(0); ++i)
      for (std::size_t j = 0; j < k; ++j) packed[i, j] = view[i, j];
    return packed;
  };
  std::vector<float> weights, activations;
  mat = pack(mat, weights);
  src = pack(src, activations);
  multiply(dst.data_handle(), mat.data_handle(), mat.stride(0),
           src.data_handle(), src.stride(0), m, n, k);
}
