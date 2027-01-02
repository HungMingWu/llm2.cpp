module;
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mdspan>
#include <span>
#include <stdfloat>
#include <stdexcept>
#include <type_traits>
#include <utility>

export module tensor;

export {

// Internal storage tags, independent of any serialized model format.
enum class TensorType : std::uint8_t { FP32 = 0, FP16 = 1, BF16 = 2, INT8 = 3 };

template<TensorType> struct tensor_traits;
template<> struct tensor_traits<TensorType::FP32> {
  using storage_type = float;
  using accumulation_type = float;
};
template<> struct tensor_traits<TensorType::FP16> {
  using storage_type = std::float16_t;
  using accumulation_type = float;
};
template<> struct tensor_traits<TensorType::BF16> {
  using storage_type = std::bfloat16_t;
  using accumulation_type = float;
};
template<> struct tensor_traits<TensorType::INT8> {
  using storage_type = std::int8_t;
  using accumulation_type = std::int32_t;
};

template<TensorType Type>
using tensor_type_t = typename tensor_traits<Type>::storage_type;

template<class T>
concept fpx_element = std::same_as<T, float> || std::same_as<T, std::float16_t>;

// The caller owns the typed objects. Strides count elements, not bytes.
template<std::size_t Rank, class Byte = const std::byte>
  requires std::same_as<std::remove_const_t<Byte>, std::byte>
struct tensor_view {
  TensorType type{};
  std::span<Byte> storage;
  std::array<std::size_t, Rank> shape{};
  std::array<std::size_t, Rank> strides{};

  template<TensorType Type>
  auto as() const {
    using T = tensor_type_t<Type>;
    using element = std::conditional_t<std::is_const_v<Byte>, const T, T>;
    using view = std::mdspan<element, std::dims<Rank>, std::layout_stride>;
    if (type != Type) throw std::invalid_argument("tensor type mismatch");
    if (reinterpret_cast<std::uintptr_t>(storage.data()) % alignof(T))
      throw std::invalid_argument("misaligned tensor");

    // Validate layout_stride preconditions before constructing the mapping.
    std::array<std::size_t, Rank> order{};
    for (std::size_t i = 0; i < Rank; ++i) order[i] = i;
    std::ranges::sort(order, [&](auto i, auto j) {
      return strides[i] != strides[j] ? strides[i] < strides[j] : shape[i] < shape[j];
    });
    std::size_t minimum = 1;
    std::size_t required = 1;
    const bool empty = std::ranges::find(shape, 0) != shape.end();
    for (auto i : order) {
      if (strides[i] < minimum || !strides[i]) throw std::invalid_argument("invalid tensor stride");
      if (shape[i] > SIZE_MAX / strides[i]) throw std::length_error("tensor size overflow");
      minimum = shape[i] * strides[i];
      if (!empty) required += (shape[i] - 1) * strides[i];
    }
    if (!empty && required > storage.size() / sizeof(T))
      throw std::out_of_range("truncated tensor");
    return view(reinterpret_cast<element*>(storage.data()),
                typename view::mapping_type(std::dims<Rank>(shape), strides));
  }

  template<TensorType Type>
  auto contiguous() const {
    auto v = as<Type>();
    using result = std::mdspan<typename decltype(v)::element_type, std::dims<Rank>>;
    result out(v.data_handle(), v.extents());
    for (std::size_t i = 0; i < Rank; ++i)
      if (v.stride(i) != out.stride(i)) throw std::invalid_argument("expected contiguous tensor");
    return out;
  }
};

template<std::size_t Rank>
using writable_tensor_view = tensor_view<Rank, std::byte>;

template<class F>
decltype(auto) visit_fpx(TensorType type, F&& f) {
  switch (type) {
    case TensorType::FP32: return std::forward<F>(f).template operator()<TensorType::FP32>();
    case TensorType::FP16: return std::forward<F>(f).template operator()<TensorType::FP16>();
    default: throw std::invalid_argument("unsupported floating point tensor");
  }
}

}
