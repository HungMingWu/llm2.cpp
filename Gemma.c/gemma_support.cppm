module;
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <mdspan>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <stdexec/execution.hpp>
#include <exec/lifetime.hpp>

export module gemma_support;

namespace ex = STDEXEC;

export {

// Block sizes for the m/n/k cache-blocked GEMM
inline constexpr int GEMM_MC = 128;  // rows of A resident per (jc, ic) tile block, mult of 8
inline constexpr int GEMM_NC = 256;  // cols of B packed per outer jc block, mult of 8
inline constexpr int GEMM_KC = 256;  // k-length streamed per inner pc chunk

template <typename T>
class fixed_array {
public:
    using value_type = T;
    using size_type = std::size_t;
    using iterator = T*;
    using const_iterator = const T*;

    explicit fixed_array(size_type n)
        : data_(n ? std::make_unique_for_overwrite<T[]>(n) : nullptr),
          size_(n)
    {}

    fixed_array(fixed_array&& other) noexcept
        : data_(std::move(other.data_)),
          size_(std::exchange(other.size_, 0))
    {}

    fixed_array(const fixed_array&) = delete;
    fixed_array& operator=(const fixed_array&) = delete;
    fixed_array& operator=(fixed_array&&) = delete;

    size_type size() const noexcept { return size_; }
    size_type capacity() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    T* data() noexcept { return data_.get(); }
    const T* data() const noexcept { return data_.get(); }

    T* begin() noexcept { return data(); }
    T* end() noexcept { return data() + size_; }

    const T* begin() const noexcept { return data(); }
    const T* end() const noexcept { return data() + size_; }

    T& operator[](size_type i) noexcept {
        return data_[i];
    }

    const T& operator[](size_type i) const noexcept {
        return data_[i];
    }

    T& front() noexcept { return data_[0]; }
    T& back() noexcept { return data_[size_ - 1]; }

    const T& front() const noexcept { return data_[0]; }
    const T& back() const noexcept { return data_[size_ - 1]; }

    std::span<T> span() noexcept {
        return {data(), size()};
    }

    std::span<const T> span() const noexcept {
        return {data(), size()};
    }

private:
    std::unique_ptr<T[]> data_;
    size_type size_;
};

template <typename T, std::size_t Rank>
    requires (Rank > 0)
class fixed_multiarray {
public:
    using value_type = T;
    using size_type = std::size_t;
    using extents_type = std::dims<Rank>;
    using view_type = std::mdspan<T, extents_type>;
    using const_view_type = std::mdspan<const T, extents_type>;

    template <std::integral... Sizes>
        requires (sizeof...(Sizes) == Rank)
    explicit fixed_multiarray(Sizes... sizes)
        : shape_(checked_extent(sizes)...), storage_(element_count(shape_))
    {}

    template <std::integral... Sizes>
        requires (sizeof...(Sizes) == Rank)
    explicit fixed_multiarray(std::in_place_type_t<T>, Sizes... sizes)
        : fixed_multiarray(sizes...)
    {}

    // The caller supplies at least size() readable elements. The array owns its copy.
    template <std::integral... Sizes>
        requires (sizeof...(Sizes) == Rank)
    explicit fixed_multiarray(const T* source, Sizes... sizes)
        : fixed_multiarray(sizes...)
    {
        if (empty()) return;
        if (!source) throw std::invalid_argument("null fixed_multiarray source");
        std::copy_n(source, size(), data());
    }

    fixed_multiarray(fixed_multiarray&& other) noexcept
        : shape_(std::exchange(other.shape_, extents_type{})),
          storage_(std::move(other.storage_))
    {}

    fixed_multiarray(const fixed_multiarray&) = delete;
    fixed_multiarray& operator=(const fixed_multiarray&) = delete;
    fixed_multiarray& operator=(fixed_multiarray&&) = delete;

    size_type size() const noexcept { return storage_.size(); }
    size_type capacity() const noexcept { return storage_.capacity(); }
    bool empty() const noexcept { return storage_.empty(); }
    size_type extent(size_type i) const noexcept { return shape_.extent(i); }

    T* data() noexcept { return storage_.data(); }
    const T* data() const noexcept { return storage_.data(); }
    std::span<T> span() noexcept { return storage_.span(); }
    std::span<const T> span() const noexcept { return storage_.span(); }

    view_type view() noexcept { return view_type(data(), shape_); }
    const_view_type view() const noexcept { return const_view_type(data(), shape_); }

    template <std::integral... Indices>
        requires (sizeof...(Indices) == Rank)
    T& operator[](Indices... indices) noexcept { return view()[indices...]; }

    template <std::integral... Indices>
        requires (sizeof...(Indices) == Rank)
    const T& operator[](Indices... indices) const noexcept { return view()[indices...]; }

private:
    static size_type checked_extent(std::integral auto n) {
        if (n < 0 || n > SIZE_MAX)
            throw std::length_error("invalid fixed_multiarray extent");
        return static_cast<size_type>(n);
    }

    static size_type element_count(const extents_type& shape) {
        size_type count = 1;
        for (size_type i = 0; i < Rank; ++i) {
            const auto n = shape.extent(i);
            if (n && count > SIZE_MAX / n)
                throw std::length_error("fixed_multiarray size overflow");
            count *= n;
        }
        return count;
    }

    extents_type shape_;
    fixed_array<T> storage_;
};

template <typename T, std::integral... Sizes>
fixed_multiarray(const T*, Sizes...) -> fixed_multiarray<T, sizeof...(Sizes)>;

template <typename T, std::integral... Sizes>
fixed_multiarray(std::in_place_type_t<T>, Sizes...) -> fixed_multiarray<T, sizeof...(Sizes)>;

struct scope_object
{
  using type = ex::counting_scope;

  exec::enter_scope_sender auto operator()(type* storage) const noexcept
  {
    return ex::just() | ex::then([storage]() noexcept {
      std::construct_at(storage);
      // The exit sender must complete with set_value() even after cancellation.
      constexpr ex::inline_scheduler scheduler{};
      return storage->join()
        | ex::write_env(ex::env{
            ex::prop{ex::get_start_scheduler, scheduler},
            ex::prop{ex::get_domain, ex::default_domain{}},
            ex::prop{ex::get_stop_token, ex::never_stop_token{}}
          })
        | ex::then([storage]() noexcept { std::destroy_at(storage); });
    });
  }
};

}
