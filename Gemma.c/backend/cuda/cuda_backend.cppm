module;
#include <mdspan>
#include <memory>
#include <cstddef>
#include <cstdint>
export module cuda_backend;
import cpu_backend;

export class cuda_backend {
  struct impl;
  std::unique_ptr<impl> state_;
  void multiply(float* dst, const float* mat, std::size_t mat_pitch,
                const float* src, std::size_t src_pitch, int m, int n, int k) const;

public:
  cpu_backend::scheduler_type scheduler;
  cuda_backend(int device, cpu_backend::scheduler_type host);
  ~cuda_backend();
  cuda_backend(const cuda_backend&) = delete;
  cuda_backend& operator=(const cuda_backend&) = delete;
  static bool available() noexcept;
  int device_id() const noexcept;
  std::uint64_t completed_gemms() const noexcept;
  using input = std::mdspan<const float, std::dims<2>, std::layout_stride>;
  void gemm(std::mdspan<float, std::dims<2>> dst, input mat, input src) const;
};
