module;
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>

module cuda_backend;
import cpu_backend;
import tensor;

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS status " + std::to_string(static_cast<int>(status)));
}

struct device_buffer {
  void* data = nullptr;
  std::size_t capacity = 0;

  void reserve(std::size_t bytes) {
    if (capacity >= bytes) return;
    if (data) check(cudaFree(data));
    data = nullptr;
    capacity = 0;
    check(cudaMalloc(&data, bytes));
    capacity = bytes;
  }
  ~device_buffer() { if (data) cudaFree(data); }
};

std::size_t bytes(std::size_t count, std::size_t element_size) {
  if (count > std::numeric_limits<std::size_t>::max() / element_size)
    throw std::length_error("CUDA buffer size overflow");
  return count * element_size;
}
}

struct cuda_backend::impl {
  int device;
  std::mutex mutex;
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  device_buffer a, b, c;
  std::atomic<std::uint64_t> completed{0};

  cudaEvent_t events[4]{};
  explicit impl(int id) : device(id) {}
  ~impl() {
    cudaSetDevice(device);
    for (auto event : events) if (event) cudaEventDestroy(event);
    if (handle) cublasDestroy(handle);
    if (stream) cudaStreamDestroy(stream);
  }
};

bool cuda_backend::available() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

cuda_backend::cuda_backend(int device, cpu_backend::scheduler_type host)
    : state_(std::make_unique<impl>(device)), scheduler(host) {
  check(cudaSetDevice(device));
  check(cudaStreamCreateWithFlags(&state_->stream, cudaStreamNonBlocking));
  if (std::getenv("GEMMA_CUDA_TIMING"))
    for (auto& event : state_->events) check(cudaEventCreate(&event));
  check(cublasCreate(&state_->handle));
  check(cublasSetStream(state_->handle, state_->stream));
  check(cublasSetMathMode(state_->handle, CUBLAS_PEDANTIC_MATH));
}

cuda_backend::~cuda_backend() = default;
int cuda_backend::device_id() const noexcept { return state_->device; }
std::uint64_t cuda_backend::completed_gemms() const noexcept { return state_->completed.load(); }

void cuda_backend::multiply(TensorType type, void* dst, const void* mat, std::size_t mat_pitch,
                            const void* src, std::size_t src_pitch, int m, int n, int k) const {
  auto& s = *state_;
  std::lock_guard lock(s.mutex);
  check(cudaSetDevice(s.device));
  const bool half = type == TensorType::FP16;
  const auto size = half ? sizeof(tensor_type_t<TensorType::FP16>) : sizeof(float);
  const auto width = bytes(k, size);
  const auto output_bytes = bytes(std::size_t(m) * n, size);
  s.a.reserve(bytes(n, width));
  s.b.reserve(bytes(m, width));
  s.c.reserve(output_bytes);
  auto upload = [&](void* device, const void* host, std::size_t stride, int rows) {
    if (stride == std::size_t(k))
      check(cudaMemcpyAsync(device, host, width * rows, cudaMemcpyHostToDevice, s.stream));
    else
      check(cudaMemcpy2DAsync(device, width, host, bytes(stride, size), width, rows,
                              cudaMemcpyHostToDevice, s.stream));
  };
  auto mark = [&](int index) {
    if (s.events[index]) check(cudaEventRecord(s.events[index], s.stream));
  };
  try {
    mark(0);
    upload(s.a.data, mat, mat_pitch, n);
    upload(s.b.data, src, src_pitch, m);
    mark(1);
    // Row-major dst = src * mat^T is column-major dst^T = mat * src^T.
    const float alpha = 1, beta = 0;
    if (half) {
      check(cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                         s.a.data, CUDA_R_16F, k, s.b.data, CUDA_R_16F, k, &beta,
                         s.c.data, CUDA_R_16F, n, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    } else {
      check(cublasSgemm(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                        static_cast<float*>(s.a.data), k, static_cast<float*>(s.b.data), k,
                        &beta, static_cast<float*>(s.c.data), n));
    }
    mark(2);
    check(cudaMemcpyAsync(dst, s.c.data, output_bytes, cudaMemcpyDeviceToHost, s.stream));
    mark(3);
    check(cudaStreamSynchronize(s.stream));
    if (s.events[0]) {
      float ms[3];
      for (int i = 0; i < 3; ++i)
        check(cudaEventElapsedTime(&ms[i], s.events[i], s.events[i + 1]));
      std::fprintf(stderr, "CUDA GEMM %dx%dx%d upload=%zu download=%zu H2D %.3f ms compute %.3f ms D2H %.3f ms\n",
                   m, n, k, width * (std::size_t(m) + n), output_bytes, ms[0], ms[1], ms[2]);
    }
    ++s.completed;
  } catch (...) {
    // Drain earlier transfers before releasing borrowed host views.
    cudaStreamSynchronize(s.stream);
    throw;
  }
}
