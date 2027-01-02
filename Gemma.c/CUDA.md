# Optional CUDA FP32 and FP16 GEMM

From the repository root, use the project's C++26 compiler and a Linux CUDA Toolkit
compatible with the GPU and driver. Only the host compiler is used. If multiple
toolkits are installed, set CUDAToolkit_ROOT to the desired toolkit directory.

```sh
cmake -S . -B build-cuda -G Ninja -DGEMMA_ENABLE_CUDA=ON
cmake --build build-cuda --target Gemma hybrid_executor_test
build-cuda/Gemma.c/hybrid_executor_test --require-cuda
```

The default build leaves GEMMA_ENABLE_CUDA off and needs no CUDA libraries.
An enabled binary needs the CUDA runtime and cuBLAS libraries at load time.
If device 0 cannot initialize, automatic mode logs the reason and uses the CPU.
Run the test without --require-cuda to allow this fallback.

Automatic mode sends FP32 and FP16 gemm_fpx to cuBLAS. Generic scheduling, cooperative
mode, and other operations use CPU workers. To select a device manually, pass
the ID returned by executor.cuda_resource() to with_policy(execution_policy::manual, id).
An unsupported manual operation reports an error.

Each executor shares one serialized stream, handle, and reusable device buffers.
Each call transfers both operands and waits for the result on a CPU worker.
Small products may be slower on the GPU. Set GEMMA_CUDA_TIMING=1 to print CUDA
event timings for upload, compute and download. The test also prints elapsed
host time around sync_wait. These diagnostics include startup and scheduling
effects and are intended for troubleshooting.

FP16 uses two-byte storage and cuBLAS GemmEx with FP32 accumulation. The
standalone tests exercise both precisions. The Gemma application still uses
FP32 by default. The runtime tensor overloads require matching storage types
for all operands. They validate borrowed views before returning a sender, so
the backing storage must stay alive until completion. The internal TensorType
values are independent of file-format codes.
