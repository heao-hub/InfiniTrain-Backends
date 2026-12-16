# Iluvatar Backend

This backend targets [Iluvatar CoreX](https://developer.iluvatar.com/) GPUs through InfiniTrain's
`PrivateUse1` device slot. The device runtime is bound to the CUDA-compatible API that ships with
the CoreX SDK, and device code is compiled by the SDK's `clang++` in `ivcore` mode.

See the [repository README](../../README.md) for the project overview and the common build options.

## Status

| Component | State |
| --- | --- |
| Device runtime: device switching, memory, copy, stream, event, cuBLAS handle | Implemented |
| Base kernels: `Cast`, `Fill`, `NoOpForward`, `NoOpBackward` | Implemented |
| GEMM | Implemented for FP32 and BF16 through CoreX cuBLAS; hardware validation pending |
| Training kernels: Linear, LayerNorm, Softmax, cross entropy, ... | Not implemented |
| Collective communication | Not implemented |

`RegisterBackend()` succeeds because the runtime and the registered kernels are linked. GEMM is
available for FP32/BF16 inputs with FP32 accumulation; model training still needs the remaining
kernels and stops at `Kernel not found` until they are added.

## Requirements

- Linux with a working CoreX driver and SDK. Verified at header level with CoreX SDK 1.2.0 and
  driver 4.3.0.
- A C++20 standard library that provides `<format>`, which InfiniTrain needs. The SDK's `clang++`
  uses the system libstdc++; GCC 9 or older does not provide that header.
- CMake 3.28 or newer and GNU Make.

## GPU Architecture

Device code is compiled for `ILUVATAR_CUDA_ARCH`, which defaults to `ivcore20` for TG-V200. The
compiler default, `ivcore11`, targets 天垓150 and 智铠 and fails at kernel launch on a TG-V200 with
`invalid device function`. Pass another value when building for a different card:

```bash
cmake -S . -B build -DINFINITRAIN_BACKEND=iluvatar -DILUVATAR_CUDA_ARCH=ivcore11
```

## Build

```bash
git submodule update --init --recursive
export COREX_HOME=/usr/local/corex

cmake -S . -B build -DINFINITRAIN_BACKEND=iluvatar
cmake --build build -j
```

Executables load the CoreX runtime from the SDK at run time:

```bash
export LD_LIBRARY_PATH="$COREX_HOME/lib64:${LD_LIBRARY_PATH}"
```

## Validation

The device runtime and the low-precision conversion helper were compiled with CoreX `clang++`
against the InfiniTrain v0.7.0 headers and run on a TG-V200. Device count, async allocation,
H2D/D2H/D2D copies, cross-stream event ordering, `cublasSscal` and memory pool high watermarks all
returned correct results. The full CMake build and model training have not been verified yet.

The provider also builds a dedicated numeric Runtime probe when `BUILD_TEST=ON`. It exercises
device guard restoration, synchronous and asynchronous allocation, H2D/D2H/D2D value round trips,
cross-stream Event ordering, FP32↔BF16 Fill/Cast, `cublasSscal`, and memory-pool high-watermark
resetting:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_runtime -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_runtime$' --output-on-failure
```

Run this probe before the dedicated GEMM probe and broader PrivateUse1 suites. The remaining
model and distributed suites still require Linear, activation, normalization, loss, optimizer,
and CCL implementations that are not part of this provider yet.

The GEMM probe checks an asymmetric row-major logical product and a strided-batched product:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_gemm -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_gemm$' --output-on-failure
```
