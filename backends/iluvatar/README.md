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
| GEMM | FP32 and BF16 through CoreX cuBLAS. See Matmul for the mixed-output batch fallback. |
| Linear forward/backward | Implemented for FP32; server probe passed |
| Matmul forward/backward | Dedicated tests reported passing on CoreX 1.2.0 with the BF16 batch fallback |
| Training kernels: Sigmoid, AccumulateGrad | Implemented for FP32; server probe passed |
| CrossEntropy forward/backward | FP32 and BF16 with FP32 reductions. Dedicated tests reported passing |
| Embedding forward/backward | Implemented for FP32; server probe pending |
| LayerNorm forward/backward | Implemented for FP32; server probe pending |
| Softmax forward/backward | FP32 and BF16 with FP32 reductions. Dedicated tests reported passing |
| Elementwise | 42 dispatcher entries for FP32 and same-dtype BF16. Dedicated tests reported passing |
| Tensor transforms | 18 dispatcher entries covering the nine forward/backward pairs in `autograd/transform.cc`. All 20 dedicated tests reported passing on CoreX |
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

The device runtime, GEMM, and Linear probes were compiled with CoreX `clang++` against the pinned
InfiniTrain headers and passed on the Iluvatar server. Full model training, mixed precision, and
distributed communication have not been verified yet.

### Scalar device math

`src/common/kernel_helper.cuh` defines the MACA-style scalar math interface for CoreX.
It contains `Neg`, `Reciprocal`, `Sin`, `Cos`, `Tanh`, `Pow`, `Sqrt`, `Rsqrt`, `Exp`, `Log`,
`Add`, `Sub`, `Mul`, `Div`, `Sigmoid`, `Max`, `Min` and `Fma`. Each device template returns
its input type. Half and BF16 operands use FP32 arithmetic. For compound expressions,
use `ToFloat` on load and `Cast<T>` on store to avoid rounding intermediate results.
The scalar helpers do not change the dtypes accepted by individual tensor operators.

Elementwise keeps its compile-time operation dispatch and derivative formulas. Softmax,
CrossEntropy, LayerNorm, Sigmoid and gradient accumulation also call the shared helpers.
`block_reduce.cuh` handles thread cooperation and `broadcast.cuh` handles indexing.

To probe the helpers directly in FP32, FP16 and BF16, use the configured CoreX build.

```bash
cmake -S "$SRC" -B "$BUILD" -DINFINITRAIN_BACKEND=iluvatar -DBUILD_TEST=ON
cmake --build "$BUILD" --target test_iluvatar_kernel_helper -j8
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_kernel_helper$' -V
```

### Runtime and operator probes

The provider also builds a dedicated numeric Runtime probe when `BUILD_TEST=ON`. It exercises
device guard restoration, synchronous and asynchronous allocation, H2D/D2H/D2D value round trips,
cross-stream Event ordering, FP32↔BF16 Fill/Cast, `cublasSscal`, and memory-pool high-watermark
resetting:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_runtime -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_runtime$' --output-on-failure
```

Run this probe before the dedicated GEMM/Linear probes and broader PrivateUse1 suites. Full model
and distributed suites still need additional operators, optimizer support and collective communication.

The GEMM probe checks an asymmetric row-major logical product and a strided-batched product:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_gemm -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_gemm$' --output-on-failure
```

The Linear probe compares FP32 forward and all three backward gradients against the CPU
implementation, including a three-dimensional input flattened across its leading dimensions:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_linear -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_linear$' --output-on-failure
```

The FP32 training probe uses the MNIST-shaped network `Linear -> Sigmoid -> Linear ->
CrossEntropy -> Backward -> SGD` with a fixed batch. It compares the Iluvatar run with an
InfiniTrain CPU run using identical inputs, labels, initial parameters, and learning rate:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_fp32_training -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_fp32_training$' --output-on-failure
```

This probe is an integration check for FP32 autograd, gradient accumulation, and SGD updates;
it is not a real MNIST dataset or full model validation.

The Embedding probe uses a three-dimensional INT64 index tensor with repeated tokens and compares
FP32 forward output and weight gradients against the InfiniTrain CPU implementation:

```bash
cmake --build build-iluvatar-runtime --target test_iluvatar_embedding -j"$(nproc)"
ctest --test-dir build-iluvatar-runtime \
  -R '^test_iluvatar_embedding$' --output-on-failure
```

The LayerNorm implementation normalizes the last dimension of contiguous FP32 tensors `[B, S, C]`.
`weight` and `bias` are required FP32 vectors with at least `C` entries. Forward returns the output
and FP32 `mean` / `rstd` tensors of shape `[B, S]`; backward returns input, weight, and bias gradients.
The unused suffix of a longer affine vector receives zero gradient. Empty `B` or `S` is supported;
`C` must be positive. `eps` must be finite and non-negative (use positive `eps` for constant rows).
BF16, multi-dimensional normalized shapes, and optional affine parameters are not supported yet.

Forward uses two FP32 reductions (mean, then squared centered deviations) to avoid cancellation in
`E[x*x] - mean*mean`. Input gradients reduce across features; affine gradients reduce across tokens
without atomics. All launches use the provider stream; no host synchronization is added to the operators.

The nine cases cover CPU comparisons of output, mean, rstd, and all three gradients; an analytic input-gradient check;
257-feature and 257-token reductions; one feature; constant rows; large offsets with small variance;
longer affine vectors; and empty inputs. The large-offset case also uses an independent double-precision
reference. Per-element checks use `abs_error <= 2e-6 + 2e-5 * abs(reference)` and reject non-finite values.
The test prints maximum absolute and relative errors (relative denominator floored at `1e-12`).
Use verbose CTest output to see these metrics even when assertions pass:

```bash
# Run from the Backends root after syncing the new sources. Reuse the existing CoreX configuration.
cmake -S . -B "$BUILD"
cmake --build "$BUILD" --target test_iluvatar_layernorm -j"$(nproc)"
ctest --test-dir "$BUILD" -R '^test_iluvatar_layernorm$' --output-on-failure -V
```

The initial server run failed five input-gradient checks. The revised projection awaits a server rerun.

### Matmul

`src/kernels/matmul.cu` implements the three dispatcher entries called by
`infini_train/src/autograd/matmul.cc` at `c90338c`. For `X[...,M,K]` and
`W[...,K,N]`, every leading dimension must match. Both operands must have rank
at least two, contiguous row-major storage, the same device and the same
FP32 or BF16 dtype. The pinned interface has no vector promotion or batch
broadcasting. Autograd requests each gradient only if needed.

All three operations dispatch to the existing `Gemm` implementation. CoreX
cuBLAS interprets contiguous row-major data as its column-major transpose.
The implementation reverses the operand order and uses BLAS transpose flags
to compute the gradients without allocating transposed operands.

| Entry | Row-major product | BLAS A, B | trans_a, trans_b | BLAS m, n, k | lda, ldb, ldc |
| --- | --- | --- | --- | --- | --- |
| `MatmulForward` | `Y = X @ W` | W, X | N, N | N, M, K | N, K, N |
| `MatmulBackwardInput` | `dX = dY @ Wᵀ` | W, dY | T, N | K, M, N | N, N, K |
| `MatmulBackwardOther` | `dW = Xᵀ @ dY` | dY, X | N, T | N, K, M | N, K, N |

A single matrix uses zero batch strides. Larger batches use one matrix's
element count for each stride. Empty outputs skip BLAS. An empty contraction
with nonempty output returns zeros, including for either gradient.

GEMM accumulates in FP32. Forward stores the input dtype. Like Linear, backward
casts the upstream gradient to the saved operand's dtype and returns FP32
gradients. Use FP32 leaves with BF16 autocast. The pinned `Tensor::set_grad`
requires the leaf and its gradient to have the same dtype.

On the tested CoreX 1.2.0 system, the BF16 forward batch succeeded, but
`cublasGemmStridedBatchedEx` returned `CUBLAS_STATUS_NOT_SUPPORTED` (15) for
both backward products with BF16 inputs and FP32 outputs. Each matrix
succeeded with `cublasGemmEx`. For this status and dtype combination only,
`src/kernels/common/gemm.cc` retries one matrix at a time on the same BLAS
handle. The element strides advance both BF16 inputs and the FP32 output.
This keeps FP32 gradients and may increase launch overhead for many heads.
Other errors propagate normally.

The dedicated test compares values and gradients with analytic results and
InfiniTrain CPU. It also covers packed QKV through causal attention and merged
heads, plus grouped-query scores with repeated KV heads. Both integration
cases depend on the tensor transform kernels. With an existing CoreX build,
set `SRC` to the Backends repository root and run the following commands.

```bash
cmake -S "$SRC" -B "$BUILD" -DINFINITRAIN_BACKEND=iluvatar -DBUILD_TEST=ON
cmake --build "$BUILD" --target test_iluvatar_matmul -j8
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_matmul$' -V
```

### Softmax

`nn::function::Softmax(input, dim)` dispatches to `SoftmaxForward(input, dim)`. Autograd saves the
probabilities `y` and calls `SoftmaxBackward(grad_output, y, dim)`. These kernels are independent
of the existing cross-entropy implementation.

The kernels accept contiguous FP32 or BF16 tensors of rank at least one and any axis in
`[-rank, rank)`. Forward preserves the input dtype. Backward returns the promoted dtype of the
upstream gradient and saved output. Both reductions and elementwise arithmetic use FP32.
An empty dimension returns an empty tensor of the same shape without a kernel launch.

Each 256-thread block processes one slice at a time in an `[outer, width, inner]` view.
Forward subtracts the slice maximum before exponentiation. Backward computes
`dx = y * (dy - sum(dy * y, dim, keepdim=true))`. Both launches use the provider stream.
Pre-masked negative infinities have zero probability when the slice contains a finite maximum.
An all-negative-infinity slice produces NaNs, matching the pinned CPU kernel.

The ten cases cover positive and negative axes, an analytic gradient, 257/1025-wide slices,
more than 65,535 slices, large offsets, causal masks, all-negative-infinity slices, singleton
and empty dimensions, BF16 and both mixed backward dtype pairs. The empty-axis case avoids
the pinned CPU kernel's invalid first-element read. BF16 checks use exactly representable inputs
and account for rounding of the saved probabilities and final gradient. Finite comparisons use
`abs_error <= 2e-6 + 2e-5 * abs(reference)`. Mixed pairs exercise the Function's backward method
directly because `Tensor::Backward` requires matching output and upstream dtypes.

Run from the repository root with `BUILD` set to the existing CoreX build directory.

```bash
cmake -S . -B "$BUILD" -DINFINITRAIN_BACKEND=iluvatar -DBUILD_TEST=ON
cmake --build "$BUILD" --target test_iluvatar_softmax -j"$(nproc)"
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_softmax$' -V
```

### CrossEntropy

`nn::CrossEntropyLoss` takes raw logits and integer class indices. Its two dispatcher entries
are in `src/kernels/cross_entropy.cu`. The previous FP32 implementation in `training_ops.cu`
passed the original training probe. Rebuild both files together to avoid duplicate registration.
CrossEntropy and Softmax share `src/common/block_reduce.cuh` for FP32 block reductions.

- Logits are contiguous, nonempty `[..., C]` tensors of rank at least two. The last axis contains
  classes. All leading dimensions form `N` samples, so `[B, S, C]` gives `N = B * S`.
- Supply one UINT8 or INT64 label per sample in flattened order. Values must be in `[0, C)`.
  A bad index produces a NaN mean and a NaN gradient for that row. Other rows retain their
  ordinary gradients. There is no ignore index, weighting, label smoothing or vocabulary sharding.
- The direct FP32 and BF16 paths return a scalar mean loss and a logits gradient of the input
  dtype. The upstream gradient must be a matching scalar. Under autocast, the pinned framework
  promotes logits to FP32 before dispatch. The autocast probe checks the Function boundary only.
  The pinned framework requires a leaf gradient to match the leaf dtype.

Each block processes complete samples in grid-stride order. For each row, compute
`m = max(x)`, `s = sum(exp(x - m))`, then `loss = log(s) - (x[label] - m)`.
Subtracting first preserves the log term when all logits share a large offset. Each block
accumulates its contributions divided by `N` into one FP32 partial. A second kernel sums at most
65,535 partials on the same stream. No loss data is copied to the host.

Autograd saves the logits and labels. Backward recomputes the normalizer and writes
`dx[c] = (exp(x[c] - m) / s - (c == label)) * grad_output / N`.
There is no label gradient or intermediate probability tensor.

The eleven tests include CPU comparisons, double-precision finite differences, large offsets,
underflow, non-unit upstream gradients, wide class axes, grid-stride execution, invalid labels,
BF16 and autocast. Finite CPU comparisons use `abs_error <= 2e-6 + 2e-5 * abs(reference)`.
The underflow and invalid-label tests use direct expectations because the pinned CPU path
can evaluate `log(0)` or read out of bounds on those inputs.

With `SRC` set to the Backends repository root and `BUILD` to the existing CoreX build,
run the dedicated probe and regress both consumers of the shared reduction.

```bash
cmake -S "$SRC" -B "$BUILD" -DINFINITRAIN_BACKEND=iluvatar -DBUILD_TEST=ON
cmake --build "$BUILD" --target test_iluvatar_cross_entropy test_iluvatar_softmax test_iluvatar_fp32_training -j8
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_(cross_entropy|softmax|fp32_training)$' -V
```

### Tensor transforms

`src/kernels/transform.cu` implements the interfaces in InfiniTrain `c90338c`.
The kernels operate on contiguous storage using the current device stream.
The copy index is passed by value. It skips unit axes and merges contiguous runs.

| Operation | Forward | Backward |
| --- | --- | --- |
| Slice | Gather from half-open intervals with positive steps | Scatter to the original positions and zero the rest |
| Transpose | Swap two axes and materialize a contiguous tensor | Swap the same axes |
| Split / Concat | Copy axis intervals, including an uneven final split | Join gradients or separate them at the original boundaries |
| Stack | Insert an axis for equal-shaped inputs | Remove that axis from each gradient |
| RepeatInterleave | Repeat each item along an axis | Sum repeats in FP32 before storing each gradient |
| Mask | Fill masked positions with the supplied scalar | Zero masked gradients and pass other gradients through |
| Tril / Triu | Keep a triangle of the last two axes at a given diagonal | Apply the same predicate |

FP32 is the main training path. Pure copies preserve the storage dtype, including
INT64 token IDs. Triangle, masked data and repeat gradients support FP32 and BF16.
Masks can be FP32, BF16, BOOL or UINT8. Numeric values within `1e-5` of one select
the fill value. Trailing-axis broadcasting takes priority over leading-axis
alignment. A mask cannot expand the input. Gradients only flow to the data tensor.
The existing multibranch gradient accumulator requires FP32.

The dedicated target checks CPU parity, explicit expected values, three QKV
branches, a causal mask followed by Softmax, empty tensors, low-precision
accumulation and integer copies. The QKV and mask tests run independently of Matmul.
With `SRC` set to the Backends repository root and `BUILD` to an existing CoreX build,
run the following commands.

```bash
cmake -S "$SRC" -B "$BUILD" -DINFINITRAIN_BACKEND=iluvatar -DBUILD_TEST=ON
cmake --build "$BUILD" --target test_iluvatar_transform -j8
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_transform$' -V
```

### Elementwise

`src/kernels/elementwise.cu` implements the 42 entries used by the pinned framework's
`autograd/elementwise.cc`. Sigmoid remains in `training_ops.cu`.

| Group | Operations | Gradient support |
| --- | --- | --- |
| Tensor arithmetic | Add, Sub, Mul, Div | Both inputs, including broadcast reductions |
| Scalar arithmetic | AddScalar, MulScalar | Tensor input |
| Unary math | Neg, Reciprocal, Sin, Cos, Tanh, Pow, Rsqrt, Exp, Log | Tensor input, including both power directions |
| Comparisons | Equals, Lt, Le, Gt, Ge and their scalar forms | Forward only |
| Logical masks | And, Or | Forward only |

Inputs and upstream gradients must be contiguous, on the same device and have the same
FP32 or BF16 dtype. Computation and gradient reductions use FP32. Each result is written in
the input dtype. Comparisons and logical operations produce numeric zero or one. The
shared-branch gradient accumulator in `training_ops.cu` currently requires FP32.

`src/common/broadcast.cuh` aligns shapes from the right and checks each axis before allocation.
It coalesces adjacent axes with matching broadcast patterns. Same-shape operands use direct
indexing. Expanded axes use zero input strides, so the kernel never materializes repeated
operands. Backward assigns each input gradient element to one thread for fewer than 64
contributions or one 256-thread block for longer reductions. The two gradients own separate
storage. An empty result gives zero gradients for any nonempty broadcast operand.

The dedicated tests compare FP32 outputs and gradients to InfiniTrain CPU with
`abs_error <= 2e-6 + 2e-5 * abs(reference)`. The CPU baseline supports only right-operand
broadcasting, so the reversed and two-sided cases use independent expectations. The tests
also cover the framework's NewGELU with a double-precision finite difference, scaled attention
scores with Softmax, a residual and bias path with CrossEntropy, and a BF16 broadcast product.

Set `SRC` to the Backends repository root and `BUILD` to the configured CoreX build directory.

```bash
cmake -S "$SRC" -B "$BUILD" -DINFINITRAIN_BACKEND=iluvatar -DBUILD_TEST=ON
cmake --build "$BUILD" --target test_iluvatar_elementwise -j8
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_elementwise$' -V

cmake --build "$BUILD" --target test_iluvatar_softmax test_iluvatar_cross_entropy test_iluvatar_fp32_training -j8
ctest --test-dir "$BUILD" --no-tests=error -R '^test_iluvatar_(elementwise|softmax|cross_entropy|fp32_training)$' --output-on-failure
```
