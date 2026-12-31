# cuFFTDx configuration benchmark

Benchmarking utility for determining optimal parameters for the desired FFT size.

- `bench.cu`: correctness checks and performance benchmarking.
- `build.cmd`: optimized Windows x64 build.

`bench.cu` includes the root CUDA implementation directly, so source changes are
picked up when it is rebuilt.

## Four-Backend Comparison: Build and Run

`bench_backends.cu` runs cuFFT, cuFFTDx, Kokkos CPU, and Kokkos GPU for both float
and double using the shared library's public API. Enable `BUILD_BENCHMARK=ON` and
`BUILD_KOKKOS_FILTER=ON` in the root CMake configuration. On Windows, run from
the repository root in an **x64 Visual Studio Developer PowerShell**. Use the
working Clang/Ninja build directory, with dependency paths already configured:

```powershell
cmake -S . -B out/build/clang-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARK=ON -DBUILD_KOKKOS_FILTER=ON -DGET_INTERMED_MEMORY_REGIONS=OFF
cmake --build out/build/clang-release --target bench_backends --parallel 10
.\out\build\clang-release\bin\Release\bench_backends.exe 32003 9
```

`bench/build.cmd` is a separate NVCC-only cuFFTDx sweep, not equivalent to this comparison.

Arguments are batch count and number of timed repetitions per backend (defaults 32003 and 9).
Each backend receives three warmups, then prints median complete-call microseconds,
median internal compute microseconds, complete-call throughput in million FFTs/s,
and maximum absolute difference from cuFFT. Every warmup and measured output is
checked for finite values and absolute error <= 2e-5 (float) or 2e-12 (double).
cuFFT is a comparison reference, not an independent mathematical oracle. A failure
returns exit code 2. The default batch also exercises partial CUDA blocks and
Kokkos teams. Run batch sizes 1, 31, 32, and 33 for additional boundary checks.

Complete-call timings include transfers and host overhead, with plan creation
excluded by warmup. Internal compute timing uses CUDA events for the native CUDA
paths and a fenced host timer for Kokkos; these have different overheads. Graphs
are not used here because the public APIs synchronize internally. These timings
are therefore distinct from the graph-replayed kernel-only sweep below. CPU
execution uses the installed Kokkos default host backend and its configured
threading. The library owns Kokkos initialization and finalization.

On Windows, CMake copies the project DLL beside the benchmark. CUDA, FFTW, and
any shared Kokkos dependencies must also be discoverable by the Windows loader.
For single-configuration generators, select `-DCMAKE_BUILD_TYPE=Release`.
Use `-DGET_INTERMED_MEMORY_REGIONS=OFF` for performance measurements; enabling
snapshots adds allocations and copies to the native library paths.

## Requirements

Windows, Visual Studio C++ x64 tools, CUDA Toolkit with `sm_120` support, and
NVIDIA MathDx/cuFFTDx headers. This snapshot targets the RTX 5090 (SM 120).
The setup used CUDA 13.5 and MathDx 26.10.0 for CUDA 13. Third-party SDKs are not bundled.

## cuFFTDx Parameter Sweep: Build and run

From PowerShell in the repository root:

```powershell
.\bench\build.cmd
.\build\bench\bench.exe 32003
```

The build locates Visual Studio through `vswhere`, initializes its compiler
environment, and uses `CUDA_PATH\bin\nvcc.exe` (or `nvcc.exe` on PATH).
It defaults to the MathDx installation on this development machine. Override it:

```powershell
.\bench\build.cmd 'C:\path\to\nvidia-mathdx'
```

Alternatively set `CUFFTDX_ROOT` to that SDK root. Run from any working directory;
all build products go to `build\bench`.  CUDA runtime and cuFFT DLLs must be discoverable
on PATH when running the executable.

The optional executable argument is a positive batch count (default: 32003).
The FFT length is 32. Output goes to stdout as a table; no result files are
created unless you redirect it yourself. Exit code 2 indicates a numerical mismatch.

## What is measured

The sweep checks float and double with elements/thread in `{2,4,8,16,32}` and
FFTs/block in `{1,4,8,16,32,64}`: 60 configurations total. Each is compared against
the conventional cuFFT pipeline using mixed windowing, the smooth filter,
`mres=3`, `dm=0.5`, and reconstruction index 7. The native reference call explicitly
passes `smooth_filt=true` and `use_dx=false`.

Each candidate is timed using a CUDA graph containing 100 fused-kernel launches,
one warmup replay, and seven timed replays. The reported `median_us` is the median
GPU time per launch, excluding transfers, setup, and validation. Graphs are only a
benchmark mechanism; the production API does not use them. Do not define `GET_INTERMED_MEMORY_REGIONS`
for this benchmark: it intentionally passes no imaginary-output buffer.
CMake rejects `BUILD_BENCHMARK=ON` together with
`GET_INTERMED_MEMORY_REGIONS=ON`, so the backend comparison also uses a library
without snapshots. Both benchmark sources reject a defined snapshot macro at
compile time, including in direct builds through `build.cmd`. Defining it as
zero still counts as defined; omit the macro entirely.
