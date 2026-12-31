# cuFFT(Dx) Fourier Filter with Single-Point Reconstruction

## Overview

A GPU-accelerated Fourier filtering library specialized for applications in which the filtered signal is needed at only a single point within each transform domain.  Originally developed for magnetic field-aligned Fourier filtering, as employed in the XGC gyrokinetic particle-in-cell code.

Unlike conventional Fourier filtering, single-point reconstruction does not require a complete inverse FFT. The Fourier filter, inverse transform phase factor, and normalization are consolidated into a single set of precomputed coefficients.  Reconstruction then reduces to a weighted summation of the Fourier spectrum, replacing the inverse FFT butterfly operations with a parallel reduction.

## The Math

A batch (index $b$) of n-element functions $f_b(\tilde{\theta})$ is optionally Hann-windowed to enforce periodicity, FFT forward transformed, filtered, and evaluated in real space at a single point $\tilde{\theta}_j = 2\pi j/n$, where $j=0,\ldots,n-1$ within the n-element domain.  That is:

$$
\Large
\forall b:\quad
\overline{f}_b(\tilde{\theta}_j) =
\sum_{\tilde{n}}
\left[
	\exp{(i\tilde{n}\tilde{\theta}_j)} \cdot
	G(\tilde{n}) \cdot
	\mathcal{F}_{\tilde{n}}
	\left(W_b(\tilde{\theta}) \cdot f_b(\tilde{\theta})\right)
\right]
$$

where $`\mathcal{F}_{\tilde{n}}(f)=\sum_{j=0}^{n-1} [f(\tilde{\theta}_j) \cdot \exp(-i\tilde{n}\tilde{\theta}_j)]`$ is the (unnormalized) forward FFT operation for single mode $\tilde{n}$, overbar $\overline{\cdot}$ quantities correspond to Fourier filtered quantities, and tilde $\widetilde{\cdot}$ quantities correspond to variables in the FFT domain (size n).

The optional periodic Hann window, employed to impose periodicity on $f_b$, is given by:

$$
\Large
W_b(\tilde{\theta}) =
\begin{cases}
\frac{1}{2}\left[1-\cos(\tilde{\theta})\right],
	& \text{windowing enabled} \\
	1, & \text{otherwise}
\end{cases}
$$

The normalized, smooth tanh-based spectral filter is given by:

$$
\Large
G(\tilde{n}) = 
\frac{1}{n}
\frac{
	1-\tanh\left(
		\frac{|\tilde{n}|-\tilde{n}_{\mathrm{res}}}{\Delta \tilde{n}}
	\right)
}{
	1+\tanh\left(
		\frac{\tilde{n}_{\mathrm{res}}}{\Delta \tilde{n}}
	\right)
}
$$

Note that $`\tilde{\theta}_j`$ is a single location in the FFT domain (size n), whereas $\tilde{\theta}$ is a variable (FFT domain angular coordinate) of size n.  Therefore, the algorithm takes in a batch of FFT domains of size n (total size: $`n \cdot N_{batch}`$) and returns their Fourier filtered value at a single point within that domain for each domain in the batch (total size: $`N_{batch}`$).  This eliminates the need for a complete inverse FFT, replacing its butterfly operations with an element-wise multiplication followed by a reduction.

Although this was designed for a particular magnetic field-aligned Fourier filtering, to be conducted in XGC, the algorithm is quite general and makes no assumptions about magnetic field geometry (including the presence of a $B$ field at all) or its associated concepts (resonant modes, safety factor, etc).

## Implementation

Two CUDA implementations are provided, selectable by an input boolean:

- **cuFFT:** A conventional batched FFT implementation with separate kernels for windowing, spectral filtering, and reconstruction.
- **cuFFTDx:** A fused implementation performing windowing, forward transformation, spectral filtering, and reconstruction within a single GPU kernel, eliminating intermediate global-memory transfers between these stages.

Kokkos FFT is also provided in **CPU and GPU execution** variants, for comparison.  Kokkos FFT code is in an experimental / alpha state and has only been tested on Windows with cmake and LLVM.  The library owns Kokkos initialization and finalization; initializing and finalizing Kokkos from the caller is not supported.

The library employs modern C++ features, including templates, concepts, RAII, and compile-time specialization, to support multiple floating-point precisions, minimize runtime branch divergence, and facilitate compiler optimization.  CUDA streams and events are used for coarse-grained performance profiling.

## Data Layout

Input data must be contiguous in memory along the Fourier transform direction. All remaining dimensions are flattened into a batch of independent one-dimensional transforms. No explicit mesh geometry or toroidal-plane count is assumed.

Optional periodic Hann windowing is controlled by the Boolean array `do_window`, containing `n_mesh` elements. Windowing flags repeat across successive groups of `n_mesh` transforms.

For general-purpose applications requiring independent windowing control for every transform, simply set `n_mesh = n_batch` and provide one Boolean flag per transform.

The output consists of one reconstructed value per transform - i.e. the number of data points in out arrays is 1/fft_size times the number of data points in the in array.

## API

Both single- and double-precision interfaces are exposed through a C-compatible shared-library API.

| Function | Description |
|---|---|
| `execute_filter_FLT()` | Execute the filter using single-precision arithmetic. |
| `execute_filter_DBL()` | Execute the filter using double-precision arithmetic. |
| `execute_kokkos_filter_FLT()` / `execute_kokkos_filter_DBL()` | Execute the Kokkos filter in single/double precision; `usegpu=false` selects CPU and `true` selects GPU. Available with `BUILD_KOKKOS_FILTER=ON`. |
| `get_elapsed_time()` | Return the most recent compute time in milliseconds, excluding transfers and initialization. Native CUDA paths use CUDA events; Kokkos uses a host timer through the execution-space fence. |
| `get_memory_region()` | Copy a native CUDA intermediate snapshot to the caller. Available only with `GET_INTERMED_MEMORY_REGIONS=ON`, independently of build type. |
| `cleanup_kokkos()` | Release cached Kokkos plans and views without finalizing Kokkos. Call before `cleanup()` when explicitly releasing both backends' resources. |
| `cleanup()` | Release allocated GPU memory, FFT plans, streams, and events. Note, RAII handles this automatically on library unload, but a user-called option is provided to allow the user to explicitly free GPU resources while allowing the library to remain loaded. |

FFT plans, device allocations, and precomputed coefficients are retained between compatible executions and automatically reinitialized when configuration parameters change.

A MATLAB example and testing script are included, demonstrating shared-library access, numerical verification, and performance benchmarking.

## Build Requirements

- NVIDIA CUDA Toolkit 13.x (development environment).
- C++20 or newer, required for C++ concepts.
- NVIDIA cuFFT.
- NVIDIA MathDx/cuFFTDx and its dependencies for the optional fused implementation.
- A CUDA-capable GPU compatible with the selected FFT configuration.
- CMake 3.29 or newer; Ninja for the command-line examples below.
- With `BUILD_KOKKOS_FILTER=ON` (the default): Kokkos 5.x with CUDA and Serial
  enabled, KokkosFFT 2.x configured for cuFFT and FFTW, and FFTW libraries for
  both float and double precision. These must be installed with their CMake
  package files. Imported targets carry the configured dependency information.

Although cuFFTDx itself requires only C++17, this project requires C++20.

The project can be built using NVIDIA NVCC with Visual Studio/MSVC. Note that MSVC is not officially supported by current cuFFTDx releases.

The current CMake build requires MathDx/cuFFTDx. `BUILD_KOKKOS_FILTER=OFF`
omits the Kokkos source and dependencies while retaining both native CUDA paths.

## Build Instructions

CMake is the supported build system for both Visual Studio and command-line
builds. Source lists, dependencies, and compiler settings are maintained in the
root `CMakeLists.txt`.

On a fresh configuration, CMake defaults to **clang++** for both C++ and CUDA.
Explicit compiler settings and toolchain files take precedence. NVCC is also
accepted as `CMAKE_CUDA_COMPILER`; select a compatible host compiler when using it.

Install CMake 3.29 or newer, Ninja, CUDA 13.x, and the MathDx/cuFFTDx SDK.
The current source and CMake defaults target the RTX 5090 (`sm_120`), matching
`SM<1200>` in `kernels_and_such.cu`; changing the GPU target requires keeping
both settings consistent. Use a CUDA Toolkit version that supports this target.

Run the commands below from the repository root. Replace `CUFFTDX_ROOT` with
your MathDx installation directory, containing `include/cufftdx.hpp`. This path
can alternatively be supplied through the `CUFFTDX_ROOT` environment variable.
CMake, Ninja, and the selected compilers must be available in the build environment.

### Dependency discovery

Set `CMAKE_PREFIX_PATH` to the dependency installation roots, not their `include`
or `lib` subdirectories. On Windows, create or append to the **user environment
variable** for the account running Visual Studio. For this development machine:

```text
C:\Users\Tom\opt\kokkos-5.3.1;C:\Users\Tom\opt\kokkos-fft-2.0.0;C:\Users\Tom\opt\fftw-3.3.11-threads;C:\Users\Tom\opt\nvidia-mathdx-26.10.0-cuda13
```

Replace these paths with your installed locations and preserve any existing
prefixes. Restart Visual Studio after changing its inherited environment.
This is a package-discovery setting; runtime DLL discovery still uses `PATH`.
The project does not download or install dependencies.

Alternatively, set `CMAKE_PREFIX_PATH` as a CMake cache variable containing a
semicolon-separated list of prefixes. For precise package selection, set the
cache variables `Kokkos_DIR` and `KokkosFFT_DIR` to the directories containing
`KokkosConfig.cmake` and `KokkosFFTConfig.cmake`, respectively. If discovery fails,
locate those files within the installation. Headers and `.lib` files alone are
not sufficient for `find_package(... CONFIG REQUIRED)`.

### Visual Studio using CMake

1. Close any currently open solution using **File > Close Solution**.
2. Use **File > Open > Folder** to open the repository folder containing
   `CMakeLists.txt`.
3. Select an x64 Release CMake configuration and let configuration complete.
   Check **View > Output**, with **Show output from: CMake**, for configuration errors.
4. In Solution Explorer, right-click the folder and select
   **Switch to CMake Targets View**.
5. Right-click the `fourier_filter_cufftdx` target and select **Build**.

CMake compiles both `.cu` implementation files,
including the Kokkos device lambdas, using the selected CUDA compiler (Clang by default).
To enable benchmarks, set the CMake cache option `BUILD_BENCHMARK=ON` and
reconfigure. Keep `BUILD_KOKKOS_FILTER=ON` for the four-backend comparison.
The installed Kokkos build must be compatible with the selected toolchain;
the Windows configuration expects `Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=ON`
when building Kokkos itself.

### Windows command line

Open an **x64 Native Tools Command Prompt for Visual Studio** or an x64 Visual
Studio Developer PowerShell, then configure and build:

```powershell
cmake -S . -B build/cmake-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUFFTDX_ROOT="C:/Users/Tom/opt/nvidia-mathdx-26.10.0-cuda13"
cmake --build build/cmake-release --parallel 2
```

The DLL is written to `x64/Release/fourier_filter_cufftdx.dll`. Rebuilding replaces
the existing DLL for that configuration. Unload it from MATLAB before rebuilding.
CUDA runtime, cuFFT, FFTW, and any shared Kokkos dependency DLLs must be
discoverable by the Windows loader when running the code.

If CUDA is not discovered automatically, add
`-DCMAKE_CUDA_COMPILER="C:/path/to/CUDA/bin/nvcc.exe"` to the initial configure
command.

For a CUDA-only build without Kokkos or FFTW dependencies, add
`-DBUILD_KOKKOS_FILTER=OFF` to the configure command. Both cuFFT and cuFFTDx remain
available; the `bench_backends` target is omitted. Use
`-DBUILD_KOKKOS_FILTER=ON` to enable Kokkos CPU and GPU execution again.

### Linux: GCC or LLVM Clang

For GCC:

```bash
cmake -S . -B build/gcc -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUFFTDX_ROOT=/path/to/mathdx \
  -DCMAKE_PREFIX_PATH="/path/to/kokkos;/path/to/kokkos-fft;/path/to/fftw" \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_CUDA_COMPILER=nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=g++
cmake --build build/gcc --parallel 2
```

For LLVM Clang as NVCC's host compiler:

```bash
cmake -S . -B build/clang -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUFFTDX_ROOT=/path/to/mathdx \
  -DCMAKE_PREFIX_PATH="/path/to/kokkos;/path/to/kokkos-fft;/path/to/fftw" \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CUDA_COMPILER=nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=clang++
cmake --build build/clang --parallel 2
```

Use separate build directories when changing compilers. Absolute paths to
`g++` or `clang++` can be used to select a particular version. If needed, add
`-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc` to the initial configure command.

The shared library is written to
`<build-directory>/lib/Release/libfourier_filter_cufftdx.so`, for example
`build/gcc/lib/Release/libfourier_filter_cufftdx.so`. CUDA runtime and cuFFT
shared libraries must be discoverable by the dynamic loader; if they are not
configured system-wide, include their directory in `LD_LIBRARY_PATH` before
starting MATLAB or the benchmark. Linux support has not been build-tested here.

### Intermediate snapshots and MATLAB

`GET_INTERMED_MEMORY_REGIONS` is a CMake option, default **OFF**. Enable it
explicitly to capture intermediate buffers and export `get_memory_region`:

```powershell
cmake -S . -B out/build/clang-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DGET_INTERMED_MEMORY_REGIONS=ON
cmake --build out/build/clang-release --target fourier_filter_cufftdx --parallel 2
```

These commands assume dependency paths are already configured or discoverable.
The option is cached: pass `-DGET_INTERMED_MEMORY_REGIONS=OFF` and rebuild to
disable it again. When OFF, the preprocessor macro is omitted, not defined as
zero, because the source uses `#ifdef`. CMake consumers linking the library
target inherit the macro when ON; other C/C++ callers must define it themselves
to expose the optional header declaration.

cuFFT exposes regions 0–3 (windowed input, forward spectrum, weighted spectrum,
and imaginary residual). cuFFTDx exposes only region 3. Kokkos does not populate
these snapshots. MATLAB detects the optional export and checks only the regions
supported by each backend. With snapshots OFF, a missing `get_memory_region`
warning during `loadlibrary` is expected; final-output checks still run.

Use **Release with snapshots ON** for intermediate-buffer validation on the
current Windows Clang/CUDA toolchain. This does not enable dependency Debug
assertions. Use **Release with snapshots OFF** for performance comparisons,
since capturing snapshots adds allocations and transfers.
Benchmark builds require `GET_INTERMED_MEMORY_REGIONS=OFF`: CMake rejects
enabling snapshots together with `BUILD_BENCHMARK=ON`. This restriction covers
the shared library used by `bench_backends` as well as the standalone sweep.
Both benchmark sources also reject the macro if supplied through compiler flags.

### Debug builds

**Do not compile Debug on Windows with the current Clang 22/CUDA 13.5
toolchain.** Device assertions in CCCL/mdspan expand to host-only Windows
functions (`_CrtDbgReport` / `_wassert`) and fail compilation. See
[NVIDIA CCCL issue #4702](https://github.com/NVIDIA/cccl/issues/4702) for a related
Windows device-assertion failure. Although that issue is closed, the current
toolchain still exhibits the errors described here. Use
`-DCMAKE_BUILD_TYPE=Release -DGET_INTERMED_MEMORY_REGIONS=ON` for intermediate
snapshot checks instead.

On toolchains that support Debug, use a separate build directory and replace
`-DCMAKE_BUILD_TYPE=Release` with `-DCMAKE_BUILD_TYPE=Debug` in the corresponding
configure command. For example, use `build/gcc-debug` on Linux. Snapshot collection still requires
`-DGET_INTERMED_MEMORY_REGIONS=ON`; Debug alone does not enable it. CMake adds
`-G` for NVCC Debug builds only. The snapshot option does not fix the Windows
Debug toolchain limitation.

Set `config` in `matlab_test.m` to `'Release'` or `'Debug'`. The script loads:

- Windows: `x64/<config>/fourier_filter_cufftdx.dll`.
- Linux: a matching `libfourier_filter_cufftdx.so` under `build/**/lib/<config>`.

If multiple Linux builds exist, or your build directory is outside the repository,
select the desired build directory explicitly before running the script:

```matlab
setenv('MATLAB_TEST_BUILD_DIR', '/absolute/path/to/build/gcc');
matlab_test
```

This variable specifies the CMake build directory, not the library file. Clear it
with `setenv('MATLAB_TEST_BUILD_DIR', '')` to resume automatic discovery.
The script checks cuFFT, cuFFTDx, Kokkos CPU, and Kokkos GPU against MATLAB FFT
for both precisions, three window settings, and two reconstruction planes
(48 cases). It reports compute and complete-call timings and saves results under
`test_results/<config>/all_backends`. Keep `BUILD_KOKKOS_FILTER=ON` for this script.

### Four-backend benchmark

From the repository root in an **x64 Visual Studio Developer PowerShell**, use
the working Clang/Ninja directory with dependency paths already configured:

```powershell
cmake -S . -B out/build/clang-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARK=ON -DBUILD_KOKKOS_FILTER=ON -DGET_INTERMED_MEMORY_REGIONS=OFF
cmake --build out/build/clang-release --target bench_backends --parallel 10
.\out\build\clang-release\bin\Release\bench_backends.exe 32003 9
```

Confirm configuration reports CUDA compiler `(Clang)`. Existing Visual Studio/
NVCC build directories retain their compiler and generator settings; the Clang
default does not override them. The current Windows NVCC build reproduces the
KokkosFFT enum-conversion error. Use the Clang directory above instead.

The arguments are batch count (default 32003) and measured samples per backend
(default 9). `bench_backends` executes cuFFT, cuFFTDx, Kokkos CPU, and Kokkos GPU
for both float and double using identical inputs and filter settings. Three
warmups precede timing each backend. Output includes:

- Median complete-call time, including transfers and host overhead.
- Median internal compute time, excluding transfers and initial plan creation.
- Complete-call throughput in million FFTs per second.
- Maximum absolute error against cuFFT, checked outside the timed region.

The compute timers differ: native CUDA paths use CUDA events, whereas Kokkos
uses a fenced host timer. No CUDA graphs are used for these synchronizing public
API calls. Every warmup and measured output is checked for finite values and
absolute error at most `2e-5` for float or `2e-12` for double. cuFFT is a comparison
reference, not an independent mathematical verification. Failures return exit
code 2. Use Release for performance measurements.

On Windows, CMake copies the project DLL beside `bench_backends.exe`; its external
DLL dependencies must still be discoverable. In Visual Studio, build the same
target and find it under `<CMake-build-directory>/bin/Release`. On Linux, use the
corresponding build directory and run `bin/Release/bench_backends` without `.exe`.
See [bench/README.md](bench/README.md) for additional details.

### cuFFTDx configuration sweep

Enable the benchmark in an already configured Release build directory.
On Windows:

```powershell
cmake -S . -B build/cmake-release -DBUILD_BENCHMARK=ON -DGET_INTERMED_MEMORY_REGIONS=OFF
cmake --build build/cmake-release --target bench --parallel 2
.\build\cmake-release\bin\Release\bench.exe 32003
```

On Linux, for the GCC build above:

```bash
cmake -S . -B build/gcc -DBUILD_BENCHMARK=ON -DGET_INTERMED_MEMORY_REGIONS=OFF
cmake --build build/gcc --target bench --parallel 2
./build/gcc/bin/Release/bench 32003
```

Replace `build/gcc` with `build/clang` to use the Clang-hosted build. The optional
executable argument is the batch count (default: 32003). The benchmark includes
the root implementation directly; no duplicate source copies, MATLAB, or prebuilt
project shared library are required. Its aligned table and final best-settings
summaries report cuFFTDx timings, with cuFFT providing the correctness reference.
