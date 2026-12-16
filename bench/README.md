# cuFFTDx configuration benchmark

Benchmarking utility for determining optimal parameters for the desired FFT size.

- `bench.cu`: correctness checks and performance benchmarking.
- `build.cmd`: optimized Windows x64 build; no MATLAB or project DLL required.

The copied implementation does not automatically follow edits to the root project
files. Refresh these two copies when benchmarking a newer implementation.

## Requirements

Windows, Visual Studio C++ x64 tools, CUDA Toolkit with `sm_120` support, and
NVIDIA MathDx/cuFFTDx headers. This snapshot targets the RTX 5090 (SM 120).
The setup used CUDA 13.5 and MathDx 26.10.0 for CUDA 13. Third-party SDKs are not bundled.

## Build and run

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
The FFT length is 32. Output goes to stdout in CSV format; no result files are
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
benchmark mechanism; the production API does not use them. Do not define `_DEBUG`
for this benchmark: it intentionally passes no imaginary-output buffer.
