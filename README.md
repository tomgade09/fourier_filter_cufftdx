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
| `get_elapsed_time()` | Return the most recent GPU computation time in milliseconds, excluding host-device transfers and initialization. |
| `cleanup()` | Release allocated GPU memory, FFT plans, streams, and events. Note, RAII handles this automatically on library unload, but a user-called option is provided to allow the user to explicitly free GPU resources while allowing the library to remain loaded. |

FFT plans, device allocations, and precomputed coefficients are retained between compatible executions and automatically reinitialized when configuration parameters change.

A MATLAB example and testing script are included, demonstrating shared-library access, numerical verification, and performance benchmarking.

## Build Requirements

- NVIDIA CUDA Toolkit 13.x (development environment).
- C++20 or newer, required for C++ concepts.
- NVIDIA cuFFT.
- NVIDIA MathDx/cuFFTDx and its dependencies for the optional fused implementation.
- A CUDA-capable GPU compatible with the selected FFT configuration.

Although cuFFTDx itself requires only C++17, this project requires C++20.

The project can be built using NVIDIA NVCC with Visual Studio/MSVC. Note that MSVC is not officially supported by current cuFFTDx releases.

To build without cuFFTDx, undefine the `USE_DX` preprocessor macro. The conventional cuFFT implementation remains available without MathDx dependencies.