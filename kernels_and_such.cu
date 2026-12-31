/* DOCUMENTATION
# cuFFT(Dx) Fourier Filter with Single-Point Reconstruction

## Overview
A GPU-accelerated Fourier filtering library specialized for applications in which the filtered signal is needed at only a single
point within each transform domain. Originally developed for magnetic field-aligned Fourier filtering, as employed in the
XGC gyrokinetic particle-in-cell code, the implementation is geometry-independent and makes no explicit assumptions about
magnetic fields, magnetic resonance, or safety factors.

Unlike conventional Fourier filtering, single-point reconstruction does not require a complete inverse FFT. The Fourier filter,
inverse transform phase factor, and normalization are consolidated into a single set of precomputed coefficients. Reconstruction
then reduces to a weighted summation of the Fourier spectrum, replacing the inverse FFT butterfly operations with a parallel
reduction.


## Implementation
Two CUDA implementations are provided:

- **cuFFT:** A conventional batched FFT implementation with separate kernels for windowing, spectral filtering, and reconstruction.
- **cuFFTDx:** A fused implementation performing windowing, forward transformation, spectral filtering, and reconstruction within
a single GPU kernel, eliminating intermediate global-memory transfers between these stages.

The library employs modern C++ features, including templates, concepts, RAII, and compile-time specialization, to support multiple
floating-point precisions, minimize runtime branch divergence, and facilitate compiler optimization.  CUDA streams and events are
used for coarse-grained performance profiling.

## Data Layout
Input data must be contiguous in memory along the Fourier transform direction. All remaining dimensions are flattened into a batch
of independent one-dimensional transforms. No explicit mesh geometry or toroidal-plane count is assumed.

Optional periodic Hann windowing is controlled by the Boolean array `do_window`, containing `n_mesh` elements. Windowing flags
repeat across successive groups of `n_mesh` transforms.

For general-purpose applications requiring independent windowing control for every transform, simply set `n_mesh = n_batch` and
provide one Boolean flag per transform.

The output consists of one reconstructed value per transform - i.e. the number of data points in out arrays is 1/fft_size times
the number of data points in the in array.


## API
Both single- and double-precision interfaces are exposed through a C-compatible shared-library API.

| Function               | Description
|========================|======================================================
| `execute_filter_FLT()` | Execute the filter using single-precision arithmetic.
| `execute_filter_DBL()` | Execute the filter using double-precision arithmetic.
| `get_elapsed_time()`   | Return the most recent GPU computation time in milliseconds, excluding host-device transfers and
						   initialization.
| `cleanup()`            | Release allocated GPU memory, FFT plans, streams, and events. Note, RAII handles this automatically
						   on library unload, but a user-called option is provided to allow the user to explicitly free GPU
						   resources while allowing the library to remain loaded.

FFT plans, device allocations, and precomputed coefficients are retained between compatible executions and automatically
reinitialized when configuration parameters change.

A MATLAB example and testing script are included, demonstrating shared-library access, numerical verification, and performance
benchmarking.


## Build Requirements
- NVIDIA CUDA Toolkit 13.x (development environment).
- C++20 or newer, required for C++ concepts.
- NVIDIA cuFFT.
- NVIDIA MathDx/cuFFTDx and its dependencies for the optional fused implementation.
- A CUDA-capable GPU compatible with the selected FFT configuration.

Although cuFFTDx itself requires only C++17, this project requires C++20.

The project can be built using NVIDIA NVCC with Visual Studio/MSVC. Note that MSVC is not officially supported by current cuFFTDx
releases.

To build without cuFFTDx, undefine the `USE_DX` preprocessor macro. The conventional cuFFT implementation remains available
without MathDx dependencies.


Tom Gade, University of Minnesota, 14 December 2026 (initial commit)
*/


// CUDA API includes
#include <cuda_runtime.h>
#include <device_launch_parameters.h>  // note that this is mostly for VS variable deduction - nvcc includes this by default

// For cuFFT(Dx)
#define USE_DX  // quick switch to turn off Dx if it gives trouble under MSVC
#include <cufft.h>
#include <cuComplex.h>
#ifdef USE_DX
#include <cufftdx.hpp>
#endif

// STL Includes
#include <cstring>
#include <bit>
#include <vector>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "shared_state.hpp"

// Simplifications
using std::vector;
using std::cout;


//
// Boiler plate setup
//

template<fp_precision T>
constexpr cufftType cufft_type{ std::is_same_v<T, float> ? CUFFT_R2C : CUFFT_D2Z };

template<typename C>
concept cplx_precision = std::is_same_v<C, float2> || std::is_same_v<C, double2>;

template<fp_precision T>  // Define complex type associated with FP precision
using cplx_t = std::conditional_t<std::is_same_v<T, float>, float2, double2>;

// Global variables and constexprs
constexpr unsigned block_size{ std::clamp(fft_size, 32u, 1024u) };
constexpr unsigned fft_per_blk{ block_size / fft_size };
constexpr unsigned shuffle_size{ std::min(std::bit_ceil(fft_size), 32u) };
constexpr unsigned n_warp_sums{ (block_size + 31) / 32 };  // guaranteed to be less than/equal to 32 because fft < block
constexpr unsigned reduction_sz{ std::bit_ceil(n_warp_sums) };

template<fp_precision T> __constant__ T         window_d[fft_size]; // window, optionally applied, to enforce periodicity
template<fp_precision T> __constant__ cplx_t<T> filter_d[fft_size]; // filter, normalization value, and exponential taking mode \tilde{m} to real space

float last_time_ms{};

// Other includes
#include "FFT_Settings.cuh"  // includes shared_state.hpp as well

#ifdef USE_DX
// Tuned on RTX 5090 for batches of ~32,000 32-point transforms (normal/full layout).
template<fp_precision T, unsigned EPT = (std::is_same_v<T, float> ? 8 : 32),
	                     unsigned FPB = (std::is_same_v<T, float> ? 16 : 32)>
using fft_dx = decltype(          // cuFFTDx type analogous to plans used by host-launched cuFFT
	cufftdx::Size<fft_size>() + 
	cufftdx::Precision<T>() + 
	cufftdx::Type<cufftdx::fft_type::r2c>() + 
	cufftdx::Direction<cufftdx::fft_direction::forward>() + 
	cufftdx::ElementsPerThread<EPT>() + // Supported block FFTs require at least two elements/thread.
	cufftdx::FFTsPerBlock<FPB>() +
	cufftdx::RealFFTOptions<
		cufftdx::complex_layout::full,
		cufftdx::real_mode::normal>() +
	cufftdx::SM<1200>() + 
	cufftdx::Block());
#endif

// Project Includes
std::unique_ptr<FFT_Settings> settings{ nullptr };

#ifdef GET_INTERMED_MEMORY_REGIONS
template<fp_precision T>
vector<T> step0{};

template<cplx_precision C>
vector<C> step1{};

template<cplx_precision C>
vector<C> step2{};

template<fp_precision T>
vector<T> step3{};
#endif



//
// CUDA Kernels and Device Functions
// 

// *, +, *=, += operator definitions for complex types
template<cplx_precision C>
__host__ __device__ __forceinline__ C operator*(const C& a, const C& b)
{
	return { a.x * b.x - a.y * b.y,
		     a.x * b.y + a.y * b.x };
}

template<cplx_precision C>
__host__ __device__ __forceinline__ C operator+(const C& a, const C& b)
{
	return { a.x + b.x,
			 a.y + b.y };
}

template<cplx_precision C>
__host__ __device__ __forceinline__ C& operator*=(C& a, const C& b)
{
	a = a * b;
	return a;
}

template<cplx_precision C>
__host__ __device__ __forceinline__ C& operator+=(C& a, const C& b)
{
	a.x += b.x;
	a.y += b.y;
	return a;
}

// template<fp_precision T, bool is_window> __device__ __forceinline__ void apply_window_filter_d
//     Simple, inlined device function for multiplying window / filter function.  is_window = true
//         evaluates type of data to float or double (T), whereas is_window = false evaluates to cplx_t<T>
// 
//     Inputs:
//         data    : the data that the operation is being applied to
//         i_local : local data index (element of the fft_size-element FFT - used to index window/filter arrays)
template<fp_precision T, bool is_window>
__device__ __forceinline__ void apply_window_filter_d(std::conditional_t<is_window, T&, cplx_t<T>&> data, unsigned i_local)
{
	if constexpr (is_window)
		data *= window_d<T>[i_local];  // window is a real function applied to real data (pre FFT)
	else
		data *= filter_d<T>[i_local];  // filter is a cplx function applied to cplx data (after FFT)
}

template<fp_precision T, bool is_window>
__global__ void apply_window_filter(std::conditional_t<is_window, T*, cplx_t<T>*> data, unsigned n_batch, 
	                                const bool* do_window=nullptr, unsigned n_mesh=0)
{
	unsigned i_thd{ blockDim.x * blockIdx.x + threadIdx.x };
	constexpr unsigned stride{ is_window ? fft_size : fft_out_size };
	unsigned i_local{ i_thd % stride };

	if (i_thd >= size_t(n_batch) * stride)
		return;

	std::conditional_t<is_window, T, cplx_t<T>> d{ data[i_thd] };
	if constexpr (is_window)
	{
		unsigned i_mesh{ (i_thd / fft_size) % n_mesh };
		if (do_window[i_mesh])
			apply_window_filter_d<T, is_window>(d, i_local);
	}
	else
		apply_window_filter_d<T, is_window>(d, i_local);

	data[i_thd] = d;
}

//
// To Do: documentation
//
template<fp_precision T>
__device__ __forceinline__ cplx_t<T> warp_reduce_sum(cplx_t<T> value)
{
	#pragma unroll
	for (unsigned delta = shuffle_size/2; delta > 0; delta >>= 1)
	{
		value.x += __shfl_down_sync(0xffffffffu, value.x, delta, shuffle_size);
		value.y += __shfl_down_sync(0xffffffffu, value.y, delta, shuffle_size);
	}

	return value;
}

// template<fp_precision T> __device__ void reduce_fourier_coeffs_d
//     Reduce fft_size elements of each batched FFT.  Allows consolidation of each mode's contribution
//         to the single toroidal angle we're evaluating at (see documentation at top for algo), yielding
//         the filtered real space value at the plane's toroidal angle.
template<fp_precision T>
__device__ __forceinline__ void reduce_fourier_coeffs_d(cplx_t<T>& data)
{
	static_assert(fft_size <= block_size);  // ffts larger than max block size not supported

	data = warp_reduce_sum<T>(data);   // warp size - maximum allowed for shuffle intrinsics

	if constexpr (fft_size > 32)      // block and potentially device size - uses shared if block size, global if device size
	{	
		__shared__ cplx_t<T> sums[n_warp_sums];
		unsigned warp{ threadIdx.x / 32 };
		unsigned lane{ threadIdx.x % 32 };

		if (lane == 0)     // warp-local index (lane) 0
			sums[warp] = data;
		__syncthreads();

		if (warp == 0)     // since fft fits within one block, warp 0 is guaranteed to be able to reduce all values
		{
			data = (lane < n_warp_sums) ? sums[lane] : cplx_t<T>{ 0.0, 0.0 };  // pad data to allow one final shuffle reduce

			#pragma unroll
			for (unsigned delta = reduction_sz/2; delta > 0; delta >>= 1)
			{
				data.x += __shfl_down_sync(0xffffffffu, data.x, delta);
				data.y += __shfl_down_sync(0xffffffffu, data.y, delta);
			}
		}
	}
}

template<fp_precision T>
__global__ void reduce_fourier_coeffs(cplx_t<T>* data, T* dataout, T* dataout_imag, unsigned n_batch)
{
	const unsigned i_thd{ blockDim.x * blockIdx.x + threadIdx.x };
	const unsigned i_fft{ i_thd / fft_size };
	const unsigned i_local{ i_thd % fft_size };

	cplx_t<T> d{};
	if (i_fft < n_batch && i_local < fft_out_size)
	{
		d = data[size_t(i_fft) * fft_out_size + i_local];

		if (i_local != 0 && !(fft_size % 2 == 0 && i_local == fft_size / 2))
		{
			d.x *= T{2};
			d.y = T{0};
		}
	}

	reduce_fourier_coeffs_d<T>(d);
	
	if (i_local == 0 && i_fft < n_batch)
	{
		dataout[i_fft] = d.x;
		#ifdef GET_INTERMED_MEMORY_REGIONS
		dataout_imag[i_fft] = d.y;
		#endif
	}
}


#ifdef USE_DX
// apply fourier filter for the case of cuFFTDx - filter coeffs contain normalization
// the param "imag_out" is for use during debug runs to check imaginary remainder - is a nullptr otherwise
template<fp_precision T, class FFT = fft_dx<T>>
__global__ void fourier_filter_dx(const T* real_in, const bool* do_window, T* real_out, T* imag_out,
                                  unsigned n_batch, unsigned n_mesh)
{
    static_assert(FFT::block_dim.z == 1 && !FFT::requires_workspace);
    static_assert(FFT::stride == FFT::block_dim.x);
    static_assert(FFT::stride <= 32 && (FFT::stride & (FFT::stride - 1)) == 0);

	const unsigned i_fft{ blockIdx.x * FFT::ffts_per_block + threadIdx.y };
    typename FFT::value_type val[FFT::storage_size]{};

	// to start with, data is real - reinterpret to real type for load from global
    auto* real_p = reinterpret_cast<T*>(val);

	// mask threads so only valid memory regions get threads assigned
    const bool valid = i_fft < n_batch;
    const bool window = valid && do_window[i_fft % n_mesh];

    #pragma unroll
    for (unsigned i = 0; i < FFT::input_ept; i++)
	{
        unsigned j = threadIdx.x + i * FFT::stride;
        if (valid && j < fft_size)
		{
			real_p[i] = real_in[i_fft * fft_size + j];
            if (window)
				real_p[i] *= window_d<T>[j];
        }
    }

    extern __shared__ __align__(16) unsigned char smem[];
    FFT().execute(val, smem); // All threads participate

    cplx_t<T> sum{};
    #pragma unroll
    for (unsigned i = 0; i < FFT::output_ept; i++)
	{
        unsigned j = threadIdx.x + i * FFT::stride;
        if (j < fft_size)
		{
            const cplx_t<T> v{val[i].x, val[i].y};
            sum += v * filter_d<T>[j];
        }
    }

    // Each x-row is a separate FFT. Never shuffle across rows/batches.
    const unsigned mask = __activemask();
    #pragma unroll
    for (unsigned delta = FFT::stride / 2; delta > 0; delta >>= 1)
	{
        sum.x += __shfl_down_sync(mask, sum.x, delta, FFT::stride);
        sum.y += __shfl_down_sync(mask, sum.y, delta, FFT::stride);
    }

    if (threadIdx.x == 0 && valid)
	{
        real_out[i_fft] = sum.x;
        
		#ifdef GET_INTERMED_MEMORY_REGIONS
        imag_out[i_fft] = sum.y;
        #endif
    }
}
#endif



//
// Host functions
//

//template<fp_precision T>
//__global__ void fourier_filter_dx(const T* real_in, const bool* do_window, T* real_out, T* real_out_imag,
//	unsigned n_batch, unsigned n_mesh, unsigned mres_q, unsigned dm)

template<typename T>
void execute_filter(T* datain, T* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
	unsigned mres, T dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool use_dx)
{
	if (n_fft != fft_size)
		throw std::invalid_argument("Unsupported FFT size");

	// Initialize cuFFT plan, memory
	if (!settings || !settings->is_same(n_batch, mres, dm, n_mesh, n_plane, smooth_filt, cufft_type<T>))
	{
		settings.reset();
		settings = std::make_unique<FFT_Settings_T<T>>(n_batch, mres, dm, n_mesh, n_plane, smooth_filt);
	}

	auto* setT = static_cast<FFT_Settings_T<T>*>(settings.get());

	check_cuda_api(cudaMemcpyAsync(setT->data_in_d, datain, sizeof(T) * fft_size * n_batch,
		                           cudaMemcpyHostToDevice, setT->stream), "Cuda Memcpy to device failed");
	check_cuda_api(cudaMemcpyAsync(setT->do_window_d, do_window, sizeof(bool) * n_mesh,
		                           cudaMemcpyHostToDevice, setT->stream), "Cuda Memcpy to device failed");
	
	const unsigned n_blocks{ (n_batch + fft_per_blk - 1) / fft_per_blk };
	const dim3 grid{ n_blocks, 1, 1 };

	last_time_ms = 0.0f;
	check_cuda_api(cudaEventRecord(setT->start, setT->stream), "Start event record failed");
	
	#ifndef USE_DX
	if (use_dx)
		cout << "Not compiled with cuFFTDx.  Using cuFFT instead\n";
	use_dx = false;
	#endif

	if (use_dx)
	{
		#ifdef USE_DX
		nvtxRangePushA("cuFFTDx-Based Fused Filter");
		const unsigned dx_blocks = (n_batch + fft_dx<T>::ffts_per_block - 1) / fft_dx<T>::ffts_per_block;
		fourier_filter_dx<T><<< dx_blocks, fft_dx<T>::block_dim, fft_dx<T>::shared_memory_size, setT->stream >>>
			(setT->data_in_d, setT->do_window_d, setT->data_out_d, setT->data_out_imag_d, n_batch, n_mesh);
		check_cuda_api(cudaGetLastError(), "cuFFTDx Fourier filter kernel failed");
		nvtxRangePop(); // End cuFFTDx-Based Fused Filter

		// intermediate memory regions output - for debugging and accuracy checking purposes
		#ifdef GET_INTERMED_MEMORY_REGIONS
		step0<T>.clear();
		step1<cplx_t<T>>.clear();
		step2<cplx_t<T>>.clear();

		using FFT = fft_dx<T>;

		static bool printed = false;
		if (!printed)
			cout
			<< "Elements per thread: " << FFT::elements_per_thread << '\n'
			<< "Input EPT:           " << FFT::input_ept << '\n'
			<< "Output EPT:          " << FFT::output_ept << '\n'
			<< "Storage size:        " << FFT::storage_size << '\n'
			<< "Stride:              " << FFT::stride << '\n'
			<< "Block dim x:         " << FFT::block_dim.x << '\n'
			<< "Block dim y:         " << FFT::block_dim.y << '\n';
		printed = true;
		#endif // GET_INTERMED_MEMORY_REGIONS

		#endif // end ifdef USE_DX
	}
	else
	{
		const dim3 block{ fft_size * fft_per_blk, 1, 1 };
		const size_t filter_grid{ (size_t(n_batch) * fft_out_size + block.x - 1) / block.x };

		nvtxRangePushA("cuFFT-Based Filter");

		nvtxRangePushA("Apply Window");
		apply_window_filter<T, true><<< grid, block, 0, setT->stream >>>
			(setT->data_in_d, n_batch, setT->do_window_d, n_mesh);
		check_cuda_api(cudaGetLastError(), "Window apply kernel failed");
		nvtxRangePop();  // End Apply Window

		#ifdef GET_INTERMED_MEMORY_REGIONS
		nvtxRangePushA("Debug Memcpy Async (Post-Window)");
		step0<T>.resize(size_t(fft_size) * n_batch);
		check_cuda_api(cudaMemcpyAsync(step0<T>.data(), setT->data_in_d, sizeof(T) * fft_size * n_batch, cudaMemcpyDeviceToHost, setT->stream), "Debug snapshot copy failed");
		nvtxRangePop(); // End Debug Memcpy Async (Post-Window)
		#endif

		nvtxRangePushA("Execute FFT Real to Complex");
		cufftResult status;
		if constexpr (std::is_same_v<T, float>)
			status = cufftExecR2C(setT->plan_m, setT->data_in_d, setT->data_fft_d);
		else
			status = cufftExecD2Z(setT->plan_m, setT->data_in_d, setT->data_fft_d);
		check_cufft_api(status, "cuFFT execution failed");
		nvtxRangePop(); // End Execute FFT Real to Complex


		#ifdef GET_INTERMED_MEMORY_REGIONS
		nvtxRangePushA("Debug Memcpy Async (Post-FFT)");
		step1<cplx_t<T>>.resize(size_t(fft_out_size) * n_batch);
		check_cuda_api(cudaMemcpyAsync(step1<cplx_t<T>>.data(), setT->data_fft_d, sizeof(cplx_t<T>) * fft_out_size * n_batch, cudaMemcpyDeviceToHost, setT->stream), "Debug snapshot copy failed");
		nvtxRangePop(); // End Debug Memcpy Async (Post-FFT)
		#endif

		nvtxRangePushA("Apply Fourier Filter, Normalization, Local Inverse Reconstruction");
		apply_window_filter<T, false><<< filter_grid, block, 0, setT->stream >>>(setT->data_fft_d, n_batch);
		check_cuda_api(cudaGetLastError(), "Filter apply kernel failed");
		nvtxRangePop(); // End Apply Fourier Filter, Normalization, Local Inverse Reconstruction

		#ifdef GET_INTERMED_MEMORY_REGIONS
		nvtxRangePushA("Debug Memcpy Async (Post-Filter)");
		step2<cplx_t<T>>.resize(size_t(fft_out_size) * n_batch);
		check_cuda_api(cudaMemcpyAsync(step2<cplx_t<T>>.data(), setT->data_fft_d, sizeof(cplx_t<T>) * fft_out_size * n_batch, cudaMemcpyDeviceToHost, setT->stream), "Debug snapshot copy failed");
		nvtxRangePop(); //Debug Memcpy Async (Post-Filter)
		#endif

		nvtxRangePushA("Apply Reduction Sum");
		reduce_fourier_coeffs<T><<< grid, block, 0, setT->stream >>>
			(setT->data_fft_d, setT->data_out_d, setT->data_out_imag_d, n_batch);
		check_cuda_api(cudaGetLastError(), "Reduction kernel failed");
		nvtxRangePop(); // End Apply Reduction Sum

		nvtxRangePop(); // End cuFFT-Based Filtering
	}
	check_cuda_api(cudaEventRecord(setT->stop, setT->stream), "Stop event record failed");
	check_cuda_api(cudaStreamSynchronize(setT->stream), "Stream synchronize failed");

	cudaEventElapsedTime(&last_time_ms, setT->start, setT->stop);  // get time of last execution

	check_cuda_api(cudaMemcpy(dataout, setT->data_out_d, sizeof(T) * n_batch, cudaMemcpyDeviceToHost),
		"Cuda Memcpy to host failed");
	
	#ifdef GET_INTERMED_MEMORY_REGIONS
	nvtxRangePushA("Debug Memcpy Async (Imaginary Residual)");
	step3<T>.resize(n_batch);
	check_cuda_api(cudaMemcpy(step3<T>.data(), setT->data_out_imag_d, sizeof(T) * n_batch, cudaMemcpyDeviceToHost),
		"Cuda Memcpy to host failed");
	nvtxRangePop(); // End Debug Memcpy Async (Imaginary Residual)
	#endif
}

template<fp_precision T>
FFT_Buffers<T> initialize_fft_settings(unsigned n_batch, unsigned mres, T dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt)
{
	bool reinit{ false };
	if (!settings || !settings->is_same(n_batch, mres, dm, n_mesh, n_plane, smooth_filt, cufft_type<T>))
	{
		settings.reset();
		settings = std::make_unique<FFT_Settings_T<T>>(n_batch, mres, dm, n_mesh, n_plane, smooth_filt);
		reinit = true;
	}

	// pointer-to-const
	const auto* s = static_cast<FFT_Settings_T<T>*>(settings.get());

	return { s->data_in_d, s->data_out_d, s->data_out_imag_d, reinterpret_cast<std::complex<T>*>(s->data_fft_d),
		     s->do_window_d, &s->window_h, &s->filter_h, reinit };
}

// explicit template instantiations used in kokkos_fft_cpu_and_gpu.cpp
template FFT_Buffers<float> initialize_fft_settings<float>(unsigned, unsigned, float, unsigned, unsigned, bool);
template FFT_Buffers<double> initialize_fft_settings<double>(unsigned, unsigned, double, unsigned, unsigned, bool);


//
// External interface (C-style)
//
extern "C"
{
	__declspec(dllexport)
	void execute_filter_DBL(double* datain, double* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, double dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool use_dx)
	{
		execute_filter<double>(datain, dataout, do_window, n_fft, n_batch, mres, dm, n_mesh, n_plane, smooth_filt, use_dx);
	}

	__declspec(dllexport)
	void execute_filter_FLT(float* datain, float* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, float dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool use_dx)
	{
		execute_filter<float>(datain, dataout, do_window, n_fft, n_batch, mres, dm, n_mesh, n_plane, smooth_filt, use_dx);
	}

	__declspec(dllexport)
	void cleanup()
	{
		settings.reset();  // RAII handles all cleanup
	}

	__declspec(dllexport)
	float get_elapsed_time()
	{
		return last_time_ms;
	}

	__declspec(dllexport)
	void* get_settings_pointer()
	{
		return settings.get();
	}

	// Mostly for debug use
	// rgn:
	//     - 0: post-windowing, cuFFT (not Dx)
	//     - 1: post-transform, cuFFT (not Dx)
	//     - 2: post-filter/norm/exp, cuFFT (not Dx)
	//     - 3: imaginary values, post ops, cuFFT (plus Dx)
	#ifdef GET_INTERMED_MEMORY_REGIONS
	__declspec(dllexport)
	void get_memory_region(void* arrout, unsigned n_bytes, unsigned rgn, bool dbl)
	{
		try
		{
			auto check_sz = [arrout](size_t expect, size_t truth)
			{
				if (expect != truth || !arrout || truth == 0)
					throw std::runtime_error("");
			};  // check for size expected by caller, throw if fail

			auto copy_mem = [&]<fp_precision T>()
			{
				switch (rgn)
				{
					case 0:
						check_sz(size_t(n_bytes), sizeof(T) * step0<T>.size());
						std::memcpy(arrout, step0<T>.data(), n_bytes);
						break;
					case 1:
						check_sz(size_t(n_bytes), sizeof(cplx_t<T>) * step1<cplx_t<T>>.size());
						std::memcpy(arrout, step1<cplx_t<T>>.data(), n_bytes);
						break;
					case 2:
						check_sz(size_t(n_bytes), sizeof(cplx_t<T>) * step2<cplx_t<T>>.size());
						std::memcpy(arrout, step2<cplx_t<T>>.data(), n_bytes);
						break;
					case 3:
						check_sz(size_t(n_bytes), sizeof(T) * step3<T>.size());
						std::memcpy(arrout, step3<T>.data(), n_bytes);
						break;
					default:
						throw std::runtime_error("");
				}
			};

			if (!dbl) // get float arrays
			{
				copy_mem.operator()<float>();
			}
			else      // get double arrays
			{
				copy_mem.operator()<double>();
			}
		}
		catch (...)
		{
			cout << "Caller expects wrong size (0: FP, 1: FP2, 2: FP2, 3: FP), or has specifed invalid memory region (valid: 0-3).  No changes to memory made.";
		}
	}
	#endif
}
