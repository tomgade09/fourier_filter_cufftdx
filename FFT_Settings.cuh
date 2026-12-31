#pragma once

#include <cuda_runtime.h>
#include <cufft.h>
#include <nvtx3/nvToolsExt.h>
#include <cmath>
#include <numbers>
#include <string>
#include <stdexcept>

#include "shared_state.hpp"

//
// Error checking of CUDA API calls
//
__forceinline__ void check_cuda_api(cudaError_t err, const char* msg)
{
	if (err != cudaSuccess)
		throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

__forceinline__ void check_cufft_api(cufftResult status, const char* msg)
{
	if (status != CUFFT_SUCCESS)
		throw std::runtime_error(std::string(msg) + ": " + std::to_string(status));
}


//
// struct FFT_Settings
//
struct FFT_Settings
{
	virtual ~FFT_Settings() = default;
	virtual bool is_same(unsigned n_batch, unsigned mres, double dm, unsigned n_mesh,
		                 unsigned n_plane, bool smooth_filt, cufftType type) const = 0;
};

template<fp_precision T>
struct FFT_Settings_T : public FFT_Settings
{
	cufftHandle plan_m{};
	T* data_in_d{};
	T* data_out_d{};
	T* data_out_imag_d{};
	cplx_t<T>* data_fft_d{};

	bool* do_window_d{};
	unsigned n_batch_m{};
	unsigned mres_m{};
	T dm_m{};
	unsigned n_mesh_m{};
	unsigned n_plane_m{};
	bool smooth_filt_m{};

	cufftType type_m{};

	cudaStream_t stream{};
	cudaEvent_t start{}, stop{};

	array<T, fft_size> window_h{};
	array<std::complex<T>, fft_size> filter_h{};

	explicit FFT_Settings_T(unsigned n_batch, unsigned mres, T dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt=true) :
		n_batch_m{ n_batch }, mres_m{ mres }, dm_m{ dm }, n_mesh_m{ n_mesh }, n_plane_m{ n_plane }, smooth_filt_m{ smooth_filt }
	{
		try
		{
			type_m = cufft_type<T>;
			cufftResult status{ cufftPlan1d(&plan_m, fft_size, type_m, n_batch) };
			check_cufft_api(status, "cuFFT planning failed");

			check_cuda_api(cudaMalloc((void**) &data_in_d, size_t(n_batch) * fft_size * sizeof(T)),
				"cudaMalloc (data_in_d) failed");
			check_cuda_api(cudaMalloc((void**) &data_out_d, size_t(n_batch) * sizeof(T)),
				"cudaMalloc (data_out_d) failed");
			check_cuda_api(cudaMalloc((void**) &data_fft_d, size_t(n_batch) * (fft_size/2+1) * sizeof(cplx_t<T>)),
				"cudaMalloc (data_fft_d) failed");
			check_cuda_api(cudaMalloc((void**) &do_window_d, size_t(n_mesh) * sizeof(bool)),
				"cudaMalloc (do_window_d) failed");

			#ifdef GET_INTERMED_MEMORY_REGIONS
			check_cuda_api(cudaMalloc((void**) &data_out_imag_d, size_t(n_batch) * sizeof(T)),
				"cudaMalloc (data_out_imag_d) failed");
			#else
			data_out_imag_d = nullptr; // unused unless GET_INTERMED_MEMORY_REGIONS is defined
			#endif

			check_cuda_api(cudaStreamCreate(&stream), "Cuda stream create failed");
			check_cuda_api(cudaEventCreate(&start), "Cuda event create (start) failed");
			check_cuda_api(cudaEventCreate(&stop), "Cuda event create (stop) failed");

			check_cufft_api(cufftSetStream(plan_m, stream), "cuFFT stream association failed");

			initialize_window();
			initialize_filter(mres, dm, n_plane, smooth_filt);
		}
		catch (...)
		{
			cleanup();
			throw;
		}
	}

	~FFT_Settings_T() override
	{
		cleanup();
	}

	FFT_Settings_T() = delete;
	FFT_Settings_T(const FFT_Settings_T&) = delete;     // prevent ownership issues from copy construction/assignment
	FFT_Settings_T& operator=(const FFT_Settings_T&) = delete;

	bool is_same(unsigned n_batch, unsigned mres, double dm, unsigned n_mesh,
		         unsigned n_plane, bool smooth_filt, cufftType type) const override
	{
		return n_batch == n_batch_m &&
			   mres == mres_m &&
			   T(dm) == dm_m &&
			   n_plane == n_plane_m && 
			   n_mesh == n_mesh_m &&
			   smooth_filt == smooth_filt_m &&
			   type == type_m;
	}

private:
	void cleanup()
	{
		nvtxRangePushA("Cleanup");

		if (plan_m)
			cufftDestroy(plan_m);
		cudaFree(data_in_d);
		cudaFree(data_out_d);
		cudaFree(data_out_imag_d);
		cudaFree(data_fft_d);
		cudaFree(do_window_d);
		if (start)
			cudaEventDestroy(start);
		if (stop)
			cudaEventDestroy(stop);
		if (stream)
			cudaStreamDestroy(stream);

		nvtxRangePop(); // End Cleanup
	}

	void initialize_window()  // Periodic Hann window: 0.5*(1 - cos(2pi.j / N))
	{
		constexpr T factor{ 2*std::numbers::pi_v<T> / fft_size};

		for (unsigned i = 0; i < fft_size; i++)
			window_h[i] = T{ 0.5 } * (T{ 1 } - std::cos(factor*i));

		check_cuda_api(cudaMemcpyToSymbol(window_d<T>, window_h.data(), sizeof(T)*fft_size),
			"CUDA copy window to device constant array failed");
	}

	void initialize_filter(unsigned mres, T dm, unsigned n_plane = fft_size/2, bool smooth_filt=true)  // Fourier Filter (tanh smooth bump fcn), FFT normalization, exp(i * m * theta_at_fs)
	{
		T angle_fs{ n_plane * 2*std::numbers::pi_v<T> / fft_size };
		auto m_twiddle = [](int i) -> int { return (i < int((fft_size + 1) / 2)) ? i : i - int(fft_size); };
		// smooth filter, step filter
		auto filter_sm = [&](int m_twid) -> T
			{ return (1 - std::tanh( (T(std::abs(m_twid)) - T(mres)) / dm )) / (1 + std::tanh(T(mres) / dm)); };
		auto filter_st = [&](int m_twid) -> T
			{ return (std::abs(m_twid) <= mres) ? 1.0 : 0.0; };

		for (unsigned i = 0; i < fft_size; i++)
		{
			int m{ m_twiddle(i) };
			T   f{ (smooth_filt) ? filter_sm(m) : filter_st(m) };
			if (fft_size % 2 == 0 && n_plane == fft_size / 2)
			{
				filter_h[i].real(f * ((m % 2) ? T(-1.0) : T(1.0)) / fft_size);
				filter_h[i].imag(0.0);
			}
			else
			{
				filter_h[i].real(f * std::cos(T(m) * angle_fs) / fft_size);
				filter_h[i].imag(f * std::sin(T(m) * angle_fs) / fft_size);
			}
		}

		check_cuda_api(cudaMemcpyToSymbol(filter_d<T>, filter_h.data(), sizeof(cplx_t<T>)*fft_size),
			"CUDA copy filter to device constant array failed");
	}
};
