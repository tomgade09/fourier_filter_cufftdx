#pragma once

#include <memory>
#include <complex>
#include <array>
using std::array;

//
//  Globals
//
class FFT_Settings;
extern std::unique_ptr<FFT_Settings> settings;
extern float last_time_ms;

//
//  Constexpr
//
constexpr unsigned fft_size{ 32 };            // for this application, fixed size ffts - user input checked at runtime
constexpr unsigned fft_out_size{ fft_size / 2 + 1 };


//
//  Concept: used to restrict a template typename param to specific types - used to restrict FFT types to float, double
//
template<typename T>
concept fp_precision = std::is_same_v<T, float> || std::is_same_v<T, double>;


//
//  Define simple struct containing all relevant memory pointers and FFT params
//      Used to pass pointers to kokkos without having to include CUDA headers - getter defined in kernels_and_such.cu
//
template<fp_precision T>
struct FFT_Buffers
{
	T* data_in_d{};
	T* data_out_d{};
	T* data_out_imag_d{};
	std::complex<T>* data_fft_d{};  // this is allowed: <T>2 has a stricter alignment requirement than std::complex<T>
	bool* do_window_d{};

	const array<T, fft_size>* window_h{};
	const array<std::complex<T>, fft_size>* filter_h{};

	bool reinit{ false };  // records whether settings have been reinitialized - kokkos will have to recreate plan

	template<fp_precision T2>
	bool operator==(const FFT_Buffers<T2>& compbuf) const
	{
		if constexpr (std::is_same_v<T, T2>)
			return data_in_d == compbuf.data_in_d &&
				   data_out_d == compbuf.data_out_d &&
				   data_out_imag_d == compbuf.data_out_imag_d &&
			       data_fft_d == compbuf.data_fft_d &&
			       do_window_d == compbuf.do_window_d;
		else
			return false;
	}

	template<fp_precision T2>
	bool is_same(const FFT_Buffers<T2>& oldbuf) const
	{
		return oldbuf == *this && !reinit;  // not reinit ensures window_h and filter_h haven't been recomputed
	}
};