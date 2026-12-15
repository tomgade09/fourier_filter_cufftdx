#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

	void execute_filter_DBL(double* datain, double* dataout, double* dataout_imag, bool* do_window,
		unsigned n_fft, unsigned n_batch, unsigned mres, double dm, unsigned n_mesh, unsigned n_plane, bool use_dx);

	void execute_filter_FLT(float* datain, float* dataout, float* dataout_imag, bool* do_window,
		unsigned n_fft, unsigned n_batch, unsigned mres, float dm, unsigned n_mesh, unsigned n_plane, bool use_dx);

	void cleanup();

	float get_elapsed_time();

	void* get_settings_pointer();

#ifdef __cplusplus
}
#endif