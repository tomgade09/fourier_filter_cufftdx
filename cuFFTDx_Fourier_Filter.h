#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

	void execute_filter_DBL(double* datain, double* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, double dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool use_dx);

	void execute_filter_FLT(float* datain, float* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, float dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool use_dx);

	void cleanup();

	float get_elapsed_time();

	void* get_settings_pointer();

	#ifdef GET_INTERMED_MEMORY_REGIONS
	void get_memory_region(void* arrout, unsigned n_bytes, unsigned rgn, bool dbl);
	#endif

	// These functions require a library built with BUILD_KOKKOS_FILTER=ON.
	void execute_kokkos_filter_DBL(double* datain, double* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, double dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool usegpu);

	void execute_kokkos_filter_FLT(float* datain, float* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, float dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool usegpu);

	void cleanup_kokkos();
#ifdef __cplusplus
}
#endif
