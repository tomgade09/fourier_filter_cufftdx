#include "shared_state.hpp"
#include <Kokkos_Core.hpp>
#include <KokkosFFT.hpp>

//
//  Define aliases, type templates, and concepts
//
using GPU = Kokkos::DefaultExecutionSpace;
using CPU = Kokkos::DefaultHostExecutionSpace;
using SERIAL = Kokkos::Serial;

template<typename Exec>
concept exec_space = Kokkos::is_execution_space<Exec>::value;  // compile time check that Kokkos uses an execution space

template<exec_space Exec>
using mem_space_t = typename Exec::memory_space;

template<typename T, exec_space Exec, bool managed = true>  // final template param allows managed memory if desired
using view_1d_t = Kokkos::View<T*, typename Exec::memory_space, Kokkos::MemoryTraits<managed ? 0u : Kokkos::Unmanaged>>;

// view 2D always has one dimension fft_size, so we specify this at compile time to allow whatever optimizations possible
template<typename T, exec_space Exec, bool managed = true, unsigned N = fft_size>
using view_2d_t = Kokkos::View<T*[N], Kokkos::LayoutRight, typename Exec::memory_space,
	                           Kokkos::MemoryTraits<managed ? 0u : Kokkos::Unmanaged>>;

template<typename C>
concept cplx_precision = std::is_same_v<C, Kokkos::complex<float>> || std::is_same_v<C, Kokkos::complex<double>>;

template<fp_precision T>  // Define complex type associated with FP precision used by Kokkos
using cplx_t = Kokkos::complex<T>;

template<typename T>
concept view = Kokkos::is_view_v<T>;

template<fp_precision T, exec_space Exec>
using plan_t = KokkosFFT::Plan<Exec, view_2d_t<T, Exec, false>, view_2d_t<cplx_t<T>, Exec, false, fft_out_size>, 1>;


//  Global variables
template<fp_precision T, exec_space Exec>
std::unique_ptr<plan_t<T, Exec>> kplan{};

template<fp_precision T>
std::vector<Kokkos::complex<T>> fftstaging{};

template<fp_precision T, exec_space Exec>
view_1d_t<T, Exec> window_g{};

template<fp_precision T, exec_space Exec>
view_1d_t<cplx_t<T>, Exec> filter_g{};

template<fp_precision T, exec_space Exec>
FFT_Buffers<T> last_buf{};

//extern std::unique_ptr<FFT_Settings> settings;  // from kernels_and_such.cu - global variable
//    both compilation units need the ability to initialize this if not already, and to capture existing struct member variables


// Forward decls
template<fp_precision T>
FFT_Buffers<T> initialize_fft_settings(unsigned n_batch, unsigned mres, T dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt);


// RAII Kokkos initialize and finalize
extern "C" __declspec(dllexport) void cleanup_kokkos();
struct Kokkos_context_guard
{
	Kokkos_context_guard()
	{
		Kokkos::initialize();
	}
	~Kokkos_context_guard()
	{
		cleanup_kokkos();
		Kokkos::finalize();
	}
};

std::unique_ptr<Kokkos_context_guard> guard{};  // call initialize and finalize via RAII


//
//  Caller is expected to put the data in FFT-contiguous (C) order in memory.  That is:
//  data_array: [n_batch][fft_size], such that the first varied index in C(++) selects different mesh data corresponding to a single FFT
//  CUDA assumes the same thing
//
template<fp_precision T, exec_space Exec>
void execute_kokkos_filter(T* datain, T* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
	unsigned mres, T dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt)
{   // initialize_fft_settings instantiates FFT_Settings if required, then returns memory buffer pointers
	if (!guard)
		guard = std::make_unique<Kokkos_context_guard>();
	
	if (n_fft != fft_size)
		throw std::invalid_argument("Unsupported FFT size");
	
	const FFT_Buffers<T> buffers{ initialize_fft_settings<T>(n_batch, mres, dm, n_mesh, n_plane, smooth_filt) };

	//
	// Setup Execution Space Memory: initialize (un)managed views, copy data
	//
	T* datain_p{};
	T* dataout_p{};
	bool* dowindow_p{};
	cplx_t<T>* datafft_p{};

	if constexpr (std::is_same_v<Exec, GPU>)  // compile time conditional
	{
		datain_p = buffers.data_in_d;
		dataout_p = buffers.data_out_d;
		dowindow_p = buffers.do_window_d;
		datafft_p = reinterpret_cast<cplx_t<T>*>(buffers.data_fft_d);

		view_2d_t<T, Exec, false> datain_h{ datain, n_batch };
		view_1d_t<T, Exec, false> dataout_h{ dataout, n_batch };
		view_1d_t<bool, Exec, false> do_window_h{ do_window, n_mesh };
	}
	else
	{
		if (fftstaging<T>.size() != size_t(fft_size) * n_batch)
			fftstaging<T>.resize(size_t(fft_size) * n_batch);
		datain_p = datain;
		dataout_p = dataout;
		dowindow_p = do_window;
		datafft_p = fftstaging<T>.data();
	}

	view_2d_t<T, Exec, false> datain_exec{ datain_p, n_batch };
	view_1d_t<T, Exec, false> dataout_exec{ dataout_p, n_batch };
	view_1d_t<bool, Exec, false> do_window_exec{ dowindow_p, n_mesh };

	// Define three unmanaged views on the same memory region - this allows for inplace transform
	// The output of "window" is assigned to this region, interpreted as T, with a stride of 2*fft_out_size
	// This enables windowing of input data without modifying the data itself on CPU by padding dim1 to 2*fft_out_size*sizeof(T) B
	// See minimum example: https://kokkosfft.readthedocs.io/en/latest/intro/using.html#inplace-transform
	
	//     1. datafft_exec - the region of memory executed on, complex type, dim1 = fft_out_size
	view_2d_t<cplx_t<T>, Exec, false, fft_out_size>   datafft_exec{ datafft_p, n_batch };
	//     2. datafft_wind - the intermediate windowed values storage, non-cplx type, dim1 = 2*fft_out_size
	view_2d_t<T,         Exec, false, 2*fft_out_size> datafft_wind{ reinterpret_cast<T*>(datafft_p), n_batch };
	//     3. datafft_spec - view that communicates extent to fft - KokkosFFT expects this to be passed to execute()
	view_2d_t<T,         Exec, false, fft_size>       datafft_spec{ reinterpret_cast<T*>(datafft_p), n_batch };

	if constexpr (std::is_same_v<Exec, GPU>)
	{   // copy to GPU, create temporary unmanaged views
		Kokkos::deep_copy(datain_exec, view_2d_t<const T, CPU, false>(datain, n_batch));
		Kokkos::deep_copy(do_window_exec, view_1d_t<const bool, CPU, false>(do_window, n_mesh));
	}

	//
	// Setup and Execute Window, FFT, Filter/Normalization/Local Inverse, Reduction
	//
	Exec exec;

	if (buffers.reinit || !kplan<T, Exec> || !buffers.is_same(last_buf<T, Exec>))
	{
		kplan<T, Exec>.reset();
		kplan<T, Exec> = std::make_unique<plan_t<T, Exec>>(exec, datafft_spec, datafft_exec, KokkosFFT::Direction::forward, 1);

		std::string fp_prec_str{ std::is_same_v < T, double> ? "double" : "float" };

		window_g<T, Exec> = view_1d_t<T, Exec>("window" + fp_prec_str, fft_size);
		filter_g<T, Exec> = view_1d_t<cplx_t<T>, Exec>("filter" + fp_prec_str, fft_out_size);

		auto filter_loc = Kokkos::create_mirror_view(filter_g<T, Exec>);

		for (int k = 0; k < fft_out_size; k++)
			filter_loc(k) = { buffers.filter_h->at(k).real(), buffers.filter_h->at(k).imag() };

		Kokkos::deep_copy(window_g<T, Exec>, view_1d_t<const T, CPU, false>(buffers.window_h->data(), fft_size));
		Kokkos::deep_copy(filter_g<T, Exec>, filter_loc);

		last_buf<T, Exec> = buffers;
	}

	Kokkos::Timer timer;

	// execute window
	auto window = window_g<T, Exec>;
	Kokkos::parallel_for("Apply Hann Window",
		Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(exec, { 0, 0 }, { n_batch, fft_size }),
		KOKKOS_LAMBDA(const unsigned i_bat, const unsigned i_fft)
		{
			datafft_wind(i_bat, i_fft) = datain_exec(i_bat, i_fft) * 
				((do_window_exec(i_bat % n_mesh)) ? window(i_fft) : T{ 1.0 });
		}
	);


	// execute plan
	KokkosFFT::execute(*kplan<T, Exec>, datafft_spec, datafft_exec, KokkosFFT::Normalization::none);


	// execute filter
	auto filter = filter_g<T, Exec>;
	Kokkos::parallel_for("Apply Fourier Filter, Norm, Local Inverse",
		Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(exec, { 0,0 }, { n_batch, fft_out_size }),
		KOKKOS_LAMBDA(const unsigned i_bat, const unsigned i_fft)
		{
			datafft_exec(i_bat, i_fft) *= filter(i_fft);
		}
	);


	// execute reduction sum
	constexpr unsigned ffts_per_team{ 4 };
	unsigned n_teams{ (n_batch + ffts_per_team - 1) / ffts_per_team };
	Kokkos::parallel_for("Reconstruct Fourier Signal",
		Kokkos::TeamPolicy<Exec>(exec, n_teams, Kokkos::AUTO, 32),
		KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type& team)
		{
			Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ffts_per_team),
				[&](const unsigned t)
				{
					const unsigned b = team.league_rank() * ffts_per_team + t;

					if (b < n_batch)
					{
						T sum{};

						Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team, fft_out_size),
							[&](const unsigned k, T& partial)
							{
								const T weight = (k == 0 || k == fft_size / 2) ? T{ 1 } : T{ 2 };
								partial += weight * datafft_exec(b, k).real();
							}, sum
						); // Kokkos::parallel_reduce

						Kokkos::single(Kokkos::PerThread(team),
							[&]()
							{
								dataout_exec(b) = sum;
							}
						); // Kokkos::single
					} // if (b < n_batch)
				} // [&](const unsigned t)
			); // Kokkos::parallel_for
		} // KOKKOS_LAMBDA
	); // Kokkos::parallel_for

	exec.fence();

	last_time_ms = timer.seconds() * 1000.0;

	if (std::is_same_v<Exec, GPU>)
		Kokkos::deep_copy(view_1d_t<T, CPU, false>(dataout, n_batch), dataout_exec);
}

template<fp_precision T, exec_space Exec>
void cleanup_T_Exec_kokkos()
{
	Exec{}.fence();
	kplan<T, Exec>.reset();
	window_g<T, Exec> = view_1d_t<T, Exec>{};
	filter_g<T, Exec> = view_1d_t<cplx_t<T>, Exec>{};
}

//
// External interface (C-style)
//
extern "C"
{
	__declspec(dllexport)
	void execute_kokkos_filter_DBL(double* datain, double* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, double dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool usegpu)
	{
		if (usegpu)
			execute_kokkos_filter<double, GPU>(datain, dataout, do_window, n_fft, n_batch, mres, dm, n_mesh, n_plane, smooth_filt);
		else
			execute_kokkos_filter<double, CPU>(datain, dataout, do_window, n_fft, n_batch, mres, dm, n_mesh, n_plane, smooth_filt);
	}

	__declspec(dllexport)
	void execute_kokkos_filter_FLT(float* datain, float* dataout, bool* do_window, unsigned n_fft, unsigned n_batch,
		unsigned mres, float dm, unsigned n_mesh, unsigned n_plane, bool smooth_filt, bool usegpu)
	{
		if (usegpu)
			execute_kokkos_filter<float, GPU>(datain, dataout, do_window, n_fft, n_batch, mres, dm, n_mesh, n_plane, smooth_filt);
		else
			execute_kokkos_filter<float, CPU>(datain, dataout, do_window, n_fft, n_batch, mres, dm, n_mesh, n_plane, smooth_filt);
	}

	__declspec(dllexport)
	void cleanup_kokkos()
	{
		if (!guard)
			return;
		cleanup_T_Exec_kokkos<float, CPU>();
		cleanup_T_Exec_kokkos<float, GPU>();
		cleanup_T_Exec_kokkos<float, SERIAL>();
		cleanup_T_Exec_kokkos<double, CPU>();
		cleanup_T_Exec_kokkos<double, GPU>();
		cleanup_T_Exec_kokkos<double, SERIAL>();
	}
}
