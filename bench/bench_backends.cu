#include "cuFFTDx_Fourier_Filter.h"
#ifdef GET_INTERMED_MEMORY_REGIONS
#error "Benchmarks require GET_INTERMED_MEMORY_REGIONS to be undefined in both the executable and shared library."
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
constexpr unsigned fft_length = 32;
constexpr unsigned mesh = 1000;
constexpr unsigned warmups = 3;
enum class Backend { cufft, cufftdx, kokkos_cpu, kokkos_gpu };
constexpr Backend backends[] = {
    Backend::cufft, Backend::cufftdx, Backend::kokkos_cpu, Backend::kokkos_gpu
};
constexpr const char* names[] = {"cuFFT", "cuFFTDx", "Kokkos CPU", "Kokkos GPU"};

// Calls the same public host-buffer APIs used by MATLAB/Python/C++ clients.
// Plans and buffers persist across calls; the library owns Kokkos's lifetime.
template<class T>
void execute(Backend backend, T* input, T* output, bool* flags, unsigned batch)
{
    const bool kokkos = backend == Backend::kokkos_cpu || backend == Backend::kokkos_gpu;
    const bool select = kokkos ? backend == Backend::kokkos_gpu : backend == Backend::cufftdx;
    if constexpr (std::is_same_v<T, float>) {
        auto function = kokkos ? execute_kokkos_filter_FLT : execute_filter_FLT;
        function(input, output, flags, fft_length, batch, 3, T(0.5), mesh, 7, true, select);
    } else {
        auto function = kokkos ? execute_kokkos_filter_DBL : execute_filter_DBL;
        function(input, output, flags, fft_length, batch, 3, T(0.5), mesh, 7, true, select);
    }
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

template<class T>
double validate(const std::vector<T>& output, const std::vector<T>& reference, const char* name)
{
    double max_error = 0;
    const double tolerance = std::is_same_v<T, float> ? 2e-5 : 2e-12;
    for (size_t i = 0; i < output.size(); ++i) {
        const double error = std::abs(double(output[i]) - double(reference[i]));
        if (!std::isfinite(output[i]) || !std::isfinite(reference[i]) || error > tolerance) {
            throw std::runtime_error(std::string(name) + " mismatch at batch " + std::to_string(i)
                + "; absolute error=" + std::to_string(error));
        }
        max_error = std::max(max_error, error);
    }
    return max_error;
}

// Release cached Kokkos plans before the CUDA buffers they reference, including
// on exceptions and between precisions. This does not finalize Kokkos.
struct ReleaseBuffers {
    ~ReleaseBuffers() { cleanup_kokkos(); cleanup(); }
};

template<class T>
void run(unsigned batch, unsigned repetitions)
{
    ReleaseBuffers release;
    std::vector<T> input(size_t(batch) * fft_length);
    std::vector<T> output(batch), reference(batch);
    auto flags = std::make_unique<bool[]>(mesh);
    for (unsigned i = 0; i < mesh; ++i)
        flags[i] = (i % 2) == 0;
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = T(std::sin(double(i) * 0.133) + 0.3 * std::cos(double(i) * 0.067));

    std::fill(reference.begin(), reference.end(), std::numeric_limits<T>::quiet_NaN());
    execute(Backend::cufft, input.data(), reference.data(), flags.get(), batch);
    validate(reference, reference, "cuFFT reference");

    std::printf("\n%s | batch=%u | FFT length=%u | %u warmups, %u samples/backend\n",
        std::is_same_v<T, float> ? "float" : "double", batch, fft_length, warmups, repetitions);
    std::printf("%-12s %15s %15s %17s %16s\n",
        "Backend", "Call median us", "Compute med us", "Call M FFTs/s", "Max abs error");

    for (Backend backend : backends) {
        const char* name = names[static_cast<unsigned>(backend)];
        double max_error = 0;
        for (unsigned i = 0; i < warmups; ++i) {
            std::fill(output.begin(), output.end(), std::numeric_limits<T>::quiet_NaN());
            execute(backend, input.data(), output.data(), flags.get(), batch);
            max_error = std::max(max_error, validate(output, reference, name));
        }

        std::vector<double> calls, compute;
        calls.reserve(repetitions);
        compute.reserve(repetitions);
        for (unsigned i = 0; i < repetitions; ++i) {
            std::fill(output.begin(), output.end(), std::numeric_limits<T>::quiet_NaN());
            const auto start = std::chrono::steady_clock::now();
            execute(backend, input.data(), output.data(), flags.get(), batch);
            const auto stop = std::chrono::steady_clock::now();
            const double call_us = std::chrono::duration<double, std::micro>(stop - start).count();
            const double compute_us = double(get_elapsed_time()) * 1000;
            if (!std::isfinite(compute_us) || compute_us <= 0 || call_us <= 0)
                throw std::runtime_error(std::string(name) + " returned an invalid timing");
            calls.push_back(call_us);
            compute.push_back(compute_us);
            // Check every measured result outside the timed region.
            max_error = std::max(max_error, validate(output, reference, name));
        }
        const double call_us = median(calls);
        std::printf("%-12s %15.3f %15.3f %17.3f %16.9g\n",
            name, call_us, median(compute), double(batch) / call_us, max_error);
        std::fflush(stdout);
    }
}

unsigned positive_argument(const char* argument)
{
    if (!*argument)
        throw std::invalid_argument("Arguments must be positive integers <= INT_MAX");
    for (const char* p = argument; *p; ++p)
        if (*p < '0' || *p > '9')
            throw std::invalid_argument("Arguments must be positive integers <= INT_MAX");
    errno = 0;
    char* end = nullptr;
    const auto value = std::strtoull(argument, &end, 10);
    if (errno || *end || value == 0 || value > INT_MAX)
        throw std::invalid_argument("Arguments must be positive integers <= INT_MAX");
    return static_cast<unsigned>(value);
}
} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc > 3)
            throw std::invalid_argument("Usage: bench_backends [batch=32003] [samples=9]");
        const unsigned batch = argc > 1 ? positive_argument(argv[1]) : 32003;
        const unsigned samples = argc > 2 ? positive_argument(argv[2]) : 9;
        std::puts("Fourier filter backend comparison (build Release for performance)");
        std::puts("Identical mixed windowing, smooth filter, mres=3, dm=0.5, plane=7.");
        std::puts("Call time: host wall time including transfers; excludes first-call setup and validation.");
        std::puts("Compute: CUDA events for cuFFT/cuFFTDx; fenced host timer for Kokkos CPU/GPU.");
        std::puts("Compute timers have different overheads. No graph replay in this comparison.");
        std::puts("Errors are relative to cuFFT, not an independent mathematical reference.");
        run<float>(batch, samples);
        run<double>(batch, samples);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Benchmark failed: %s\n", error.what());
        return 2;
    }
}
