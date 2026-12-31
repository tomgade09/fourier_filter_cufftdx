#include "../kernels_and_such.cu"
#ifdef GET_INTERMED_MEMORY_REGIONS
#error "Benchmarks require GET_INTERMED_MEMORY_REGIONS to be undefined."
#endif
#include <cstdio>
#include <cstdlib>
#include <limits>


struct BenchmarkResult
{
    size_t bytes = 0;
    unsigned batch = 0;
    unsigned ept = 0;
    unsigned fpb = 0;
    unsigned threads = 0;
    unsigned shared_bytes = 0;
    float median_us = std::numeric_limits<float>::infinity();
    double max_error = 0;
};


void print_best(const char* precision, const BenchmarkResult& best)
{
    printf("\n==== Best configuration: %s ====\n", precision);
    printf("  Bytes:               %zu\n", best.bytes);
    printf("  Batch:               %u\n", best.batch);
    printf("  EPT:                 %u\n", best.ept);
    printf("  FPB:                 %u\n", best.fpb);
    printf("  Threads/block:       %u\n", best.threads);
    printf("  Shared memory bytes: %u\n", best.shared_bytes);
    printf("  Median us:           %.6f\n", best.median_us);
    printf("  Million FFTs/s:      %.3f\n", best.batch / double(best.median_us));
    printf("  Max absolute error:  %.9g\n", best.max_error);
}

template<class T, unsigned E, unsigned B>
void trial(FFT_Settings_T<T>* s, const vector<T>& ref, unsigned n, BenchmarkResult& best)
{
    using F = fft_dx<T, E, B>;
    const unsigned blocks = (n + B - 1) / B;

    auto launch = [&]()
    {
        fourier_filter_dx<T, F><<<blocks, F::block_dim, F::shared_memory_size, s->stream>>>(
            s->data_in_d, s->do_window_d, s->data_out_d, nullptr, n, s->n_mesh_m);
    };

    launch();
    check_cuda_api(cudaGetLastError(), "launch");
    check_cuda_api(cudaStreamSynchronize(s->stream), "sync");

    vector<T> out(n);
    check_cuda_api(
        cudaMemcpy(out.data(), s->data_out_d, n * sizeof(T), cudaMemcpyDeviceToHost),
        "copy");

    double err = 0;

    for (unsigned i = 0; i < n; ++i)
    {
        if (!std::isfinite(out[i]))
        {
            std::exit(2);
        }

        err = std::max(err, std::abs(double(out[i]) - ref[i]));
    }

    if (err > (sizeof(T) == 4 ? 2e-5 : 2e-12))
    {
        printf("FAIL %zu %u %u %.9g\n", sizeof(T), E, B, err);
        std::exit(2);
    }

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check_cuda_api(
        cudaStreamBeginCapture(s->stream, cudaStreamCaptureModeGlobal),
        "capture");

    for (int i = 0; i < 100; ++i)
    {
        launch();
    }

    check_cuda_api(cudaStreamEndCapture(s->stream, &graph), "end capture");
    check_cuda_api(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    cudaGraphLaunch(exec, s->stream);
    cudaStreamSynchronize(s->stream);

    vector<float> times;

    for (int i = 0; i < 7; ++i)
    {
        cudaEventRecord(s->start, s->stream);
        cudaGraphLaunch(exec, s->stream);
        cudaEventRecord(s->stop, s->stream);
        cudaEventSynchronize(s->stop);

        float ms;
        cudaEventElapsedTime(&ms, s->start, s->stop);
        times.push_back(ms * 10);
    }

    std::sort(times.begin(), times.end());
    printf("%5zu  %9u  %4u  %4u  %7u  %12u  %12.6f  %14.6e\n",
           sizeof(T), n, E, B, F::block_dim.x * F::block_dim.y,
           F::shared_memory_size, times[3], err);
    fflush(stdout);

    // Strict comparison keeps the first configuration when measured times tie.
    if (times[3] < best.median_us)
    {
        best.bytes = sizeof(T);
        best.batch = n;
        best.ept = E;
        best.fpb = B;
        best.threads = F::block_dim.x * F::block_dim.y;
        best.shared_bytes = F::shared_memory_size;
        best.median_us = times[3];
        best.max_error = err;
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}


template<class T, unsigned E>
void sweep(FFT_Settings_T<T>* s, const vector<T>& r, unsigned n, BenchmarkResult& best)
{
    trial<T, E, 1>(s, r, n, best);
    trial<T, E, 4>(s, r, n, best);
    trial<T, E, 8>(s, r, n, best);
    trial<T, E, 16>(s, r, n, best);
    trial<T, E, 32>(s, r, n, best);
    trial<T, E, 64>(s, r, n, best);
}


template<class T>
BenchmarkResult run(unsigned n)
{
    const unsigned mesh = 1000;
    vector<T> in(size_t(n) * fft_size);
    vector<T> out(n);
    auto flags = std::make_unique<bool[]>(mesh);

    for (unsigned i = 0; i < mesh; ++i)
    {
        flags[i] = (i % 2) == 0;
    }

    for (size_t i = 0; i < in.size(); ++i)
    {
        in[i] = T(std::sin(double(i) * 0.133) + 0.3 * std::cos(double(i) * 0.067));
    }

    // Use the smooth filter and conventional cuFFT for the reference.
    execute_filter<T>(
        in.data(), out.data(), flags.get(), fft_size, n,
        3, T(0.5), mesh, 7, true, false);

    auto* s = static_cast<FFT_Settings_T<T>*>(settings.get());

    // execute_filter windowed its device input. Restore raw input for each fused run.
    check_cuda_api(
        cudaMemcpyAsync(s->data_in_d, in.data(), in.size() * sizeof(T),
                        cudaMemcpyHostToDevice, s->stream),
        "restore");

    BenchmarkResult best;

    sweep<T, 2>(s, out, n, best);
    sweep<T, 4>(s, out, n, best);
    sweep<T, 8>(s, out, n, best);
    sweep<T, 16>(s, out, n, best);
    sweep<T, 32>(s, out, n, best);

    return best;
}


int main(int argc, char** argv)
{
    unsigned n = argc > 1 ? unsigned(std::atoi(argv[1])) : 32003;

    printf("cuFFTDx configuration sweep | FFT size: %u | Batch: %u\n\n", fft_size, n);
    printf("%5s  %9s  %4s  %4s  %7s  %12s  %12s  %14s\n",
           "Bytes", "Batch", "EPT", "FPB", "Threads", "Shared bytes", "Median us", "Max abs error");
    printf("-----  ---------  ----  ----  -------  ------------  ------------  --------------\n");

    const BenchmarkResult best_float = run<float>(n);
    const BenchmarkResult best_double = run<double>(n);

    printf("\nBest settings among tested configurations, ranked by median kernel time.\n");
    printf("Timings exclude transfers and initialization; Threads means threads per block.\n");
    print_best("float", best_float);
    print_best("double", best_double);
}
