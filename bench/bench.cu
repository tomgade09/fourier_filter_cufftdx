#include "../kernels_and_such.cu"
#include <cstdio>
#include <cstdlib>
#include <limits>


template<class T, unsigned E, unsigned B>
void trial(FFT_Settings_T<T>* s, const vector<T>& ref, unsigned n)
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
    printf("%zu,%u,%u,%u,%u,%u,%.6f,%.9g\n",
           sizeof(T), n, E, B, F::block_dim.x * F::block_dim.y,
           F::shared_memory_size, times[3], err);
    fflush(stdout);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}


template<class T, unsigned E>
void sweep(FFT_Settings_T<T>* s, const vector<T>& r, unsigned n)
{
    trial<T, E, 1>(s, r, n);
    trial<T, E, 4>(s, r, n);
    trial<T, E, 8>(s, r, n);
    trial<T, E, 16>(s, r, n);
    trial<T, E, 32>(s, r, n);
    trial<T, E, 64>(s, r, n);
}


template<class T>
void run(unsigned n)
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

    sweep<T, 2>(s, out, n);
    sweep<T, 4>(s, out, n);
    sweep<T, 8>(s, out, n);
    sweep<T, 16>(s, out, n);
    sweep<T, 32>(s, out, n);
}


int main(int argc, char** argv)
{
    unsigned n = argc > 1 ? unsigned(std::atoi(argv[1])) : 32003;

    printf("bytes,batch,ept,fpb,threads,smem,median_us,max_error\n");
    run<float>(n);
    run<double>(n);
}
