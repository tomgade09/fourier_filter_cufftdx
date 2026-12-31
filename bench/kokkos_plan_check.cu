// Compile-only diagnostic: no application headers, shared buffers, in-place
// transforms, or global Kokkos objects. These functions are never executed.
#include <Kokkos_Core.hpp>
#include <KokkosFFT.hpp>

template<class T, class Exec>
void check_kokkos_plan()
{
    Exec exec;
    Kokkos::View<T*, Kokkos::LayoutRight, Exec> input("input", 32);
    Kokkos::View<Kokkos::complex<T>*, Kokkos::LayoutRight, Exec> output("output", 17);
    KokkosFFT::Plan<Exec, decltype(input), decltype(output), 1> plan(
        exec, input, output, KokkosFFT::Direction::forward, 0);
    KokkosFFT::execute(plan, input, output, KokkosFFT::Normalization::none);
    exec.fence();
}

template void check_kokkos_plan<float, Kokkos::Cuda>();
template void check_kokkos_plan<double, Kokkos::Cuda>();
template void check_kokkos_plan<float, Kokkos::DefaultHostExecutionSpace>();
template void check_kokkos_plan<double, Kokkos::DefaultHostExecutionSpace>();
