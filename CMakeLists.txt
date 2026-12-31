cmake_minimum_required(VERSION 3.29)

# Open this directory in Visual Studio's CMake mode, using the Ninja generator.
# Supply installation prefixes with CMAKE_PREFIX_PATH, or set Kokkos_DIR and
# KokkosFFT_DIR to the directories containing their installed *Config.cmake.
# No dependencies are downloaded or built by this project.

# Select Clang for both host C++ and CUDA on a fresh configure. Explicit compiler
# cache entries, environment selections, and toolchain files take precedence.
# Changing compilers requires a NEW build directory (or deleting the old cache).
# To use NVCC instead, explicitly set CMAKE_CUDA_COMPILER to nvcc and
# CMAKE_CXX_COMPILER to the corresponding host C++ compiler.
if(NOT CMAKE_TOOLCHAIN_FILE)
    if((NOT DEFINED CMAKE_CXX_COMPILER AND "$ENV{CXX}" STREQUAL "") OR
       (NOT DEFINED CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL ""))
        find_program(FOURIER_CLANGXX NAMES clang++
            HINTS
                "$ENV{VCINSTALLDIR}/Tools/Llvm/x64/bin"
                "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/bin"
                "C:/Program Files/LLVM/bin"
            DOC "Clang C++/CUDA compiler used for default compiler selection"
            REQUIRED
        )
        if(NOT DEFINED CMAKE_CXX_COMPILER AND "$ENV{CXX}" STREQUAL "")
            set(CMAKE_CXX_COMPILER "${FOURIER_CLANGXX}" CACHE FILEPATH "C++ compiler")
        endif()
        if(NOT DEFINED CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL "")
            set(CMAKE_CUDA_COMPILER "${FOURIER_CLANGXX}" CACHE FILEPATH "CUDA compiler")
        endif()
    endif()
endif()

# Match the SM<1200> descriptor in kernels_and_such.cu.
set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures (must match the cuFFTDx descriptor)")
project(fourier_filter_cufftdx LANGUAGES CXX CUDA)

if(NOT CMAKE_CUDA_COMPILER_ID MATCHES "^(Clang|NVIDIA)$")
    message(FATAL_ERROR
        "Use clang++ or nvcc as CMAKE_CUDA_COMPILER."
    )
endif()
message(STATUS "Fourier filter CUDA compiler: ${CMAKE_CUDA_COMPILER} (${CMAKE_CUDA_COMPILER_ID})")

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

find_package(CUDAToolkit 13 REQUIRED)
option(BUILD_KOKKOS_FILTER "Build the Kokkos CPU/GPU filter API" ON)
option(GET_INTERMED_MEMORY_REGIONS "Capture native CUDA intermediate buffers and export get_memory_region" OFF)
option(BUILD_BENCHMARK "Build the cuFFTDx sweep and backend comparison benchmarks" OFF)
if(BUILD_BENCHMARK AND GET_INTERMED_MEMORY_REGIONS)
    message(FATAL_ERROR
        "Benchmarks require GET_INTERMED_MEMORY_REGIONS=OFF, including the shared library. "
        "Reconfigure with -DGET_INTERMED_MEMORY_REGIONS=OFF."
    )
endif()
if(BUILD_KOKKOS_FILTER)
    find_package(Kokkos 5 CONFIG REQUIRED)
    find_package(KokkosFFT 2 CONFIG REQUIRED)

    if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
        # This installed Kokkos was built with NVCC and exports some NVCC-only
        # options even to Clang consumers. Adapt the imported targets in memory;
        # no installed package files are changed. Filter after generator
        # expression evaluation so language-conditional options are handled too.
        get_property(kokkos_imports DIRECTORY PROPERTY IMPORTED_TARGETS)
        foreach(kokkos_import IN LISTS kokkos_imports)
            if(kokkos_import MATCHES "^(Kokkos::|KokkosFFT::|kokkos)")
                get_target_property(kokkos_options ${kokkos_import} INTERFACE_COMPILE_OPTIONS)
                if(kokkos_options)
                    set_property(TARGET ${kokkos_import} PROPERTY INTERFACE_COMPILE_OPTIONS
                        "$<FILTER:${kokkos_options},EXCLUDE,^(-Xcompiler=/Zc:preprocessor|--?extended-lambda|-Wext-lambda-captures-this)$>"
                    )
                endif()
            endif()
        endforeach()
    endif()

    # Both execution paths are instantiated by the exported API. The installed
    # Kokkos must enable CUDA and Serial; KokkosFFT must enable cuFFT and FFTW
    # (both float and double). On Windows, build Kokkos with
    # Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=ON for native CUDA language builds.
    # Imported targets provide their configured includes, flags and libraries.
endif()
set(CUFFTDX_ROOT "$ENV{CUFFTDX_ROOT}" CACHE PATH "MathDx installation containing include/cufftdx.hpp")
find_path(CUFFTDX_INCLUDE_DIR cufftdx.hpp
    HINTS "${CUFFTDX_ROOT}"
    PATH_SUFFIXES include
    REQUIRED
)

function(configure_cuda_target target)
    if(WIN32)
        # Apply to the library and benchmarks, including the standalone sweep.
        # Windows min/max macros otherwise collide with std::min/std::max.
        target_compile_definitions(${target} PRIVATE NOMINMAX)
    endif()
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
        CUDA_EXTENSIONS NO
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Shared
    )
    target_include_directories(${target} PRIVATE "${CUFFTDX_INCLUDE_DIR}")
    target_link_libraries(${target} PRIVATE CUDA::cufft CUDA::cudart)
    if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
        )
    endif()

    if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
        # Match the successful standalone Clang probe: CUDA 13's CCCL headers
        # live below include/cccl. Do not pass NVCC's -Xcompiler or -G flags.
        foreach(cuda_include IN LISTS CUDAToolkit_INCLUDE_DIRS)
            if(IS_DIRECTORY "${cuda_include}/cccl")
                target_include_directories(${target} SYSTEM PRIVATE "${cuda_include}/cccl")
            endif()
        endforeach()
    endif()

    if(NOT WIN32)
        # The source uses __declspec(dllexport) for its Windows API exports.
        # Linux uses default symbol visibility; remove the Windows annotation
        # without modifying the shared source. Function-like macros must be
        # passed as compiler options rather than target_compile_definitions.
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-D__declspec(x)=>"
        )
        set_target_properties(${target} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            CUDA_VISIBILITY_PRESET default
            CXX_VISIBILITY_PRESET default
        )
    endif()
endfunction()

add_library(fourier_filter_cufftdx SHARED
    kernels_and_such.cu
    FFT_Settings.cuh
    shared_state.hpp
    cuFFTDx_Fourier_Filter.h
)
configure_cuda_target(fourier_filter_cufftdx)
target_include_directories(fourier_filter_cufftdx PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
if(BUILD_KOKKOS_FILTER)
    # This source contains device lambdas and must compile as CUDA.
    target_sources(fourier_filter_cufftdx PRIVATE kokkos_fft_cpu_and_gpu.cu)
    target_link_libraries(fourier_filter_cufftdx PRIVATE
        Kokkos::kokkos
        KokkosFFT::fft
    )
endif()
if(GET_INTERMED_MEMORY_REGIONS)
    # Independent of build type; propagate the optional public API declaration.
    target_compile_definitions(fourier_filter_cufftdx PUBLIC GET_INTERMED_MEMORY_REGIONS)
endif()
target_compile_options(fourier_filter_cufftdx PRIVATE
    "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>>:-G>"
)
set_target_properties(fourier_filter_cufftdx PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib/$<CONFIG>"
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib/$<CONFIG>"
)
if(WIN32)
    # Match the paths used by matlab_test.m.
    set_target_properties(fourier_filter_cufftdx PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/x64/$<CONFIG>"
    )
endif()

if(BUILD_KOKKOS_FILTER)
    # Build explicitly to isolate basic KokkosFFT API/toolchain errors from the
    # filter implementation. Compile only; excluded from normal builds.
    add_library(kokkos_plan_check OBJECT EXCLUDE_FROM_ALL bench/kokkos_plan_check.cu)
    configure_cuda_target(kokkos_plan_check)
    target_link_libraries(kokkos_plan_check PRIVATE Kokkos::kokkos KokkosFFT::fft)
endif()

if(BUILD_BENCHMARK)
    # bench.cu includes the root implementation; do not compile it a second time.
    add_executable(bench bench/bench.cu)
    configure_cuda_target(bench)
    # Both benchmark sources also reject snapshot macros supplied outside CMake.
    set_target_properties(bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin/$<CONFIG>"
    )

    if(BUILD_KOKKOS_FILTER)
        add_executable(bench_backends bench/bench_backends.cu)
        configure_cuda_target(bench_backends)
        target_link_libraries(bench_backends PRIVATE fourier_filter_cufftdx)
        set_target_properties(bench_backends PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin/$<CONFIG>"
        )
        if(WIN32)
            # The DLL normally lives in x64/<config> for MATLAB. Put a copy next
            # to this executable so it can run directly from the build tree.
            add_custom_command(TARGET bench_backends POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:fourier_filter_cufftdx>"
                    "$<TARGET_FILE_DIR:bench_backends>"
                VERBATIM
            )
        endif()
    else()
        message(STATUS "bench_backends disabled: requires BUILD_KOKKOS_FILTER=ON")
    endif()
endif()
