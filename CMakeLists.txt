cmake_minimum_required(VERSION 3.29)

# Match the SM<1200> descriptor in kernels_and_such.cu.
set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures (must match the cuFFTDx descriptor)")
project(fourier_filter_cufftdx LANGUAGES CXX CUDA)

# CUDA is compiled by NVCC. On Linux, select GCC or Clang before the first
# configure using CMAKE_CXX_COMPILER and CMAKE_CUDA_HOST_COMPILER, for example:
#   -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CUDA_HOST_COMPILER=g++
#   -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_HOST_COMPILER=clang++
# Use separate build directories when changing compilers. The host compiler
# version must be supported by the installed CUDA Toolkit.
if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    message(FATAL_ERROR
        "Use NVCC as CMAKE_CUDA_COMPILER; GCC or Clang can be selected as CMAKE_CUDA_HOST_COMPILER."
    )
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

find_package(CUDAToolkit 13 REQUIRED)
set(CUFFTDX_ROOT "$ENV{CUFFTDX_ROOT}" CACHE PATH "MathDx installation containing include/cufftdx.hpp")
find_path(CUFFTDX_INCLUDE_DIR cufftdx.hpp
    HINTS "${CUFFTDX_ROOT}"
    PATH_SUFFIXES include
    REQUIRED
)

function(configure_cuda_target target)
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
    if(MSVC)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
        )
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
    cuFFTDx_Fourier_Filter.h
)
configure_cuda_target(fourier_filter_cufftdx)
target_compile_definitions(fourier_filter_cufftdx PRIVATE "$<$<CONFIG:Debug>:_DEBUG>")
target_compile_options(fourier_filter_cufftdx PRIVATE
    "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>"
)
set_target_properties(fourier_filter_cufftdx PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib/$<CONFIG>"
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib/$<CONFIG>"
)
if(WIN32)
    # Match the paths already used by matlab_test.m and the Visual Studio project.
    set_target_properties(fourier_filter_cufftdx PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/x64/$<CONFIG>"
    )
endif()

option(BUILD_BENCHMARK "Build the cuFFTDx configuration sweep executable" OFF)
if(BUILD_BENCHMARK)
    # bench.cu includes the root implementation; do not compile it a second time.
    add_executable(bench bench/bench.cu)
    configure_cuda_target(bench)
    # The benchmark passes nullptr for imaginary output, even in a Debug build.
    target_compile_options(bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-U_DEBUG>"
    )
    if(MSVC)
        target_compile_options(bench PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/U_DEBUG>"
        )
    endif()
    set_target_properties(bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin/$<CONFIG>"
    )
endif()
