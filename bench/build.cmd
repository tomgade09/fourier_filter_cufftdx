@echo off
setlocal
rem Optional first argument: MathDx installation root.
set "MATHDX_ROOT=%~1"
if not defined MATHDX_ROOT set "MATHDX_ROOT=%CUFFTDX_ROOT%"
if not defined MATHDX_ROOT set "MATHDX_ROOT=C:\Users\Tom\opt\nvidia-mathdx-26.10.0-cuda13"
if not exist "%MATHDX_ROOT%\include\cufftdx.hpp" (
    echo ERROR: Pass the MathDx installation root as the first argument.
    exit /b 1
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo ERROR: Visual Studio Installer vswhere.exe was not found.
    exit /b 1
)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "BENCH_VS=%%i"
if not defined BENCH_VS (
    echo ERROR: Visual Studio C++ tools were not found.
    exit /b 1
)
call "%BENCH_VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

set "BENCH_NVCC=nvcc.exe"
if defined CUDA_PATH set "BENCH_NVCC=%CUDA_PATH%\bin\nvcc.exe"
rem Keep all generated files outside the source-only bench folder.
set "BENCH_OUT=%~dp0..\build\bench"
if not exist "%BENCH_OUT%" mkdir "%BENCH_OUT%"
if not exist "%BENCH_OUT%" exit /b 1
pushd "%BENCH_OUT%"
if errorlevel 1 exit /b 1
"%BENCH_NVCC%" -O3 -std=c++20 -arch=sm_120 -I"%MATHDX_ROOT%\include" -Xcompiler "/Zc:__cplusplus /Zc:preprocessor /O2" "%~dp0bench.cu" -lcufft -o bench.exe
set "BENCH_EXIT=%ERRORLEVEL%"
popd
if not "%BENCH_EXIT%"=="0" exit /b %BENCH_EXIT%
echo Built "%BENCH_OUT%\bench.exe"
exit /b 0
