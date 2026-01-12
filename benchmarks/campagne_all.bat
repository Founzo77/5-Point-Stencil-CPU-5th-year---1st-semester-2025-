@echo on
setlocal enabledelayedexpansion

set ROOT=%CD%

REM =========================================================
REM   LLVM CLANG-CL CAMPAIGN
REM =========================================================

echo.
echo ===========================================
echo   LLVM CLANG-CL CAMPAIGN
echo ===========================================
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64

set OUTDIR=out_profiles/llvm_windows
set C_COMP=clang-cl
set CXX_COMP=clang-cl


REM ---------- PROFILE not_optimized ----------
set CURDIR=%OUTDIR%/not_optimized
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=not_optimized ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_LINKER=lld-link ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE medium_optimization ----------
set CURDIR=%OUTDIR%/medium_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=medium ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_LINKER=lld-link ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE fast_optimization ----------
set CURDIR=%OUTDIR%/fast_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=fast ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_LINKER=lld-link ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE aggressive_optimization ----------
set CURDIR=%OUTDIR%/aggressive_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=aggressive ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_LINKER=lld-link ^
    ../../..

cmake --build . --parallel

call tools\campagne.bat naive_scalar_double
call tools\campagne.bat naive_scalar_float
call tools\campagne.bat aligned_scalar_float
call tools\campagne.bat naive_scalar_native_fp16

cd /d %ROOT%


REM ---------- PROFILE cmake_release ----------
set CURDIR=%OUTDIR%/cmake_release
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=none ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_LINKER=lld-link ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%






REM =========================================================
REM   MSVC CAMPAIGN
REM =========================================================

echo.
echo ===========================================
echo   MSVC CAMPAIGN
echo ===========================================

set OUTDIR=out_profiles/msvc
set C_COMP=cl
set CXX_COMP=cl


REM ---------- PROFILE not_optimized ----------
set CURDIR=%OUTDIR%/not_optimized
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=not_optimized ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE medium_optimization ----------
set CURDIR=%OUTDIR%/medium_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=medium ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE fast_optimization ----------
set CURDIR=%OUTDIR%/fast_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=fast ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE aggressive_optimization ----------
set CURDIR=%OUTDIR%/aggressive_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=aggressive ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel

call tools\campagne.bat naive_scalar_double
call tools\campagne.bat naive_scalar_float
call tools\campagne.bat aligned_scalar_float
call tools\campagne.bat naive_scalar_native_fp16

cd /d %ROOT%


REM ---------- PROFILE cmake_release ----------
set CURDIR=%OUTDIR%/cmake_release
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=none ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%







REM =========================================================
REM   ICX CAMPAIGN
REM =========================================================

echo.
echo ===========================================
echo   ICX CAMPAIGN
echo ===========================================
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --include-intel-llvm

set OUTDIR=out_profiles/icx_windows
set C_COMP=icx
set CXX_COMP=icx


REM ---------- PROFILE not_optimized ----------
set CURDIR=%OUTDIR%/not_optimized
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=not_optimized ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE medium_optimization ----------
set CURDIR=%OUTDIR%/medium_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=medium ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE fast_optimization ----------
set CURDIR=%OUTDIR%/fast_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=fast ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


REM ---------- PROFILE aggressive_optimization ----------
set CURDIR=%OUTDIR%/aggressive_optimization
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=aggressive ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel

call tools\campagne.bat naive_scalar_double
call tools\campagne.bat naive_scalar_float
call tools\campagne.bat aligned_scalar_float
call tools\campagne.bat naive_scalar_native_fp16

cd /d %ROOT%


REM ---------- PROFILE cmake_release ----------
set CURDIR=%OUTDIR%/cmake_release
if not exist "%CURDIR%" mkdir "%CURDIR%"
cd /d "%CURDIR%"

cmake -G "Ninja" ^
    -DCMAKE_C_COMPILER=%C_COMP% ^
    -DCMAKE_CXX_COMPILER=%CXX_COMP% ^
    -DCONFIG_COMPILER=none ^
    -DCMAKE_BUILD_TYPE=Release ^
    ../../..

cmake --build . --parallel
call tools\campagne.bat naive_scalar_double
cd /d %ROOT%


endlocal
