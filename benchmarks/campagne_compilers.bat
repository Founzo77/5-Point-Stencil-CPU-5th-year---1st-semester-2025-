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

if not exist "%OUTDIR%" mkdir "%OUTDIR%"
cd /d "%OUTDIR%"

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

if not exist "%OUTDIR%" mkdir "%OUTDIR%"
cd /d "%OUTDIR%"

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

if not exist "%OUTDIR%" mkdir "%OUTDIR%"
cd /d "%OUTDIR%"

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



endlocal
