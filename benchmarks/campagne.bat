@echo off
REM ========================================================
REM  Script : campagne.bat
REM  Description : Lance les benchmarks pour chaque implementation passee
REM                en argument, stocke les resultats dans un dossier dedie
REM                et execute l'analyse Python associee.
REM  Usage : campagne.bat reference scalar_double naive_scalar_float ...
REM ========================================================

setlocal enabledelayedexpansion
set "SCRIPT_DIR=%~dp0"
set "BUILD_DIR=%SCRIPT_DIR%.."
set "BENCH_EXE=%BUILD_DIR%\stencil_bench.exe"
set "BENCH_RESULTS_ROOT=%BUILD_DIR%\bench_results"
set "ANALYZE_SCRIPT_SRC=%BUILD_DIR%\tools\analyse_single_benchmark.py"
set "ANALYZE_SCRIPT_DST=%SCRIPT_DIR%\analyse_single_benchmark.py"

REM Trouver Python
for %%P in (python.exe python3.exe) do (
    where %%P >nul 2>nul && set "PYTHON_BIN=%%P" && goto foundPython
)
echo Python3 introuvable.
exit /b 1
:foundPython

if not exist "%BENCH_EXE%" (
    echo Erreur : executable non trouve : %BENCH_EXE%
    exit /b 1
)

if "%~1"=="" (
    echo Usage: %~nx0 implementation1 [implementation2 ...]
    exit /b 1
)

mkdir "%BENCH_RESULTS_ROOT%" 2>nul
mkdir "%SCRIPT_DIR%" 2>nul
copy "%ANALYZE_SCRIPT_SRC%" "%ANALYZE_SCRIPT_DST%" >nul

REM === Boucle sur les implementations ===
:loop
if "%~1"=="" goto endloop

set "IMPL=%~1"
echo ============================================
echo Benchmark : %IMPL%
echo ============================================

set "RESULT_DIR=%BENCH_RESULTS_ROOT%\%IMPL%"
mkdir "%RESULT_DIR%" 2>nul

set "CSV_OUT=%RESULT_DIR%\stencil_bench.csv"

echo Execution : %BENCH_EXE% %IMPL%
"%BENCH_EXE%" %IMPL% ^
    --benchmark_repetitions=3 ^
    --benchmark_report_aggregates_only=true ^
    --benchmark_enable_random_interleaving=true ^
    --benchmark_out="%CSV_OUT%" ^
    --benchmark_out_format=csv

echo Resultat CSV : %CSV_OUT%
echo --------------------------------------------
echo Analyse du benchmark : %CSV_OUT%
echo --------------------------------------------

"%PYTHON_BIN%" "%ANALYZE_SCRIPT_DST%" "%CSV_OUT%"

shift
goto loop
:endloop

echo ============================================
echo Campagne terminee. Resultats : %BENCH_RESULTS_ROOT%
echo ============================================

endlocal
