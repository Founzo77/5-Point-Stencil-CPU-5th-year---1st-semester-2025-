#!/usr/bin/env bash

set -e  # Stop on error

############################################################
#  Function : campagne_compilateur
# ----------------------------------------------------------
#  $1 = output directory
#  $2 = C compiler
#  $3 = C++ compiler
#  $4... = environment scripts to source (optional)
############################################################
campagne_compilateur() {

    local OUTDIR="$1"
    local C_COMP="$2"
    local CXX_COMP="$3"
    shift 3

    echo ""
    echo "======================================"
    echo "   Reset environment for $OUTDIR"
    echo "======================================"

    # Isolating environment using a subshell
    (
        # Execute environment scripts passed as arguments
        for env_script in "$@"; do
            echo "Calling environment script: $env_script"
            source "$env_script"
        done

        # Ensure output directory exists
        mkdir -p "$OUTDIR"
        cd "$OUTDIR"

        # Configure & build with CMake
        cmake -G "Ninja" \
            -DCONFIG_COMPILER=aggressive \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER="$C_COMP" \
            -DCMAKE_CXX_COMPILER="$CXX_COMP" \
            ../..

        cmake --build . --parallel

        # Benchmarks
        BENCHS=(
            naive_scalar_double
            naive_scalar_float
            vectorized_scalar_float
            naive_scalar_native_fp16
        )

        for bench in "${BENCHS[@]}"; do
            echo "----------------------------------------"
            echo "Running benchmark: $bench"
            echo "----------------------------------------"

            tools/campagne.sh "$bench"

            # Auto-detect correct benchmark output directory
            if [[ -f "bench_result/$bench/stencil_bench.csv" ]]; then
                CSV="bench_result/$bench/stencil_bench.csv"
            else
                CSV="bench_results/$bench/stencil_bench.csv"
            fi

            python3 tools/analyse_single_benchmark.py "$CSV"
        done
    )
}

############################################################
#   Campaign : LLVM (clang)
############################################################

campagne_compilateur \
    "out_compilers/llvm_linux" \
    "clang" \
    "clang++"

############################################################
#   Campaign : GCC
############################################################

campagne_compilateur \
    "out_compilers/gcc" \
    "gcc" \
    "g++"

