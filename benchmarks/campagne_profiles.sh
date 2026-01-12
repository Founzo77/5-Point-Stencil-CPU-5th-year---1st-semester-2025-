#!/usr/bin/env bash

set -e  # stop on error

############################################################
#  Function : campagne_profile
# ----------------------------------------------------------
#  $1 = base output directory
#  $2 = C compiler
#  $3 = C++ compiler
#  $4... = environment scripts to source
############################################################
campagne_profile() {

    local OUTDIR="$1"
    local C_COMP="$2"
    local CXX_COMP="$3"
    shift 3

    echo ""
    echo "==========================================="
    echo "   Resetting environment for $OUTDIR"
    echo "==========================================="

    # Each campaign runs in a subshell to isolate environment
    (
        # Execute all environment scripts
        for env_script in "$@"; do
            echo "Calling environment script: $env_script"
            # Linux equivalent to call … is source
            source "$env_script"
        done

        # Optimization profiles
        PROFILES=(
            not_optimized
            medium_optimization
            fast_optimization
            aggressive_optimization
            cmake_release
        )

        for profile in "${PROFILES[@]}"; do

            echo "----------------------------------------"
            echo "Building profile $profile for $OUTDIR"
            echo "----------------------------------------"

            CURDIR="$OUTDIR/$profile"

            mkdir -p "$CURDIR"
            cd "$CURDIR"

            CONFIG_NAME="$profile"
            if [[ "$profile" == "cmake_release" ]]; then
                CONFIG_NAME="none"
            fi

            cmake -G "Ninja" \
                -DCMAKE_C_COMPILER="$C_COMP" \
                -DCMAKE_CXX_COMPILER="$CXX_COMP" \
                -DCONFIG_COMPILER="$CONFIG_NAME" \
                -DCMAKE_BUILD_TYPE=Release \
                ../../..

            cmake --build . --parallel

            tools/campagne.sh naive_scalar_double
            python3 tools/analyse_single_benchmark.py bench_results/naive_scalar_double/stencil_bench.csv

        done
    )
}

############################################################
# GCC CAMPAIGN
############################################################

campagne_profile \
    "out_profiles/gcc" \
    "gcc" \
    "g++"

