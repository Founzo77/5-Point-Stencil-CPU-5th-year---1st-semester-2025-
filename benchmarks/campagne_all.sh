#!/usr/bin/env bash
set -euo pipefail

ROOT="$(pwd)"

########################################
# Fonction générique pour un profil
########################################
run_profile() {
    local OUTDIR="$1"
    local COMPILER_C="$2"
    local COMPILER_CXX="$3"
    local PROFILE="$4"
    local CONFIG="$5"
    shift 5
    local CAMPAIGNS=("$@")

    local CURDIR="${OUTDIR}/${PROFILE}"
    mkdir -p "${CURDIR}"
    cd "${CURDIR}"

    cmake -G "Ninja" \
        -DCMAKE_C_COMPILER="${COMPILER_C}" \
        -DCMAKE_CXX_COMPILER="${COMPILER_CXX}" \
        -DCONFIG_COMPILER="${CONFIG}" \
        -DCMAKE_BUILD_TYPE=Release \
        "${ROOT}"

    cmake --build . --parallel

    for C in "${CAMPAIGNS[@]}"; do
        bash "tools/campagne.sh" "$C"
    done

    cd "${ROOT}"
}

########################################
# GCC CAMPAIGN
########################################

echo "==========================================="
echo " GCC CAMPAIGN"
echo "==========================================="

OUTDIR="out_profiles/gcc_linux"
C_COMP="gcc"
CXX_COMP="g++"

run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "not_optimized" "not_optimized" "naive_scalar_double"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "medium_optimization" "medium" "naive_scalar_double"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "fast_optimization" "fast" "naive_scalar_double"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "aggressive_optimization" "aggressive" "naive_scalar_double" "naive_scalar_float" "aligned_scalar_float" "naive_scalar_native_fp16"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "cmake_release" "none" "naive_scalar_double"

########################################
# LLVM CLANG CAMPAIGN
########################################

echo "==========================================="
echo " LLVM CLANG-CL CAMPAIGN"
echo "==========================================="

OUTDIR="out_profiles/llvm_linux"
C_COMP="clang"
CXX_COMP="clang++"

run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "not_optimized" "not_optimized" "naive_scalar_double"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "medium_optimization" "medium" "naive_scalar_double"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "fast_optimization" "fast" "naive_scalar_double"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "aggressive_optimization" "aggressive" "naive_scalar_double" "naive_scalar_float" "aligned_scalar_float" "naive_scalar_native_fp16"
run_profile "$OUTDIR" "$C_COMP" "$CXX_COMP" "cmake_release" "none" "naive_scalar_double"

echo "===== FIN DE LA CAMPAGNE ====="
