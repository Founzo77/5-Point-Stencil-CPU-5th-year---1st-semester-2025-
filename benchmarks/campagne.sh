#!/usr/bin/env bash
# ========================================================
#  Script : campagne.sh
#  Description : Lance les benchmarks pour chaque implementation passee
#                en argument, stocke les resultats dans un dossier dedie
#                et execute l'analyse Python associee.
#  Usage : ./campagne.sh reference scalar_double naive_scalar_float ...
# ========================================================

set -e  # Arrêt en cas d’erreur

# --- Repertoires relatifs a la build ---
SCRIPT_DIR="$(dirname "$0")"
BUILD_DIR="$(realpath "$SCRIPT_DIR/..")"
BENCH_EXE="${BUILD_DIR}/stencil_bench"
BENCH_RESULTS_ROOT="${BUILD_DIR}/bench_results"
ANALYZE_SCRIPT_SRC="$(realpath "${BUILD_DIR}/tools/analyse_single_benchmark.py")"
ANALYZE_SCRIPT_DST="${SCRIPT_DIR}/analyse_single_benchmark.py"
PYTHON_BIN="$(command -v python3 || command -v python)"

# --- Verifications ---
if [[ ! -x "$BENCH_EXE" ]]; then
  echo "Erreur : executable non trouve : $BENCH_EXE"
  exit 1
fi

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 implementation1 [implementation2 ...]"
  exit 1
fi

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Python3 introuvable."
  exit 1
fi

# --- Copie du script Python d’analyse ---
mkdir -p "$(dirname "$ANALYZE_SCRIPT_DST")"
#cp "$ANALYZE_SCRIPT_SRC" "$ANALYZE_SCRIPT_DST"

# --- Boucle sur les implementations ---
for impl in "$@"; do
    echo "============================================"
    echo "Benchmark : $impl"
    echo "============================================"

    RESULT_DIR="${BENCH_RESULTS_ROOT}/${impl}"
    mkdir -p "$RESULT_DIR"

    CSV_OUT="${RESULT_DIR}/stencil_bench.csv"

    echo "Execution : $BENCH_EXE $impl"
    "$BENCH_EXE" "$impl" \
        --benchmark_repetitions=3 \
        --benchmark_report_aggregates_only=true \
        --benchmark_enable_random_interleaving=true \
        --benchmark_out="$CSV_OUT" \
        --benchmark_out_format=csv

    echo "Resultat CSV : $CSV_OUT"

    echo "--------------------------------------------"
    echo "Analyse du benchmark : $CSV_OUT"
    echo "--------------------------------------------"

    "$PYTHON_BIN" "$ANALYZE_SCRIPT_DST" "$CSV_OUT"
done

echo "============================================"
echo "Campagne terminee. Resultats : $BENCH_RESULTS_ROOT"
echo "============================================"
