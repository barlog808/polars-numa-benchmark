#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BENCH_SCRIPT="$REPO_ROOT/src/benchmarks/numa_sweep_benchmark.py"

OP="${OP:-grpby}"
MEMBIND="${MEMBIND:-0}"
START_CORE="${START_CORE:-1}"
L3_MB="${L3_MB:-32.0}"
MIN_MO="${MIN_MO:-200}"
MAX_MO="${MAX_MO:-8000}"
STEP_MO="${STEP_MO:-200}"
THREADS_LIST="${THREADS_LIST:-1 2 3 4}"

for t in $THREADS_LIST; do
    if [ "$t" -eq 1 ]; then
        cores="$START_CORE"
    else
        end_core=$((START_CORE + t - 1))
        cores="${START_CORE}-${end_core}"
    fi

    echo "================================================="
    echo "Running NUMA sweep (CPU $cores -> RAM node $MEMBIND) | $t thread(s)"
    echo "================================================="

    "$PYTHON" "$BENCH_SCRIPT" \
        --mode numa \
        --physcpubind "$cores" \
        --start_core "$START_CORE" \
        --membind "$MEMBIND" \
        --op "$OP" \
        --l3 "$L3_MB" \
        --min_mo "$MIN_MO" --max_mo "$MAX_MO" --step_mo "$STEP_MO" \
        --threads "$t"
done
