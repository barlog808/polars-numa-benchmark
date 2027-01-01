#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python3}"
EAGER_SCRIPT="$REPO_ROOT/src/benchmarks/engine_eager.py"
LAZY_SCRIPT="$REPO_ROOT/src/benchmarks/engine_lazy.py"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/results}"
mkdir -p "$OUTPUT_DIR"

RUNS="${RUNS:-10}"
TOTAL_THREADS="${TOTAL_THREADS:-32}"
PIN_THREADS="${PIN_THREADS:-4}"
REMOTE_NODE="${REMOTE_NODE:-7}"
SIZES=(10000000 20000000 30000000 40000000)
CSV_FILE="$OUTPUT_DIR/results_eager_vs_lazy.csv"

echo "Size,Mode,Pinning,Run,T_Join,T_GroupBy,T_Total" > "$CSV_FILE"
echo "Starting Eager vs Lazy NUMA benchmark..."

run_test() {
    local mode=$1
    local pin_name=$2
    local cmd=$3
    local max_t=$4

    export POLARS_MAX_THREADS=$max_t
    export RAYON_NUM_THREADS=$max_t
    export TOKIO_WORKER_THREADS=$max_t

    sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true

    RES=$(eval "$cmd" 2>/dev/null)

    if [ -z "$RES" ]; then
        echo "    -> Crash (OOM)"
        return
    fi

    T_JOIN=$(echo "$RES" | cut -d',' -f1)
    T_GRP=$(echo "$RES" | cut -d',' -f2)
    T_TOT=$(echo "$T_JOIN + $T_GRP" | bc)

    echo "$SIZE,$mode,$pin_name,$i,$T_JOIN,$T_GRP,$T_TOT" >> "$CSV_FILE"
}

for SIZE in "${SIZES[@]}"; do
    echo "========================================="
    echo "Testing with $SIZE rows..."

    for i in $(seq 1 "$RUNS"); do
        echo "  Run $i/$RUNS..."

        run_test "Eager" "Unpinned" "\"$PYTHON\" \"$EAGER_SCRIPT\" $SIZE" "$TOTAL_THREADS"
        run_test "Eager" "Pin_0_0" "numactl --cpunodebind=0 --membind=0 \"$PYTHON\" \"$EAGER_SCRIPT\" $SIZE" "$PIN_THREADS"
        run_test "Eager" "Pin_0_${REMOTE_NODE}" "numactl --cpunodebind=0 --membind=${REMOTE_NODE} \"$PYTHON\" \"$EAGER_SCRIPT\" $SIZE" "$PIN_THREADS"

        run_test "Lazy" "Unpinned" "\"$PYTHON\" \"$LAZY_SCRIPT\" $SIZE" "$TOTAL_THREADS"
        run_test "Lazy" "Pin_0_0" "numactl --cpunodebind=0 --membind=0 \"$PYTHON\" \"$LAZY_SCRIPT\" $SIZE" "$PIN_THREADS"
        run_test "Lazy" "Pin_0_${REMOTE_NODE}" "numactl --cpunodebind=0 --membind=${REMOTE_NODE} \"$PYTHON\" \"$LAZY_SCRIPT\" $SIZE" "$PIN_THREADS"
    done
done

echo "Done! Results saved to: $CSV_FILE"
