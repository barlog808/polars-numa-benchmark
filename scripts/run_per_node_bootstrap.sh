#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BENCH_SCRIPT="$REPO_ROOT/src/benchmarks/bootstrap_numa_latency.py"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/results}"
mkdir -p "$OUTPUT_DIR"

NUMA_NODES="${NUMA_NODES:-0 1 2 3 4 5 6 7}"
SIZES_GB="${SIZES_GB:-1 3 5}"
CSV_FILE="$OUTPUT_DIR/per_node_bootstrap_results.csv"

echo "numa_node,size_gb,t_join_mean,t_join_ci_inf,t_join_ci_sup,t_groupby_mean,t_groupby_ci_inf,t_groupby_ci_sup" > "$CSV_FILE"

for numa in $NUMA_NODES; do
    echo "Benchmarking NUMA node $numa..."

    for gb in $SIZES_GB; do
        echo "  -> Size ${gb} GB (10 iterations + 1000-sample bootstrap)..."
        OUTPUT=$(numactl --cpubind="$numa" --membind="$numa" "$PYTHON" "$BENCH_SCRIPT" "$gb")
        echo "$numa,$gb,$OUTPUT" >> "$CSV_FILE"
    done
done

echo "Done! Results saved to: $CSV_FILE"
