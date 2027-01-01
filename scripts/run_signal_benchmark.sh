#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python3}"
WORKLOAD_SCRIPT="$REPO_ROOT/src/benchmarks/signal_workload.py"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/results}"
mkdir -p "$OUTPUT_DIR"

OP="all"
MAX_SIZE=1000
STEP=200
RUNS=10
MODE="numa"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --op) OP="$2"; shift ;;
        --max-size) MAX_SIZE="$2"; shift ;;
        --step) STEP="$2"; shift ;;
        --runs) RUNS="$2"; shift ;;
        --mode) MODE="$2"; shift ;;
        --output-dir) OUTPUT_DIR="$2"; mkdir -p "$OUTPUT_DIR"; shift ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

if [ "$OP" == "all" ]; then
    OPS=("join" "groupby")
else
    OPS=("$OP")
fi

MACHINE="${MACHINE_LABEL:-$(hostname -s)}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
CSV_FILE="$OUTPUT_DIR/NUMABench_Level2-Master_${MACHINE}_Mode-${MODE}_${TIMESTAMP}.csv"
STAT_LOG="$OUTPUT_DIR/perf_stat_$$.log"

echo "Machine,Mode,Operation,Size_MB,Execution_Time_Sec,IPC,LLC_Misses,LLC_Refs,Branch_Misses" > "$CSV_FILE"
echo "Starting Level 2 (SIGUSR1/SIGUSR2) | Machine: $MACHINE | Mode: $MODE"

start_perf() {
    sudo perf stat -e instructions,cpu-cycles,cache-misses,cache-references,branch-misses -p "$PY_PID" -o "$STAT_LOG" 2>/dev/null &
    PERF_PID=$!
}

stop_perf_and_extract() {
    sudo kill -SIGINT "$PERF_PID" 2>/dev/null
    wait "$PERF_PID" 2>/dev/null

    CYCLES=$(grep -E -m 1 "cpu-cycles|cycles" "$STAT_LOG" | awk '{print $1}' | tr -d '.,')
    INSTRUCTIONS=$(grep -E -m 1 "instructions" "$STAT_LOG" | awk '{print $1}' | tr -d '.,')
    IPC=$(awk -v instr="$INSTRUCTIONS" -v cyc="$CYCLES" 'BEGIN { if (cyc > 0) printf "%.2f", instr/cyc; else print "0" }')

    TIME=$(grep -m 1 "seconds time elapsed" "$STAT_LOG" | awk '{print $1}' | tr ',' '.')
    MISSES=$(grep -E -m 1 "cache-misses" "$STAT_LOG" | awk '{print $1}' | tr -d '.,')
    REFS=$(grep -E -m 1 "cache-references" "$STAT_LOG" | awk '{print $1}' | tr -d '.,')
    BMISSES=$(grep -E -m 1 "branch-misses" "$STAT_LOG" | awk '{print $1}' | tr -d '.,')

    TIME=${TIME:-0}
    IPC=${IPC:-0}
    MISSES=${MISSES:-0}
    REFS=${REFS:-0}
    BMISSES=${BMISSES:-0}

    OP_UPPER=$(echo "$CURRENT_OP" | tr '[:lower:]' '[:upper:]')
    echo "$MACHINE,$MODE,$OP_UPPER,$CURRENT_SIZE,$TIME,$IPC,$MISSES,$REFS,$BMISSES" >> "$CSV_FILE"
    echo "      -> Run $CURRENT_RUN/$RUNS : ${TIME}s"

    CURRENT_RUN=$((CURRENT_RUN + 1))
}

trap 'start_perf' SIGUSR1
trap 'stop_perf_and_extract' SIGUSR2

for SIZE in $(seq "$STEP" "$STEP" "$MAX_SIZE"); do
    for CURRENT_OP in "${OPS[@]}"; do
        echo "Loading Data for $CURRENT_OP at ${SIZE}MB..."

        CURRENT_SIZE=$SIZE
        CURRENT_RUN=1

        "$PYTHON" "$WORKLOAD_SCRIPT" --op "$CURRENT_OP" --size-mb "$SIZE" --runs "$RUNS" &
        PY_PID=$!

        while kill -0 "$PY_PID" 2>/dev/null; do
            wait "$PY_PID" 2>/dev/null
        done

        echo "Finished $CURRENT_OP at ${SIZE}MB."
    done
done

rm -f "$STAT_LOG"
echo "All Done! Clean data saved to: $CSV_FILE"
