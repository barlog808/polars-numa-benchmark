#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/results}"

if ! command -v lstopo &> /dev/null; then
    echo "lstopo could not be found. Please install hwloc to capture the system topology."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
lstopo --output-format png "$OUTPUT_DIR/topology.png"
echo "Topology saved to $OUTPUT_DIR/topology.png"
