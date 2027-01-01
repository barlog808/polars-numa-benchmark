import argparse
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import polars as pl
from analysis.plots import OUTPUT_DIR
from benchmarks.polars_contention_worker import TARGET_SIZES_KB

WORKER_SCRIPT = str(Path(__file__).resolve().parent / "polars_contention_worker.py")

# Setup logging
LOG = logging.getLogger(__name__)
LOG.setLevel(logging.DEBUG)
console_handler = logging.StreamHandler()
formatter = logging.Formatter("%(levelname)s | %(tag)s | %(message)s")
console_handler.setFormatter(formatter)
LOG.addHandler(console_handler)
# Prevent my logger's messages from bubbling up to the root logger (fcuks up mathplotlib)
LOG.propagate = False

perf_process = None
benchmark_proc_pid = None
pyspy_process = None
perf_stderr_output = ""  # current run
perf_stderr_all = []  # Global variable to store perf output after it terminates, all runs
current_run_context = (
    "default"  # Global variable to dynamically name py-spy output files
)

SPY = False

EVENTS_2_FIELDS = {
    "cycles": "cycles",
    "instructions": "instructions",
    "L1-dcache-load-misses": "L1_misses",
    "l2_cache_req_stat.ls_rd_blk_c": "L2_misses",
    "dTLB-load-misses": "TLB_misses",
    "cache-misses": "cache_misses",
    "cache-references": "cache_references",
}
# LLC-load-misses


def start_perf_monitoring(signum, frame):
    global perf_process, pyspy_process, benchmark_proc_pid, current_run_context
    if benchmark_proc_pid is not None:
        if perf_process is None:
            events = [event for event in EVENTS_2_FIELDS.keys()]

            # metrics = ["tma_info_inst_mix_iparith_avx256"]

            perf_cmd = [
                "perf",
                "stat",
                "-e",
                ",".join(events),
                # "-M",
                # ",".join(metrics),
                "-p",
                str(benchmark_proc_pid),
                "-x",
                "|",
            ]

            LOG.debug(
                "Starting perf monitoring for PID %d",
                benchmark_proc_pid,
                extra={"tag": "SIGNALS"},
            )
            LOG.debug("Perf command: %s", " ".join(perf_cmd), extra={"tag": "SIGNALS"})
            perf_process = subprocess.Popen(perf_cmd, stderr=subprocess.PIPE, text=True)
        else:
            LOG.warning(
                "Cannot start perf monitoring: perf_process is already running",
                extra={"tag": "SIGNALS"},
            )

        if SPY:
            if pyspy_process is None:
                svg_path = os.path.join(
                    OUTPUT_DIR, f"flamegraph_{current_run_context}.svg"
                )
                pyspy_cmd = [
                    "py-spy",
                    "record",
                    "-o",
                    svg_path,
                    "--pid",
                    str(benchmark_proc_pid),
                    "--rate",
                    "100",
                    "--subprocesses",
                    "--native",
                ]

                LOG.debug(
                    "Py-spy command: %s", " ".join(pyspy_cmd), extra={"tag": "SIGNALS"}
                )
                pyspy_process = subprocess.Popen(
                    pyspy_cmd, stderr=subprocess.PIPE, text=True
                )
            else:
                LOG.warning(
                    "Cannot start py-spy monitoring: pyspy_process is already running",
                    extra={"tag": "SIGNALS"},
                )


def stop_perf_monitoring(signum, frame):
    global perf_process, pyspy_process, perf_stderr_output

    if perf_process is not None:
        LOG.debug("Stopping perf monitoring", extra={"tag": "SIGNALS"})
        perf_process.send_signal(signal.SIGINT)
        _, perf_stderr_output = perf_process.communicate()
        perf_stderr_all.append(perf_stderr_output)  # Store the output for later use
        # log last line of output
        last_line = (
            perf_stderr_output.strip().splitlines()[-1]
            if perf_stderr_output
            else "No output captured"
        )
        LOG.debug("Perf output last line: %s", last_line, extra={"tag": "SIGNALS"})
        perf_process = None
    else:
        LOG.warning(
            "Cannot stop perf monitoring: perf_process is not running",
            extra={"tag": "SIGNALS"},
        )

    if SPY:
        if pyspy_process is not None:
            LOG.debug("Stopping py-spy monitoring", extra={"tag": "SIGNALS"})

            pyspy_process.send_signal(signal.SIGINT)
            pyspy_stdout, pyspy_stderr = (
                pyspy_process.communicate()
            )  # Wait for py-spy to finalize and write the SVG
            # log last line of output
            last_line = (
                pyspy_stderr.strip().splitlines()[-1]
                if pyspy_stderr
                else "No output captured"
            )
            LOG.debug("Py-spy err last line: %s", last_line, extra={"tag": "SIGNALS"})
            last_line = (
                pyspy_stdout.strip().splitlines()[-1]
                if pyspy_stdout
                else "No output captured"
            )
            LOG.debug("Py-spy out last line: %s", last_line, extra={"tag": "SIGNALS"})

            pyspy_process = None
        else:
            LOG.warning(
                "Cannot stop py-spy monitoring: pyspy_process is not running",
                extra={"tag": "SIGNALS"},
            )


def run_perf(
    size_val: int,
    unit="kb",
    threads: int = 1,
    strategy: str = "pinned",
) -> list[dict]:
    """Runs perf and collects hardware metrics while benchmarking polars dataframe"""

    global benchmark_proc_pid, perf_stderr_all, current_run_context
    current_run_context = f"{strategy}_{size_val}{unit}"
    perf_stderr_all = []  # Reset for the current run

    if size_val < 1024 * 1024:  # kb
        print_size = f"{size_val}Kb"
    elif size_val < 1024 * 1024 * 1024:  # mb
        print_size = f"{int(size_val / 1024)}Mb"
    else:  # gb
        print_size = f"{int(size_val / (1024 * 1024))}Gb"

    cpu_node = "0"
    sc = "0"

    # Strategy mapping (override via CLI or environment if needed)
    if strategy == "numa0":
        cpu_node = "0"
    elif strategy == "numa7":
        cpu_node = "7"
        sc = os.environ.get("REMOTE_START_CORE", "28")

    cmd = [
        "numactl",
        "--membind=0",
        f"--cpunodebind={cpu_node}",
        sys.executable,
        WORKER_SCRIPT,
        "--size_kb",
        str(size_val) if unit == "kb" else str(size_val * 1024),
        "-t",
        str(threads),
        "-s",
        "--pin",
        "-sc",
        sc,
    ]

    # LOG.debug("Running command: %s", " ".join(cmd), extra={'tag': 'PERF_BENCHMARK'})
    LOG.info(
        "Threads: %d with %s", threads, print_size, extra={"tag": "PERF_BENCHMARK"}
    )
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    benchmark_proc_pid = proc.pid

    # asserting stdout as not None for pyright complains lol
    assert type(proc) is subprocess.Popen, (
        f"Expected proc to be a subprocess.Popen instance, got {type(proc)} instead"
    )
    assert proc.stdout is not None, "Failed to start benchmark process"

    # Print output in real-time from benchmark script
    captured_stdout_lines = []
    # Read output line-by-line as the process runs
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(f"worker -> {line}")
        sys.stdout.flush()
        if line.startswith("PRINT:"):
            captured_stdout_lines.append(line)

    proc.wait()

    # Failsafe: if worker crashed before sending SIGUSR2, clean up perf
    global perf_process, pyspy_process
    if (perf_process and perf_process.poll() is None) or (
        pyspy_process and pyspy_process.poll() is None
    ):
        stop_perf_monitoring(None, None)

    all_runs = []

    fields = {
        "pattern": f"{strategy}_{print_size}",
        "run": 0,
        "strategy": strategy,
        "size_kb": size_val,
        "threads": threads,
        "time_ns": 0,
    }

    # add fields to metrics for each event in EVENTS_2_FIELDS
    for f in EVENTS_2_FIELDS.values():
        fields[f] = 0

    time_ns_array = []

    # -------- PARSING --------
    for line in captured_stdout_lines:
        line = line.strip()
        # Format : "Seq Read ... | BW: 25.4 GB/s | Lat: 0.31 ns (Min: 0.15, Max: 0.45)"
        if "|" in line:
            """
            parts = line.split("|")
            for part in parts:
                part = part.strip()

                if "BW:" in part:
                    # Extraction : "BW: 25.4 GB/s" → 25.4
                    # ops = float(part.split(":")[1].replace("GB/s", "").strip())
                    bw_str = part.split(":")[1].replace("GB/s", "").strip()
                    fields["ops_or_bw"] = float(bw_str)

                elif "IOPS:" in part:
                    # Extraction : "IOPS: 346801487" → 346801487
                    iops_str = part.split(":")[1].strip()
                    fields["ops_or_bw"] = float(iops_str)

                elif "Lat:" in part:
                    # Extraction : "Lat: 0.31 ns (Min: 0.15, Max: 0.45)" → 0.31
                    lat_str = part.split(":")[1].strip().split(" ")[0]
                    fields["mean_lat_ns"] = float(lat_str)
            """
            pass
        elif "Time_ns:" in line:
            # get array ['1788390.3700', ...]
            time_str = (
                line.split(":")[2]
                .strip()
                .replace("[", "")
                .replace("]", "")
                .replace("'", "")
            )
            time_values = time_str.split(",")
            # convert to float and store in metrics
            time_ns_array = [float(t.strip()) for t in time_values]

    # -------- PERF EXTRACTION (Stderr) --------

    for i, run in enumerate(perf_stderr_all):
        fields["run"] = i + 1
        fields["time_ns"] = time_ns_array[i] if i < len(time_ns_array) else 0

        for line in run.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 3:
                continue

            try:
                # Format perf : "12345|<not counted>|cycles"
                val_str = parts[0].replace(",", "").replace(" ", "")
                if not val_str or val_str == "<not":
                    continue

                val = int(float(val_str))
                event = parts[2]
                # metric = parts[6] if len(parts) > 6 else ""

                for event_name, field_name in EVENTS_2_FIELDS.items():
                    if event_name in event:
                        fields[field_name] = val
                        break

            except ValueError:
                continue
        all_runs.append(fields.copy())

    # Calcul IPC
    fields["IPC"] = (
        fields["instructions"] / fields["cycles"] if fields["cycles"] > 0 else 0
    )

    LOG.info("OK (IPC: %f)", fields["IPC"], extra={"tag": "PERF_BENCHMARK"})

    return all_runs


if __name__ == "__main__":
    args = argparse.ArgumentParser(
        description="Benchmarking Polar's DataFrame multithreading operations."
    )
    args.add_argument(
        "--threads", "-t", type=int, default=4, help="Number of threads to use"
    )
    args.add_argument(
        "--spy", action="store_true", help="Whether to use pyspy on the subprocess"
    )
    args.add_argument(
        "--strategies",
        nargs="+",
        default=["numa0", "numa7"],
        help="strategy's names to benchmark, select 2",
    )
    args = args.parse_args()

    SPY = args.spy

    LOG.debug("Parent PID: %d", os.getppid(), extra={"tag": "SETUP"})
    # LOG.debug("Polars threads: %s", os.environ.get("POLARS_MAX_THREADS"), extra={'tag': 'SETUP'})

    signal.signal(signal.SIGUSR1, start_perf_monitoring)
    signal.signal(signal.SIGUSR2, stop_perf_monitoring)

    # result array
    results: list[dict] = []

    for thread in range(1, args.threads + 1):
        LOG.info(
            "============== STARTING RUN %d/%d ==============",
            thread,
            args.threads,
            extra={"tag": "PERF_BENCHMARK"},
        )
        for size_kb in TARGET_SIZES_KB:
            LOG.info("Running: size_kb=%d", size_kb, extra={"tag": "PERF_BENCHMARK"})
            for strategy in args.strategies:
                LOG.info(
                    "Running strategy: %s",
                    strategy,
                    extra={"tag": "PERF_BENCHMARK"},
                )
                # concatenate all results
                results += run_perf(
                    size_val=size_kb, unit="kb", threads=thread, strategy=strategy
                )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pl.DataFrame(results)
    out_csv = os.path.join(
        OUTPUT_DIR, f"perf_{args.strategies[0]}_{args.strategies[1]}.csv"
    )
    df.write_csv(out_csv)

    LOG.info(
        "Benchmarking completed. Results saved to %s",
        out_csv,
        extra={"tag": "PERF_BENCHMARK"},
    )

    LOG.debug("DataFrame content:\n%s", df, extra={"tag": "PERF_BENCHMARK"})
