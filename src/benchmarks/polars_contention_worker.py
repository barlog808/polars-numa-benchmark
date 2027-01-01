"""
This script benchmarks the performance of Polars DataFrame streaming join/groupby operation across a range of target sizes in KB, and returns the results in a dictionary. It generates data based on the specified data type (string or integer) and frame type (DataFrame or LazyFrame), and measures the time taken for the specified operation while accounting for overhead. The results include the minimum, maximum, average time taken, bandwidth, and standard deviation normalized by the size of the DataFrame in KB. The script includes options for calibration cycles, benchmark cycles, target size in KB, and whether to generate plots for the results.

Usage described in README.md

"""

import argparse
import gc
import logging
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

import polars as pl  # noqa: E402
from analysis.plots import plot_results

# Pre-parse thread count before argparse to set environment instantly
temp_threads = "1"
if "-t" in sys.argv:
    temp_threads = sys.argv[sys.argv.index("-t") + 1]
elif "--threads" in sys.argv:
    temp_threads = sys.argv[sys.argv.index("--threads") + 1]

# Set Polars and Rayon threads
os.environ["POLARS_MAX_THREADS"] = temp_threads
os.environ["RAYON_NUM_THREADS"] = temp_threads

pl.Config.reload_env_vars()

pl.Config.set_engine_affinity("streaming")


SEND_SIGNALS: bool = False
# PERF_OVERHEAD = 0
# SUM_OVERHEAD = 0

# debugging
# TARGET_SIZES_KB = [256*1024]

# TARGET_SIZES_KB = [1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1024, # KB range
#     2*1024, 4*1024, 8*1024, 16*1024, 64*1024, 128*1024, 256*1024, 512*1024 # MB range
#    ]

# Tailles cibles en KB (1 GB = 1024 * 1024 KB)
TARGET_SIZES_KB = [
    2 * 1024 * 1024,   # 2 GB
    4 * 1024 * 1024,   # 4 GB
    8 * 1024 * 1024,   # 8 GB
    16 * 1024 * 1024,  # 16 GB
]

# Setup logging
LOG = logging.getLogger(__name__)
LOG.setLevel(logging.DEBUG)
console_handler = logging.StreamHandler()
formatter = logging.Formatter("%(levelname)s | %(tag)s | %(message)s")
console_handler.setFormatter(formatter)
LOG.addHandler(console_handler)
# Prevent my logger's messages from bubbling up to the root logger (fcuks up mathplotlib)
LOG.propagate = False

# logging.getLogger('matplotlib').setLevel(logging.WARNING)


def benchmark_all_kb_sizes(
    cycles: int, op: str = "group_by"
) -> dict[str, list[dict[str, float]]]:
    """
    Benchmarks a given operation (group_by or join) across a range of target sizes in KB, and returns the results in a dictionary.
    ARGS:
        - op: 'group_by' or 'join', the operation to benchmark
        - cycles: the number of iterations to perform for benchmarking
    Returns:
        - results: dictionary output of benchmark_op() for each target size in KB
    """
    results = {"label": f"Dataframe - UInt32 - {op}", "results": []}

    for size_kb in TARGET_SIZES_KB:
        real_size_bytes = int(size_kb * 1024)
        LOG.debug(
            "Benchmarking dataframe %s with target size: %d KB (%.2f bytes)",
            op,
            size_kb,
            real_size_bytes,
            extra={"tag": "BENCHMARK_ALL"},
        )

        # calculation elements * size_of_uint32 = target size in bytes
        # so, elements = size_bytes / size_of_uint32
        elements = int(real_size_bytes / (4 * 2))
        # 4 bytes for uint32, divided by 2 columns
        results["results"].append(benchmark_op(cycles=cycles, elements=elements))

    return results


def benchmark_op(cycles: int, elements: int, op: str = "group_by") -> dict:
    """
    Benchmarks a single operation (group_by or join) on a DataFrame of a given size and data type, and returns the results in a dictionary.
    ARGS:
    - cycles: the number of iterations to perform for benchmarking
    - elements: the number of elements in the DataFrame, calculated based on the target size in KB and the size of each element (4 bytes for uint32, not exact for char)
    - op: 'group_by' or 'join', the operation to benchmark
     Returns:
    - results: a dictionary containing the results of the benchmark, including:
        - time_ns: array with execution time in nanoseconds for each group_by
        - min: the minimum time taken for the operation across all cycles
        - max: the maximum time taken for the operation across all cycles
        - bandwidth: the calculated bandwidth in GB/s for the operation
        - average: the average time taken for the operation across all cycles
        - standard_deviation: the calculated standard deviation of the time taken for the operation across all cycles, normalized by the size of the DataFrame in KB (ns/KB)
        - kb_size: the size of the DataFrame in KB, used for plotting
    """
    global SEND_SIGNALS

    # Data generation
    # 100 keys to limit table creation size overhead

    df2 = pl.DataFrame()  # dummy assignment to avoid lint errors

    if op == "group_by":
        df = pl.DataFrame(
            {
                "a": pl.int_range(0, elements, dtype=pl.UInt32, eager=True),
                "key": pl.int_range(0, elements, dtype=pl.UInt32, eager=True) % 100,
            }
        )
        # sort dataframe by key
        df = df.sort("key")
    else:
        elements = elements // 2
        df = pl.DataFrame(
            {
                "a": pl.int_range(0, elements, dtype=pl.UInt32, eager=True),
                "key": pl.int_range(0, elements, dtype=pl.UInt32, eager=True),
            }
        )
        df2 = pl.DataFrame(
            {
                "b": pl.int_range(0, elements, dtype=pl.UInt32, eager=True),
                "key": pl.int_range(0, elements, dtype=pl.UInt32, eager=True),
            }
        )
        df = df.sort("key")
        df2 = df2.sort("key")

    # print last 5 rows of the dataframe for debugging
    # LOG.debug("Last 5 rows of the DataFrame:\n%s", df.tail(5), extra={'tag': 'BENCHMARK'})

    if not df["key"].is_sorted():
        LOG.warning("DataFrame is not sorted as expected", extra={"tag": "BENCHMARK"})
        # check where the issue is
        LOG.debug(
            "df a sorted: %s, df key sorted: %s",
            df["a"].is_sorted(),
            df["key"].is_sorted(),
            extra={"tag": "BENCHMARK"},
        )

    size_kb = df.estimated_size(unit="kilobytes") + (
        df2.estimated_size(unit="kilobytes") if op == "join" else 0
    )
    LOG.debug("dataframe size in memory: %.2f KB", size_kb, extra={"tag": "BENCHMARK"})

    results = {
        "time_ns": [],
        "sum": 0,  # for average calculation
        "sum_of_squares": 0,  # for the variance calculation
        "min": np.inf,
        "max": -np.inf,
        "bandwidth": 0,
        "average": 0,
        "variance": 0,
        "standard_deviation": 0,
        "kb_size": size_kb,  # size in KB, used for plotting
    }

    start_time = perf_counter()
    # print start time formatted in current time for debugging
    LOG.debug(
        "start time: %s",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
        extra={"tag": "BENCHMARK"},
    )

    gc.disable()
    for _ in range(cycles):
        # signal the parent process to start perf
        if SEND_SIGNALS:
            os.kill(os.getppid(), signal.SIGUSR1)
            # ZZZ
            sleep(0.5)
        # 2. Grouped: Count per group (Cost of hashing + engine execution)
        if op == "group_by":
            start_grp = perf_counter_ns()
            df.group_by("key").sum()
            end_grp = perf_counter_ns()
        else:
            start_grp = perf_counter_ns()
            df.join(df2, on="key", how="left").sum()
            end_grp = perf_counter_ns()

        # stop perf monitoring signal
        if SEND_SIGNALS:
            os.kill(PARENT_PID, signal.SIGUSR2)
            sleep(0.5)

        # i disabled the garbage collection for the operation and called manually here
        gc.collect()
        # check_affinity()

        grp_time = end_grp - start_grp

        # 3. Calculate results

        results["sum"] += grp_time
        results["sum_of_squares"] += grp_time**2
        results["max"] = max(results["max"], grp_time)
        results["min"] = min(results["min"], grp_time)
        results["time_ns"].append(grp_time)

    gc.enable()

    end_time = perf_counter()

    # bandwidth will not be accurate for the extra operations in the for loop, but it doesn't need to be precise since we're looking at GB/s
    results["bandwidth"] = (size_kb * cycles * 1024) / (
        (end_time - start_time) * 10**9
    )  # GB/s (decimal)
    results["average"] = results["sum"] / cycles
    results["variance"] = (results["sum_of_squares"] / cycles) - (
        results["average"] ** 2
    )
    results["standard_deviation"] = np.sqrt(results["variance"]) / size_kb  # ns/KB

    # LOG.debug("bandwidth variables: size_kb: %.2f, cycles: %d, start_time: %d, end_time: %d", size_kb, cycles, start_time, end_time, extra={'tag': 'BENCHMARK'})
    # LOG.info(
    #     "Isolated overhead: %.2f ns", results["average"], extra={"tag": "BENCHMARK"}
    # )
    # LOG.info(
    #     "Standard Deviation: %.2f ns/KB",
    #     results["standard_deviation"],
    #     extra={"tag": "BENCHMARK"},
    # )
    # LOG.info("Bandwidth: %.6f GB/s", results["bandwidth"], extra={"tag": "BENCHMARK"})

    # remove unused keys to not return data we won't use
    del results["sum"]
    del results["sum_of_squares"]
    del results["variance"]

    return results


def pin_polars_threads(pin: bool, start_core: int = 0) -> None:
    pid = os.getpid()
    task_dir = f"/proc/{pid}/task"

    current_polars_core = start_core
    DEFAULT_CORES = "0-31"

    try:
        tids = os.listdir(task_dir)
    except FileNotFoundError:
        LOG.error(f"Task directory not found: {task_dir}", extra={"tag": "THREADS"})
        return

    for tid_str in tids:
        tid = int(tid_str)

        # Read the internal name assigned to the thread
        if tid == pid:
            thread_name = "main_python_thread"
        else:
            try:
                with open(f"{task_dir}/{tid}/comm", "r") as f:
                    thread_name = f.read().strip()
                #LOG.debug(thread_name, extra={"tag": "THREADS"})
            except FileNotFoundError:
                # Thread died while we were reading
                continue

        # Default
        target_core = DEFAULT_CORES

        # Override specific threads
        # if (tid == pid or "async-executor" in thread_name or "tokio-runtime" in thread_name) and pin:
        # if tid == pid and pin:
        # target_core = str(start_core)
        #
        if ("polars" in thread_name or "async-executor" in thread_name) and pin and "polars-ooc-clea" not in thread_name:
            target_core = str(current_polars_core)
            current_polars_core += 1

            LOG.debug(
                f"Pinning {thread_name} (TID {tid}) to core(s) {target_core}",
                extra={"tag": "THREADS"},
            )

            try:
                subprocess.run(
                    ["taskset", "-p", "-c", target_core, str(tid)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError as e:
                LOG.error(
                    f"Failed to pin {thread_name} (TID {tid}): {e}",
                    extra={"tag": "THREADS"},
                )
            except OSError as e:
                LOG.error(
                    f"OS error pinning {thread_name} (TID {tid}): {e}",
                    extra={"tag": "THREADS"},
                )


def separated_l3_from_pin_strategy(same_l3: bool, start_core: int = 0) -> None:
    """
    Pins polars threads in a different numa node if same l3 is false, pins them on the same otherwise
    """
    pid = os.getpid()
    task_dir = f"/proc/{pid}/task"

    current_polars_core = start_core + 1
    DEFAULT_CORES = "0-31"

    if not same_l3:
        current_polars_core = start_core + 4

    try:
        tids = os.listdir(task_dir)
    except FileNotFoundError:
        LOG.error(f"Task directory not found: {task_dir}", extra={"tag": "THREADS"})
        return

    for tid_str in tids:
        tid = int(tid_str)

        # Read the internal name assigned to the thread
        if tid == pid:
            thread_name = "main_python_thread"
        else:
            try:
                with open(f"{task_dir}/{tid}/comm", "r") as f:
                    thread_name = f.read().strip()
            except FileNotFoundError:
                # Thread died while we were reading
                continue

        # Default
        target_core = DEFAULT_CORES

        # Override specific threads
        # if (tid == pid or "async-executor" in thread_name or "tokio-runtime" in thread_name) and pin:
        if tid == pid:
            target_core = str(start_core)
            pass
        elif "polars" in thread_name:
            target_core = str(current_polars_core)
            current_polars_core += 1

            LOG.debug(
                f"Pinning {thread_name} (TID {tid}) to core(s) {target_core}",
                extra={"tag": "THREADS"},
            )

        try:
            subprocess.run(
                ["taskset", "-p", "-c", target_core, str(tid)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as e:
            LOG.error(
                f"Failed to pin {thread_name} (TID {tid}): {e}",
                extra={"tag": "THREADS"},
            )
        except OSError as e:
            LOG.error(
                f"OS error pinning {thread_name} (TID {tid}): {e}",
                extra={"tag": "THREADS"},
            )


def check_affinity():
    # check the affinity of all polars threads
    pid = os.getpid()
    task_dir = f"/proc/{pid}/task"

    # Look for the Rayon pool, the async executors, and the Tokio runtime
    target_names = ["async-executor", "polars", "tokio-runtime"]

    #LOG.info("task dir: %s", os.listdir(task_dir), extra={"tag": "THREADS"})

    for tid_str in os.listdir(task_dir):
        tid = int(tid_str)
        try:
            with open(f"{task_dir}/{tid}/comm", "r") as f:
                thread_name = f.read().strip()
            if any(name in thread_name.lower() for name in target_names):
                result = subprocess.run(
                    ["taskset", "-c", "-p", str(tid)], capture_output=True, text=True
                )
                LOG.info(
                    f"{thread_name} (TID {tid}) affinity: {result.stdout.strip()}",
                    extra={"tag": "THREADS"},
                )
        except FileNotFoundError:
            LOG.warning(
                f"Thread directory not found: {task_dir}/{tid}",
                extra={"tag": "THREADS"},
            )
            pass


if __name__ == "__main__":
    args = argparse.ArgumentParser(
        description="Benchmarking Polar's DataFrame multithreading operations."
    )
    args.add_argument(
        "--benchmark-cycles",
        "-bc",
        type=int,
        default=20,
        help="Number of cycles for benchmarking",
    )
    args.add_argument(
        "--size_kb",
        "-kb",
        type=int,
        choices=TARGET_SIZES_KB,
        help="Target size in KB for the benchmark (if not specified, it will run for all target sizes. Plots will not be generated, but a CSV with data will be saved)",
    )
    args.add_argument(
        "--plot",
        "-p",
        action="store_true",
        help="Whether to generate plots for the results",
    )
    args.add_argument(
        "--signals",
        "-s",
        action="store_true",
        help="Whether to use signals to coordinate with perf for more accurate measurements (only for Linux, requires perf to be installed and configured)",
    )
    args.add_argument(
        "--threads",
        "-t",
        type=int,
        default=1,
        help="Number of threads to use for benchmarking",
    )
    args.add_argument(
        "--pin",
        action="store_true",
        help="Whether to pin the polars thread pool to a specific core",
    )
    args.add_argument(
        "--start_core",
        "-sc",
        type=int,
        default=0,
        help="Specify from which core index to start pinning polars threads",
    )

    args.add_argument(
        "--operation",
        "-op",
        type=str,
        choices=["group_by", "join"],
        default="group_by",
        help="DataFrame operation to benchmark, LeftJoin or GroupBy",
    )

    args = args.parse_args()

    #LOG.info("Loaded Polars from: %s", pl.__file__, extra={"tag": "SETUP"})

    LOG.debug("pool size: %d", pl.thread_pool_size(), extra={"tag": "SETUP"})
    PARENT_PID = os.getppid()
    #LOG.debug("Parent PID: %d", PARENT_PID, extra={"tag": "SETUP"})

    # LOG.info("for tid in /proc/%s/task/*; do echo \"TID $(basename $tid):\"; taskset -p -c $(basename $tid); done", os.getpid(), extra={"tag":"PID"})

    SEND_SIGNALS = args.signals
    # PERF_OVERHEAD = calibration.calibrate_perf(calibration_cycles=args.calibration_cycles, LOG=LOG)
    # SUM_OVERHEAD = calibration.calibrate_sum(data_type="int", frame_type="dataframe", calibration_cycles=args.calibration_cycles, LOG=LOG)

    # Force initialization of the streaming async executors
    pl.DataFrame({"a": [1]}).lazy().collect(engine="streaming")

    pin_polars_threads(args.pin, args.start_core)
    # separated_l3_from_pin_strategy(args.pin, args.start_core)

    check_affinity()

    all_results = []
    if not args.size_kb:
        # LOG.info("OP: %s, Data: %s, Frame: %s", args.operation, args.data_type, args.frame_type, extra={'tag': 'MAIN'})
        all_results = [
            benchmark_all_kb_sizes(cycles=args.benchmark_cycles, op=args.operation)
        ]
    else:
        real_size_bytes = int(args.size_kb * 1024)
        LOG.debug(
            "Benchmarking dataframe with target size: %d KB (%.2f bytes)",
            args.size_kb,
            real_size_bytes,
            extra={"tag": "MAIN"},
        )

        elements = int(real_size_bytes / (4 * 2))

        result = benchmark_op(
            cycles=args.benchmark_cycles, elements=elements, op=args.operation
        )

        # Print result so that it can be read from subprocess -> stdout
        # Has to follow this style: print(f"Seq Read {args.size_bytes} Bytes | BW: {bw:.2f} GB/s | Lat: {avg_elem:.2f} ns (Min: {min_elem:.2f}, Max: {max_elem:.2f})")
        # print(
        # f"PRINT: GroupBy UInt32 DataFrame {args.size_kb} KB | BW: {result['bandwidth']:.6f} GB/s | Lat: {result['average']:.2f} ns (Min: {result['min']:.2f}, Max: {result['max']:.2f}) | Std Dev: {result['standard_deviation']:.2f} ns/KB"
        # )
        # print the time_ns elements with 4 digits after the comma
        print(f"PRINT: Time_ns: {[f'{x:.4f}' for x in result['time_ns']]}")

        # save result as csv file in results/ with name based on the parameters
        """
        output_dir = "results/"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_file = f"{output_dir}benchmark_{args.size_kb}KB.csv"
        pl.DataFrame(result).write_csv(output_file)
        """
        output_dir = "results/"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # On récupère le nom de l'expérience s'il existe, sinon on met "default"
        exp_name = os.environ.get("EXP_NAME", "default")

        output_file = f"{output_dir}{exp_name}_{args.size_kb}KB_pid{os.getpid()}.csv"
        pl.DataFrame(result).write_csv(output_file)

    if args.plot:
        plot_results(
            all_results=all_results,
            benchmark_cycles=args.benchmark_cycles,
            LOG=LOG,
            TARGET_SIZES_KB=TARGET_SIZES_KB,
            title=f"DataFrame - {args.operation} - UInt32 - {args.benchmark_cycles} Cycles",
        )

    exit(0)
