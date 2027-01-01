import os
import subprocess
import sys
import time
from pathlib import Path

BENCHMARK_SCRIPT = str(Path(__file__).resolve().parent / "polars_contention_worker.py")
# 4 GB = 4194304 KB
BASE_ARGS = ["--benchmark-cycles", "30", "--operation", "join", "-kb", "4194304"]


def launch_processes(commands, exp_name, short_name):
    print(f"\n[{exp_name}] Launching {len(commands)} concurrent processes...")
    procs = []

    env = os.environ.copy()
    env["EXP_NAME"] = short_name

    start_time = time.time()
    for i, cmd in enumerate(commands):
        print(f"  -> Proc {i}: {' '.join(cmd)}")
        procs.append(subprocess.Popen(cmd, env=env))

    for p in procs:
        p.wait()

    duration = time.time() - start_time
    print(f"[{exp_name}] finished in {duration:.2f} seconds.\n")


def exp1_os_decides():
    # 8 processes, 4 threads each, unmanaged by OS
    commands = [
        ["sudo", sys.executable, BENCHMARK_SCRIPT, "-t", "4"] + BASE_ARGS
        for _ in range(8)
    ]
    launch_processes(commands, "Exp 1: OS Free", "Exp1_OS-Free")


def exp2_strict_pinning():
    # 8 processes strictly pinned one per NUMA node (0..7), 4 threads each
    commands = [
        ["sudo", "numactl", f"--cpunodebind={i}", f"--membind={i}", sys.executable, BENCHMARK_SCRIPT, "-t", "4"] + BASE_ARGS
        for i in range(8)
    ]
    launch_processes(commands, "Exp 2: Strict Isolation", "Exp2_Strict-Iso")


if __name__ == "__main__":
    print("Launching 8-node NUMA contention benchmarks...")

    exp1_os_decides()
    time.sleep(5)
    exp2_strict_pinning()

    print("Finished!")
