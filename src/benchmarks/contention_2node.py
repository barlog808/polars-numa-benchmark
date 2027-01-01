import os
import subprocess
import sys
import time
from pathlib import Path

BENCHMARK_SCRIPT = str(Path(__file__).resolve().parent / "polars_contention_worker.py")
BASE_ARGS = ["--benchmark-cycles", "30", "--operation", "join", "-kb", "16777216"]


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
    print(f"[{exp_name}] done in {duration:.2f} seconds.\n")


def exp1_os_decides():
    commands = [
        ["sudo", sys.executable, BENCHMARK_SCRIPT, "-t", "16"] + BASE_ARGS
        for _ in range(4)
    ]
    launch_processes(commands, "Exp 1: OS Free", "Exp1_OS-Free")


def exp2_strict_pinning():
    commands = [
        ["sudo", "numactl", "--cpunodebind=0", "--membind=0", sys.executable, BENCHMARK_SCRIPT, "-t", "16"] + BASE_ARGS,
        ["sudo", "numactl", "--cpunodebind=0", "--membind=0", sys.executable, BENCHMARK_SCRIPT, "-t", "16"] + BASE_ARGS,
        ["sudo", "numactl", "--cpunodebind=1", "--membind=1", sys.executable, BENCHMARK_SCRIPT, "-t", "16"] + BASE_ARGS,
        ["sudo", "numactl", "--cpunodebind=1", "--membind=1", sys.executable, BENCHMARK_SCRIPT, "-t", "16"] + BASE_ARGS,
    ]
    launch_processes(commands, "Exp 2: Strict Isolation", "Exp2_Strict-Iso")


def exp3_interleaved_contention():
    commands = [
        ["sudo", "numactl", "--cpunodebind=0,1", "--interleave=all", sys.executable, BENCHMARK_SCRIPT, "-t", "16"] + BASE_ARGS
        for _ in range(4)
    ]
    launch_processes(commands, "Exp 3: Interleaving", "Exp3_Contention")


if __name__ == "__main__":
    print("Launching 2-node NUMA contention benchmarks...")

    exp1_os_decides()
    time.sleep(5)
    exp2_strict_pinning()
    time.sleep(5)
    exp3_interleaved_contention()

    print("Finished!")
