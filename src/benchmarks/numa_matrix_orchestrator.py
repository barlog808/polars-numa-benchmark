import argparse
import ast
import os
import subprocess
import sys
from pathlib import Path

import polars as pl

WORKER_SCRIPT = str(Path(__file__).resolve().parent / "polars_contention_worker.py")


def run_numa_benchmark(mem_node: int, cpu_node: int, size_kb: int, threads: int, operation: str) -> list[dict]:
    cmd = [
        "numactl",
        f"--membind={mem_node}",
        f"--cpunodebind={cpu_node}",
        sys.executable,
        WORKER_SCRIPT,
        "--size_kb", str(size_kb),
        "-t", str(threads),
        "-op", operation
    ]

    print(f"Lancement : Mem Node {mem_node} | CPU Node {cpu_node} | Taille {size_kb} KB")
    
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    raw_results = []
    full_output = []
    
    # Format exigé par bootstrap_test.py
    strategy_name = f"mem{mem_node}_cpu{cpu_node}"
    pattern_name = f"{strategy_name}_{size_kb}kb_{threads}t"

    for line in iter(proc.stdout.readline, ''):
        line = line.strip()
        full_output.append(line)
        
        if "Time_ns:" in line:
            try:
                array_str = line.split("Time_ns: ")[1]
                times = ast.literal_eval(array_str)
                times_float = [float(t) for t in times]
                
                # On sauvegarde CHAQUE itération comme une ligne séparée
                for run_idx, t_ns in enumerate(times_float):
                    # Calcul de la bande passante par run : (Bytes) / (Temps_ns) -> GB/s
                    bw = (size_kb * 1024) / t_ns if t_ns > 0 else 0
                    
                    raw_results.append({
                        "strategy": strategy_name,
                        "pattern": pattern_name,
                        "size_kb": size_kb,
                        "threads": threads,
                        "mem_node": mem_node,
                        "cpu_node": cpu_node,
                        "operation": operation,
                        "run": run_idx + 1,
                        "latency_ns": t_ns,
                        "bandwidth_gb_s": bw
                    })
                    
            except Exception as e:
                print(f"Erreur d'extraction : {e}")

    proc.wait()
    
    if len(raw_results) == 0:
        print(f"\n❌ ERREUR CRITIQUE pour Mem {mem_node} / CPU {cpu_node} / {size_kb} KB.")
        print("--- RAISON DU PLANTAGE ---")
        print("\n".join(full_output))
        print("--------------------------\n")
    
    return raw_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrateur NUMA pour Bootstrap")
    parser.add_argument("--mem-nodes", type=int, nargs='+', required=True)
    parser.add_argument("--cpu-nodes", type=int, nargs='+', required=True)
    parser.add_argument("--sizes-kb", type=int, nargs='+', default=[16384, 262144, 524288])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--operation", type=str, choices=["group_by", "join"], default="group_by")
    parser.add_argument("--output", type=str, default="numa_raw_results.csv") # Nouveau nom de fichier par défaut
    
    args = parser.parse_args()

    all_results = []
    for size in args.sizes_kb:
        for mem in args.mem_nodes:
            for cpu in args.cpu_nodes:
                runs = run_numa_benchmark(mem, cpu, size, args.threads, args.operation)
                all_results.extend(runs)

    df = pl.DataFrame(all_results)
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", args.output)
    df.write_csv(out_path)
    
    print(f"\nTerminé ! {len(all_results)} itérations sauvegardées dans : {out_path}")
