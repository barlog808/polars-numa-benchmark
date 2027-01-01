# Polars Performance Analysis on NUMA Architectures

**A Hardware-Counter Benchmarking Methodology for Relational Operations (`Join` & `GroupBy`) Using Linux `perf`, STREAM, and POSIX `SIGUSR1`/`SIGUSR2` Synchronization**

> Research internship conducted at **Inria** (EURECOM Engineering Degree in Computer Science, 2026).  
> Full technical report: [report/polars_numa_paper.pdf](report/polars_numa_paper.pdf) · Defense slides: [report/polars_numa_presentation.pdf](report/polars_numa_presentation.pdf)

---

## Abstract

[Polars](https://pola.rs) is a high-performance Rust-based DataFrame engine widely adopted in data engineering and machine-learning pipelines, yet its microarchitectural behavior on **Non-Uniform Memory Access (NUMA)** servers remains largely undocumented. This repository provides a reproducible, hardware-counter-driven benchmarking suite to characterize Polars `Join` and `GroupBy` operations across multi-node NUMA topologies.

Starting from a naive `perf stat` baseline on an 8-node NUMA server, we identified a two-order-of-magnitude discrepancy between effective Polars `GroupBy` throughput (**~390 MB/s**) and raw hardware memory bandwidth measured with **STREAM Triad (~50,000 MB/s)**—tracing the bias to Python interpreter startup, library imports, NumPy allocation, and garbage collection inside the measurement window. To isolate pure Rust/Polars computation, we engineered a **POSIX `SIGUSR1`/`SIGUSR2` synchronization protocol** that dynamically attaches and detaches `perf stat` strictly around the target relational operator. Across 200-run multi-threaded benchmarks at 8 GB, we demonstrate that **strict NUMA pinning reduces median execution latency by 28.6% (4.29 s vs. 6.01 s, 1.40× speedup)** while cutting tail latency (P95) by 25.1%.

---

## Key Results

### 1. NUMA Pinning vs. OS-Managed Scheduling (8 GB, 32 Threads, 200 Runs)

Strict CPU and memory isolation (`numactl --cpunodebind --membind`) eliminates cross-interconnect traffic and thread migration overhead compared to default OS scheduling:

![Impact of NUMA Topology on Polars Performance — Pin vs Unpin (8 GB, 32 Threads, 200 Runs)](figures/pin_vs_unpin_8gb_200runs.png)

| Strategy | Workload | Runs ($n$) | Median (s) | Mean ± SD (s) | Min (s) | P95 (s) | Max (s) | Speedup (Median) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strict NUMA Isolation (Pin)** | 8 GB · 32 threads | 200 | **4.29** | **4.67 ± 0.90** | 3.86 | **6.86** | 7.76 | **1.40× (−28.6%)** |
| **OS-Managed (Unpinned)** | 8 GB · 32 threads | 200 | 6.01 | 6.21 ± 1.27 | 4.43 | 9.16 | 10.01 | 1.00× (baseline) |

---

### 2. Signal-Isolated vs. Naive Measurement (8 GB Sweep, `perf` Hardware Counters)

Comparing Level 1 (naive end-to-end `perf stat`) against Level 2 (`SIGUSR1`/`SIGUSR2` compute-only isolation) on synthetic `Clients × Orders` tables (400 MB → 8,000 MB):

| Operation | Protocol | Time @ 8 GB (s) | IPC | L3 (LLC) Misses | Branch Mispredictions | Observation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **GroupBy** | Level 1 — Naive | ~20.5 | ~2.70 | ≈ 0 | ~1.5 × 10⁹ | Setup/NumPy noise produces staircase jumps (~390 MB/s apparent throughput) |
| **GroupBy** | **Level 2 — `SIGUSR1`/`SIGUSR2`** | **~7.1** | **~3.10** | **≈ 0** | **~1.4 × 10⁹** | **−65% noise removed**; smooth linear scaling, L3-resident low-cardinality hash table |
| **Join** | Level 1 — Naive | ~36.0 | ~0.45 | ~1.35 × 10¹⁰ | ~6.0 × 10⁹ | Memory-bound hash probe confounded by allocation overhead |
| **Join** | **Level 2 — `SIGUSR1`/`SIGUSR2`** | **~27.3** | **~0.40** | **~1.35 × 10¹⁰** | **~6.2 × 10⁹** | Pure compute isolated; linear LLC miss growth confirms DRAM-bound regime |

<details>
<summary><strong>View Level 1 (Naive) vs. Level 2 (SIGUSR1/SIGUSR2) Multi-Metric Dashboards</strong></summary>

| Before: Level 1 Naive (Includes Setup Noise) | After: Level 2 Isolated (`SIGUSR1`/`SIGUSR2`) |
| :---: | :---: |
| ![Level 1 Naive](figures/signal_isolation_before_naive.png) | ![Level 2 Signal-Isolated](figures/signal_isolation_after_sigusr.png) |

</details>

---

### 3. Hardware Memory Bandwidth Baseline (STREAM) & Engine/Locality Studies

- **STREAM Bandwidth Reference** (`OMP_NUM_THREADS=4`, 130M-element arrays ≈ 3 GB > L3):

| STREAM Kernel | Node Sample 1 (MB/s) | Node Sample 2 (MB/s) | Node Sample 3 (MB/s) |
| :--- | :---: | :---: | :---: |
| **Copy** | 55,861.4 | 55,527.5 | 55,453.4 |
| **Scale** | 45,506.3 | 46,117.8 | 48,208.3 |
| **Add** | 48,628.3 | 49,831.2 | 51,430.9 |
| **Triad** | **48,578.5** | **49,919.2** | **51,446.0** |

- **Eager vs. Lazy Streaming & Local vs. Remote NUMA Penalty (40M rows)**:
  - **Eager**: Pin Local (`Node 0 → 0`) **11.36 s** vs. Pin Remote (`Node 0 → 7`) **12.02 s** (+5.8% remote access penalty); Unpinned 32-thread **3.22 s**.
  - **Lazy (Streaming)**: Pin Local (`Node 0 → 0`) **9.66 s** vs. Pin Remote (`Node 0 → 7`) **10.55 s** (+9.2% remote access penalty); Unpinned 32-thread **1.34 s** (2.40× faster than Eager).
- **Polars Hash-Table Partitioning Drop (~6.4 GB)**: Memory sweeps up to 12 GB revealed a sharp drop in LLC and dTLB misses accompanied by an IPC jump when Polars switches to partitioned hash tables in its Rust join execution path (see [`figures/polars_join_llc_drop_streaming.png`](figures/polars_join_llc_drop_streaming.png) and [`figures/polars_join_eager_12gb_sweep.png`](figures/polars_join_eager_12gb_sweep.png)).

---

## Measurement Architecture: POSIX `SIGUSR1`/`SIGUSR2` Protocol

Wrapping `python3 workload.py` directly inside `perf stat` captures interpreter startup, Polars/NumPy module loading, synthetic DataFrame generation, and teardown. Because NumPy generation touches the entire working set, hardware counters become confounded.

Our two-process architecture decouples **instrumentation** from **execution** using asynchronous POSIX user signals (`SIGUSR1` / `SIGUSR2`) and explicit garbage-collection control (`gc.disable()`):

```mermaid
sequenceDiagram
    autonumber
    participant O as Orchestrator (Bash / Python)
    participant W as Polars Worker (numactl / taskset)
    participant P as Linux perf stat

    O->>W: Spawn worker process & record WORKER_PID
    Note over W: Python startup, imports, DataFrame allocation<br/>(NOT measured by perf)
    W->>W: gc.disable() & optional per-TID thread pinning
    W->>O: os.kill(PARENT_PID, SIGUSR1) ["Ready"]
    Note over W: sleep(0.5s) for perf attach stabilization
    O->>P: perf stat -e cycles,instructions,LLC,dTLB,branches -p WORKER_PID
    Note over W,P: Pure Polars Compute Window (Join / GroupBy)
    W->>W: Execute Join / GroupBy & materialize result
    W->>O: os.kill(PARENT_PID, SIGUSR2) ["Done"]
    O->>P: kill -SIGINT PERF_PID & parse hardware counters -> CSV
    Note over W: gc.enable(), gc.collect(), next run or exit
```

### Hardware Counter Set

| Counter / Metric | Linux `perf` Event | Analytical Purpose |
| :--- | :--- | :--- |
| **Execution Time** | `time.perf_counter()` / `perf` elapsed | Primary end-to-end operator latency |
| **IPC** | `instructions / cycles` | Distinguishes compute-bound (IPC > 2) vs. memory-stalled (IPC < 0.6) regimes |
| **L1d / LLC Misses** | `L1-dcache-load-misses`, `cache-misses` | Detects L3 cache spillover and DRAM traffic saturation |
| **dTLB Misses** | `dTLB-load-misses` | Identifies virtual-to-physical page-walk bottlenecks on large hash tables |
| **Branch Misses** | `branch-misses` | Captures control-flow predictability and random-key hash probe divergence |

---

## Hardware Testbeds Evaluated

| Parameter | 8-Node NUMA Server (Single-Socket AMD EPYC) | 2-Socket NUMA Server (Dual Intel Xeon) |
| :--- | :---: | :---: |
| **NUMA Nodes** | 8 nodes (24 GB / node, 189 GB total) | 2 nodes (252 GB / node) |
| **L3 Cache (Shared / Node)** | 32 MB | 60 MB |
| **L2 Cache (Per Core)** | 1,024 KB | 2,048 KB |
| **L1d / L1i Cache (Per Core)** | 32 KB / 32 KB | 48 KB / 32 KB |
| **Topology Map** | [`figures/topology_8node_epyc.png`](figures/topology_8node_epyc.png) | [`figures/topology_2socket_xeon.png`](figures/topology_2socket_xeon.png) |

---

## Repository Structure

```text
polars-numa-benchmark/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── benchmarks/
│   │   ├── numa_sweep_benchmark.py      # All-in-one SIGUSR1/SIGUSR2 orchestrator + worker (eager/streaming, per-TID pinning)
│   │   ├── signal_workload.py           # Isolated Level-2 Polars Join/GroupBy worker for Bash orchestration
│   │   ├── polars_contention_worker.py  # Streaming UInt32 Polars worker with --signals and Rayon/async-executor pinning
│   │   ├── perf_orchestrator.py         # Multi-strategy perf + optional py-spy orchestrator (SIGUSR1/SIGUSR2)
│   │   ├── numa_matrix_orchestrator.py  # Cross-node membind × cpubind benchmark matrix collector
│   │   ├── contention_8node.py          # 8-process concurrent contention runner (OS-Free vs. Strict 8-node Pin)
│   │   ├── contention_2node.py          # 4-process concurrent contention runner (OS-Free vs. Strict Pin vs. Interleave)
│   │   ├── seq_vs_random_numa.py        # Sequential vs. random memory access microbenchmark across NUMA nodes
│   │   ├── engine_eager.py              # Polars Eager execution workload (Join + GroupBy)
│   │   ├── engine_lazy.py               # Polars Lazy Streaming execution workload (Join + GroupBy)
│   │   └── bootstrap_numa_latency.py    # Per-node streaming latency collector with 1,000-sample bootstrap 95% CI
│   ├── stream/
│   │   ├── stream.c                     # McCalpin STREAM memory bandwidth benchmark (C / OpenMP)
│   │   └── mysecond.c                   # High-resolution timer helper for STREAM
│   └── analysis/
│       ├── bootstrap_test.py            # Non-parametric bootstrap & permutation hypothesis testing
│       ├── plots.py                     # Core visualization & bootstrap boxplot library
│       ├── plot_signal_dashboard.py     # 5-panel Level-2 dashboard (Time, IPC, LLC Refs/Misses, Branch Misses)
│       ├── plot_numa_sweep.py           # Analytical sweep dashboard with peak detection & L3 boundary line
│       ├── plot_thread_scaling.py       # Multi-thread scaling curves & latency variance boxplots
│       └── plot_nodes_comparison.py     # Cross-node sequential vs. random comparison grid
├── scripts/
│   ├── run_signal_benchmark.sh          # Level-2 SIGUSR1/SIGUSR2 Bash runner (perf stat + CSV export)
│   ├── run_stream_numa.sh               # Compiles STREAM & sweeps NUMA nodes with numactl + perf stat
│   ├── run_eager_vs_lazy_numa.sh        # Eager vs. Lazy across Unpinned, Local Pin, and Remote Pin
│   ├── run_per_node_bootstrap.sh        # Per-NUMA-node latency sweep with bootstrap confidence intervals
│   ├── run_thread_scaling.sh            # 1→4 thread scaling sweep using numa_sweep_benchmark.py
│   └── capture_topology.sh              # Exports machine NUMA topology via hwloc lstopo
├── figures/                             # Curated publication-ready figures & hwloc topology diagrams
└── report/
    ├── polars_numa_paper.pdf            # Research report (9 pages, EN)
    └── polars_numa_presentation.pdf     # Final defense presentation (45 slides, EN)
```

---

## Reproduction Guide

### 1. System Prerequisites (Linux)

```bash
# Install NUMA utilities, hardware topology tools, compiler, and Linux perf
sudo apt update && sudo apt install -y numactl hwloc gcc linux-tools-common linux-tools-generic

# Allow non-root perf hardware counter access (or run perf scripts with sudo)
sudo sysctl -w kernel.perf_event_paranoid=-1
```

### 2. Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Running the Benchmarks

All generated CSV files and logs are written to `results/` (ignored by `.gitignore`).

#### A. Signal-Isolated Hardware-Counter Sweep (`SIGUSR1`/`SIGUSR2` + `perf`)
```bash
# Bash/Python Level-2 protocol (400 MB to 8,000 MB in 400 MB steps, 10 runs/size)
./scripts/run_signal_benchmark.sh --op all --max-size 8000 --step 400 --runs 10 --mode numa

# Generate the 5-panel dashboard
python3 src/analysis/plot_signal_dashboard.py results/NUMABench_Level2-Master_*.csv
```

#### B. Single-File NUMA Sweep with Per-Thread Pinning & Streaming Engine
```bash
# Local NUMA (CPU node 0, RAM node 0), streaming join, 4 threads
python3 src/benchmarks/numa_sweep_benchmark.py \
  --mode numa --cpubind 0 --membind 0 --start_core 0 \
  --op join --streaming --threads 4 --l3 32.0 \
  --min_mo 200 --max_mo 8000 --step_mo 200 --iter 5

# Remote NUMA (CPU node 0, RAM node 7)
python3 src/benchmarks/numa_sweep_benchmark.py \
  --mode numa --cpubind 0 --membind 7 --start_core 0 \
  --op join --streaming --threads 4 --l3 32.0 \
  --min_mo 200 --max_mo 8000 --step_mo 200 --iter 5
```

#### C. STREAM Memory Bandwidth Baseline Across NUMA Nodes
```bash
# Compiles src/stream/stream.c with OpenMP (-O3) and sweeps NUMA nodes against membind=0
OMP_NUM_THREADS=4 NUMA_NODES="0 1 2 3 4 5 6 7" ./scripts/run_stream_numa.sh
```

#### D. Multi-Process Contention (OS-Free vs. Strict NUMA Pinning)
```bash
# 8-node server (8 concurrent processes × 4 threads, 4 GB each)
python3 src/benchmarks/contention_8node.py

# 2-socket server (4 concurrent processes × 16 threads, 16 GB each; includes --interleave=all)
python3 src/benchmarks/contention_2node.py
```

#### E. Eager vs. Lazy & Statistical Bootstrap Validation
```bash
# Eager vs. Lazy Streaming across Unpinned / Pin Local / Pin Remote
RUNS=10 REMOTE_NODE=7 ./scripts/run_eager_vs_lazy_numa.sh

# Bootstrap & permutation significance tests on collected perf CSVs
python3 src/analysis/bootstrap_test.py results/perf_numa0_numa7.csv --metric time_ns cache_misses IPC
```

#### F. Capture Target Machine NUMA Topology
```bash
./scripts/capture_topology.sh
```

---

## Additional Figures

| Figure | Description |
| :--- | :--- |
| [`figures/eager_vs_lazy_numa_impact.png`](figures/eager_vs_lazy_numa_impact.png) | Eager vs. Lazy Streaming across Unpinned, Local Pin, and Remote Pin up to 40M rows |
| [`figures/polars_join_llc_drop_streaming.png`](figures/polars_join_llc_drop_streaming.png) | LLC & dTLB miss cliff (~6.4 GB) induced by Polars hash-table partitioning |
| [`figures/polars_join_eager_12gb_sweep.png`](figures/polars_join_eager_12gb_sweep.png) | 12 GB Eager Join microarchitectural sweep (latency, IPC, LLC, branch misses) |
| [`figures/join_streaming_thread_scaling.png`](figures/join_streaming_thread_scaling.png) | Multi-thread (1–4 threads) streaming Join scaling on local NUMA memory |
| [`figures/seq_vs_random_numa_latency.png`](figures/seq_vs_random_numa_latency.png) | Sequential vs. random memory access latency across 8 NUMA nodes |
| [`figures/bootstrap_numa0_vs_numa7_latency.png`](figures/bootstrap_numa0_vs_numa7_latency.png) | Non-parametric bootstrap comparison (Node 0 local vs. Node 7 remote, p-value heatmap) |

---

## Citation

If you use this benchmarking protocol or code in your research, please cite:

```bibtex
@techreport{kurkjian2026polarsnuma,
  author      = {Kurkjian, Edouard},
  title       = {Performance Analysis of Polars: A Hardware-Counter Benchmarking Methodology for Join and Group-By Operations on a NUMA Machine},
  institution = {Inria / EURECOM},
  year        = {2026},
  type        = {Research Internship Report}
}
```

## Acknowledgements

- Conducted during a research internship at **Inria** under the supervision of **Arnaud Legout**.
- Uses the **STREAM** benchmark by John D. McCalpin (University of Virginia) for reference memory-bandwidth measurements.
- Parts of the `perf` orchestration and bootstrap testing suite build on collaborative work within the Inria benchmarking team.
