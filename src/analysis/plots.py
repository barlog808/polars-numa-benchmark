"""
USAGE:
python plots.py -f path/to/benchmark_results.csv --output-dir path/to/save/plots [name_of_plot]

# Bootstrap Box Plotting
python plots.py -f path/to/bs_results.csv --col1 [column1_name] --col2 [column2_name] [name_of_plot]
"""

import logging
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import polars as pl

# Additive
L1I_KB_SIZE = 32
# L1D_KB_SIZE = 48
L2_KB_SIZE = 1280
L3_MB_SIZE = 24  # INFO  specific limit 24 Mb for L3 cache in KB, my architecture's L3 cache, change as needed

OUTPUT_DIR = "results"


def plot_results(
    all_results: list[dict[str, list[dict[str, float]]]],
    benchmark_cycles: int,
    LOG: logging.Logger,
    TARGET_SIZES_KB: list[int],
    title="All operations",
) -> None:
    """
    Generate a plot for the results of the benchmarks
    ARGS:
    - all_results: a list of dictionaries containing the results of the benchmarks, each dictionary should have the following structure:
    {
    "label": "op - datatype - dataframe",
    "results": [dict_of_kb_size_benchmarked, ...] # list of results for each target size
    }
    """
    output_dir = "results/"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    LOG.info(
        "Plotting results for %d operation(s)", len(all_results), extra={"tag": "PLOT"}
    )
    plt.figure(figsize=(12, 8))

    # {'x': [], 'y': [], 'std': [], 'y_err_low': [], 'y_err_high': [], 'color': 'red'}

    # tableau colours
    TABLEAU_COLORS_ARRAY = list(mcolors.TABLEAU_COLORS.values())
    LOG.debug("Tableau colors: %s", TABLEAU_COLORS_ARRAY, extra={"tag": "PLOT"})

    data = {}

    for line in all_results:  # iterate over each line of results
        LOG.debug("Processing: %s ", line["label"], extra={"tag": "PLOT"})
        label = line["label"]
        for results in line[
            "results"
        ]:  # iterate over the list of kb_size_benchmarked for each line
            """
            Format of results:
                x axis: target size in KB
                y axis: average latency per element access in ns/KB
                error bars: standard deviation in ns/KB
                perpendicular bar to x: the range of latency per element access (min to max) in ns/KB

                dict structure:
                    results = {
                        "min",
                        "max",
                        "bandwidth",
                        "average",
                        "standard_deviation",
                        "kb_size"
                    }
            """

            if data.get(label) is None:
                data[label] = {
                    "x": [],
                    "y": [],
                    "std": [],
                    "y_err_low": [],
                    "y_err_high": [],
                    "color": TABLEAU_COLORS_ARRAY[
                        len(data) % len(mcolors.TABLEAU_COLORS)
                    ],
                }

            data[label]["x"].append(results["kb_size"])
            data[label]["y"].append(results["average"])
            data[label]["std"].append(results["standard_deviation"])
            data[label]["y_err_low"].append(results["average"] - results["min"])
            data[label]["y_err_high"].append(results["max"] - results["average"])

        plt.errorbar(
            data[label]["x"],
            data[label]["y"],
            yerr=[data[label]["y_err_low"], data[label]["y_err_high"]],
            label=label,
            color=data[label]["color"],
            fmt="o",
            linewidth=2,
            markersize=5,
            capsize=4,
            alpha=0.9,
            ecolor=data[label]["color"],
        )

    plt.xscale("log")
    plt.yscale("log")

    plt.xticks(
        ticks=TARGET_SIZES_KB, labels=[str(s) for s in TARGET_SIZES_KB], rotation=45
    )

    plt.xlabel("Memory Block Size (KB)", fontsize=12, fontweight="bold")
    plt.ylabel("Mean latency per element access (ns).", fontsize=12, fontweight="bold")
    plt.title(
        f"Memory Performance: L1 -> L2 -> RAM (KB Scale)({benchmark_cycles} cycles each)",
        fontsize=14,
    )

    plt.grid(True, which="major", ls="-", alpha=0.6)
    plt.legend(fontsize=11, loc="upper left")

    save_path = os.path.join(output_dir, title + ".png")
    plt.savefig(save_path)
    LOG.info("Plot saved to %s", save_path, extra={"tag": "PLOT"})
    # plt.show()


def generate_scientific_plots(
    df, output_dir: str, LOG: logging.Logger, title: str = "plot"
) -> None:
    """Generates correlation plots for each mode and the global IPC"""
    plt.style.use("seaborn-v0_8-muted")
    l3_limit_kb = L3_MB_SIZE * 1024

    # 1. IPC plot
    plt.figure(figsize=(12, 7))
    for pattern in df["pattern"].unique():
        subset = df.filter(df["pattern"] == pattern)
        plt.plot(
            subset["size_kb"],
            subset["IPC"],
            marker="o",
            label=pattern.replace("_", " "),
        )

    plt.axvline(
        x=L1I_KB_SIZE,
        color="green",
        linestyle="--",
        linewidth=2,
        label=f"Limit L1i ({L1I_KB_SIZE}KB)",
    )
    # plt.axvline(x=L1D_KB_SIZE, color='blue', linestyle='--', linewidth=2, label=f'Limit L1d ({L1D_KB_SIZE}KB)')
    plt.axvline(
        x=L2_KB_SIZE + L1I_KB_SIZE,
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"Limit L2 ({L2_KB_SIZE}KB + offset)",
    )
    plt.axvline(
        x=l3_limit_kb,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Limit L3 ({L3_MB_SIZE}Mo + offset)",
    )
    plt.xscale("log")
    plt.xlabel("Array Size (KB)")
    plt.ylabel("IPC (Instructions Per Cycle)")
    plt.title("CPU Efficiency (IPC) vs Working Set Size")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.savefig(os.path.join(output_dir, f"{title}.png"))
    LOG.info(
        "IPC plot saved to %s",
        os.path.join(output_dir, f"{title}.png"),
        extra={"tag": "PLOT"},
    )
    plt.close()


def generate_seaborn_plots(
    df: "pl.DataFrame",
    output_dir: str,
    LOG,
    title: str = "plot",
    *,
    errorbar_mode: str = "percentile",  # 'percentile' | 'std' | 'minmax'
    p_low: float = 10.0,
    p_high: float = 90.0,
    show_individual_runs: bool = True,
    individual_opacity: float = 0.3,
):
    """
    Polars-native Seaborn plot that draws:
      - one mean line per pattern (mean of IPC_mean across runs) with errorbars (std/percentile/minmax)        and an error indicator on the mean line according to `errorbar_mode`.
      - optional extra lines (one per run) drawn at `individual_opacity` when `show_individual_runs` is True.

    Parameters
    - df: polars.DataFrame containing at least ['pattern','size_kb','IPC','run'].
    - output_dir: where to save the PNG.
    - LOG: logger for messages.
    - title: output filename (without extension).
    - errorbar_mode:
        - 'percentile' (default): show [p_low, p_high] percentiles as error bounds.
        - 'std' : show mean ± std as error bounds.
        - 'minmax' : show min..max as error bounds.
    - p_low, p_high: percentiles used when errorbar_mode == 'percentile' (values in percent, e.g. 10.0, 90.0).
    - show_individual_runs: if True, plot original per-run lines with `individual_opacity`.
    - individual_opacity: opacity (alpha) for the run-lines (0..1), default 0.5.

    Returns: path to saved image (str) or None on error.
    """

    l3_limit_kb = L3_MB_SIZE * 1024
    # validate input
    cols = set(df.columns)
    required = {"pattern", "size_kb", "IPC", "run", "avx256"}
    if not required.issubset(cols):
        LOG.error(
            "DataFrame missing required columns %s (found: %s)",
            required,
            list(df.columns),
            extra={"tag": "PLOT"},
        )
        return None

    if errorbar_mode not in ("percentile", "std", "minmax"):
        LOG.error(
            "Invalid errorbar_mode '%s' - must be 'percentile'|'std'|'minmax'",
            errorbar_mode,
            extra={"tag": "PLOT"},
        )
        return None

    # quantiles normalized
    q_low = float(p_low) / 100.0
    q_high = float(p_high) / 100.0

    sns.set_style("whitegrid")
    plt.figure(figsize=(12, 7))

    patterns = sorted(df.select(pl.col("pattern")).unique().to_series().to_list())
    palette = sns.color_palette("tab10", n_colors=max(1, len(patterns) + 1))

    for idx, pattern in enumerate(patterns):
        pat_df = df.filter(pl.col("pattern") == pattern)

        # compute per-(run, size_kb) mean IPC (used for per-run curves)
        run_means = pat_df.group_by(["run", "size_kb"], maintain_order=False).agg(
            pl.col("IPC").mean().alias("IPC_mean")
        )

        if run_means.height == 0:
            continue

        color = palette[idx]

        run_ids = run_means.select(pl.col("run")).unique().to_series().to_list()

        # 1) Draw individual-run lines first (faint) and do NOT add them to the legend.
        if show_individual_runs:
            for run_id in run_ids:
                sub = run_means.filter(pl.col("run") == run_id).sort("size_kb")
                if sub.height == 0:
                    continue
                xs = np.array(sub["size_kb"].to_list(), dtype=float)
                ys = np.array(sub["IPC_mean"].to_list(), dtype=float)
                # label='_nolegend_' prevents these lines from appearing in the legend
                plt.plot(
                    xs,
                    ys,
                    color=color,
                    alpha=float(individual_opacity),
                    linewidth=1,
                    label="_nolegend_",
                    zorder=1,
                )

        # 2) Aggregate across runs to create the mean + error bounds (these will be plotted on top)
        agg_list = [
            pl.col("IPC_mean").mean().alias("mean"),
            pl.col("IPC_mean").std(ddof=0).alias("std"),
            pl.col("IPC_mean").min().alias("min"),
            pl.col("IPC_mean").max().alias("max"),
        ]
        if errorbar_mode == "percentile":
            agg_list += [
                pl.col("IPC_mean").quantile(q_low).alias("q_low"),
                pl.col("IPC_mean").quantile(q_high).alias("q_high"),
            ]

        grouped = (
            run_means.group_by("size_kb", maintain_order=False)
            .agg(agg_list)
            .sort("size_kb")
        )

        if grouped.height == 0:
            continue

        x = np.array(grouped["size_kb"].to_list(), dtype=float)
        y = np.array(grouped["mean"].to_list(), dtype=float)

        if errorbar_mode == "std":
            std_vals = np.array(grouped["std"].to_list(), dtype=float)
            lower = y - std_vals
            upper = y + std_vals
        elif errorbar_mode == "minmax":
            lower = np.array(grouped["min"].to_list(), dtype=float)
            upper = np.array(grouped["max"].to_list(), dtype=float)
        else:  # percentile
            if "q_low" in grouped.columns and "q_high" in grouped.columns:
                lower = np.array(grouped["q_low"].to_list(), dtype=float)
                upper = np.array(grouped["q_high"].to_list(), dtype=float)
            else:
                lower = np.array(grouped["min"].to_list(), dtype=float)
                upper = np.array(grouped["max"].to_list(), dtype=float)

        # asymmetric errors
        y_err_low = np.maximum(y - lower, 0.0)
        y_err_high = np.maximum(upper - y, 0.0)

        # 3) Plot mean+errorbars on top so they remain visible
        plt.errorbar(
            x,
            y,
            yerr=[y_err_low, y_err_high],
            fmt="-o",
            label=f"{str(pattern).replace('_', ' ')} mean over {len(run_ids)} runs",
            color=color,
            linewidth=2.2,
            markersize=5,
            capsize=4,
            alpha=1.0,
            zorder=3,
        )

    # vertical cache markers (slightly transparent so they don't dominate)
    plt.axvline(
        x=L1I_KB_SIZE,
        color="green",
        linestyle="--",
        linewidth=2,
        alpha=0.6,
        label=f"Limit L1i ({L1I_KB_SIZE}KB)",
    )
    plt.axvline(
        x=L2_KB_SIZE + L1I_KB_SIZE,
        color="orange",
        linestyle="--",
        linewidth=2,
        alpha=0.6,
        label=f"Limit L2 ({L2_KB_SIZE}KB + offset)",
    )
    plt.axvline(
        x=l3_limit_kb,
        color="red",
        linestyle="--",
        linewidth=2,
        alpha=0.6,
        label=f"Limit L3 ({L3_MB_SIZE}Mo + offset)",
    )

    plt.xscale("log")
    plt.xlabel("Array Size (KB)")
    plt.ylabel("IPC (Instructions Per Cycle)")
    plt.title("CPU Efficiency (IPC) vs Working Set Size")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{title}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    LOG.info("IPC plot saved to %s", save_path, extra={"tag": "PLOT"})
    plt.close()
    return save_path


def remap_run_by_contiguous_groups(
    df: "pl.DataFrame", offset: int = 0, run_col: str = "run"
) -> "pl.DataFrame":
    """
    Remap `run` to consecutive integers per contiguous group in row order.
    Each time the value of `run_col` changes compared to the previous row, the new group id
    increments by 1. The resulting `run` column will be `offset + group_index` where group_index starts at 1.

    Example:
      input runs:  [1,1,1,2,2,2,3,3,3,1,1,1]
      output runs: [1,1,1,2,2,2,3,3,3,4,4,4]   (with offset=0)
    """

    if run_col not in df.columns:
        raise ValueError(f"DataFrame has no column '{run_col}'")

    # read run values in row order as Python list
    runs = df.select(pl.col(run_col)).to_series().to_list()

    new_runs = []
    prev = object()  # sentinel that's never equal to actual run values
    group_idx = 0
    for v in runs:
        if v != prev:
            group_idx += 1
            prev = v
        new_runs.append(int(offset + group_idx))

    # write back new run series (Int64)
    return df.with_columns(pl.Series(new_runs).cast(pl.Int64).alias(run_col))


def get_data_from_csv_runs(
    LOG: logging.Logger, CSV_DIR: str = "perf/results"
) -> "pl.DataFrame | None":
    """
    Simple concatenation of CSV files that makes `run` cumulative across files.
    """
    import glob

    csv_files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if not csv_files:
        LOG.warning("No CSV files found in %s", CSV_DIR, extra={"tag": "PLOT"})
        return None

    parts = []

    for csv_file in csv_files:
        try:
            df = pl.read_csv(csv_file)
        except Exception as e:
            LOG.warning(
                "Failed to read CSV file %s: %s",
                csv_file,
                str(e),
                extra={"tag": "PLOT"},
            )
            continue

        if "run" not in df.columns:
            continue

        # add source filename column for traceability
        df = df.with_columns(pl.lit(os.path.basename(csv_file)).alias("_source_file"))

        parts.append(df)

    if not parts:
        LOG.warning(
            "No valid CSVs processed (no run data), returning None",
            extra={"tag": "PLOT"},
        )
        return None

    combined = pl.concat(parts, how="vertical")

    return combined


def generate_box_plots_bootstrap(
    df: "pl.DataFrame", LOG: logging.Logger, title: str = "plot"
) -> None:
    """
    Generate box plots for the bootstrap results, separated by thread count.
    - 3 Rows: Pinned, Unpinned, Difference.
    - Columns: Thread counts.
    - Y-axis is shared across columns for each specific row.
    """
    # Extract unique thread counts and sort them
    threads_list = sorted(df["threads"].unique().to_list())
    n_threads = len(threads_list)

    # Setup the custom Diverging Normalization for the 'coolwarm' colormap
    norm = mcolors.TwoSlopeNorm(vcenter=0.05, vmin=0.0, vmax=0.1)
    cmap = plt.get_cmap("coolwarm")

    # Create a 3 x n_threads grid of subplots
    # sharex='col' aligns the patterns on the X axis
    # sharey='row' forces all subplots in a given row to share the same Y axis scale
    fig, axes = plt.subplots(
        3, n_threads, figsize=(4 * n_threads + 2, 16), sharex="col", sharey="row"
    )

    # Ensure axes is always a 2D array even if there is only 1 thread count
    if n_threads == 1:
        axes = axes.reshape((3, 1))

    cap_width = 0.08

    # Iterate through each thread count (columns)
    for i, thr in enumerate(threads_list):
        # Filter dataframe for the current thread count
        df_thr = df.filter(pl.col("threads") == thr)

        patterns = df_thr["pattern"].to_list()
        x = np.arange(len(patterns))

        # Parse p-values back to floats for color mapping
        p_values = df_thr["p_value"].cast(pl.Float64).to_list()
        colors = [cmap(norm(p)) for p in p_values]

        # Helper to extract metric columns as flat 1D numpy arrays
        def get_col(col_name: str) -> np.ndarray:
            return df_thr[col_name].cast(pl.Float64).to_numpy().ravel()

        # Extract metrics
        mean_p = get_col("mean_pinned_time")
        std_p = get_col("std_dev_pinned")
        min_p = get_col("min_pinned")
        max_p = get_col("max_pinned")

        mean_up = get_col("mean_unpinned_time")
        std_up = get_col("std_dev_unpinned")
        min_up = get_col("min_unpinned")
        max_up = get_col("max_unpinned")

        # Extract Confidence Intervals
        ci_low = get_col("confidence_interval_low")
        ci_high = get_col("confidence_interval_high")

        # --- PLOT 1: Pinned Values (Row 0) ---
        ax0 = axes[0, i]
        ax0.set_yscale("linear")

        # Mathematical fix: Clamp standard deviation bounding box to actual min to avoid negative visuals
        bottom_p = np.maximum(mean_p - std_p, min_p)
        height_p = (mean_p + std_p) - bottom_p

        ax0.bar(
            x,
            height=height_p,
            bottom=bottom_p,
            color="green",
            edgecolor="black",
            width=0.4,
            zorder=3,
        )
        ax0.vlines(
            x, min_p, max_p, colors="forestgreen", linestyles="solid", lw=1.5, zorder=2
        )
        ax0.hlines(
            min_p,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax0.hlines(
            max_p,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax0.scatter(x, mean_p, color="black", marker="o", s=20, zorder=4)

        ax0.set_title(f"Threads: {thr}")
        if i == 0:
            ax0.set_ylabel("Pinned Latency (ns) [Linear]")
        ax0.grid(True, axis="y", linestyle="--", alpha=0.5)

        # --- PLOT 2: Unpinned Values (Row 1) ---
        ax1 = axes[1, i]
        ax1.set_yscale("linear")

        # Mathematical fix: Clamp standard deviation bounding box to actual min
        bottom_up = np.maximum(mean_up - std_up, min_up)
        height_up = (mean_up + std_up) - bottom_up

        ax1.bar(
            x,
            height=height_up,
            bottom=bottom_up,
            color="purple",
            edgecolor="black",
            width=0.4,
            zorder=3,
        )
        ax1.vlines(
            x,
            min_up,
            max_up,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax1.hlines(
            min_up,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax1.hlines(
            max_up,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax1.scatter(x, mean_up, color="black", marker="o", s=25, zorder=4)

        if i == 0:
            ax1.set_ylabel("Unpinned Latency (ns) [Linear]")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.5)

        # --- PLOT 3: Difference (Pinned vs Unpinned) (Row 2) ---
        ax2 = axes[2, i]
        ax2.set_yscale("symlog", linthresh=1e4)

        mean_diff = (
            mean_up - mean_p
        )  # positive = pinned faster, negative = pinned slower
        diff_min = min_up - max_p
        diff_max = max_up - min_p

        # The box now represents the Confidence Interval, plotted directly from low to high bounds
        ax2.bar(
            x,
            height=ci_high - ci_low,
            bottom=ci_low,
            color=colors,
            edgecolor="black",
            width=0.4,
            zorder=3,
        )

        # Only assign labels to the first column to prevent duplicate legend entries
        ax2.vlines(
            x,
            diff_min,
            diff_max,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            label="Diff Range Min/Max" if i == 0 else "",
            zorder=2,
        )
        ax2.hlines(
            diff_min,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax2.hlines(
            diff_max,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )

        ax2.scatter(x, mean_diff, color="black", marker="o", s=25, zorder=4)
        ax2.axhline(
            0,
            color="red",
            linestyle=":",
            alpha=0.7,
            label="Zero Difference" if i == 0 else "",
        )

        if i == 0:
            ax2.set_ylabel("Difference unpinned-pinned (ns) [SymLog]")
            ax2.legend(loc="upper left")

        ax2.set_xlabel("Pattern")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.5)

        # Set X-axis ticks and labels for the bottom row
        ax2.set_xticks(x)
        ax2.set_xticklabels(patterns, rotation=45, ha="right")

    # Formatting and Layout
    fig.suptitle(f"{title} - Latency Summary across Threads", fontsize=16, y=0.92)
    fig.subplots_adjust(
        bottom=0.20, hspace=0.15, wspace=0.05
    )  # Lowered wspace because y-axis labels are shared

    # Global Colorbar Configuration
    cbar_ax = fig.add_axes((0.2, 0.04, 0.6, 0.02))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("p-value (Blue <= 0.05 [Significant] | White = 0.05 | Red >= 0.05)")

    # Save logic
    output_filename = os.path.join(
        OUTPUT_DIR, f"{title.lower().replace(' ', '_')}_bootstrap_summary.png"
    )
    plt.savefig(output_filename, bbox_inches="tight", dpi=300)
    plt.close()

    LOG.info(
        "Bootstrap summary plots saved successfully to %s",
        output_filename,
        extra={"tag": "BENCHMARK"},
    )


def generate_box_plots_bootstrap_2(
    df: "pl.DataFrame",
    LOG: logging.Logger,
    title: str = "plot",
    col1: str = "pinned",
    col2: str = "unpinned",
    metric: str = "Latency",
) -> None:
    """
    Generate box plots for the bootstrap results, separated by thread count.
    - 3 Rows: col1, col2, Differencecol1, col2.
    - Columns: Thread counts.
    - Y-axis is shared across columns for each specific row.
    - metric used among lat-ns, cache_misses, cycles...
    """
    # Extract unique thread counts and sort them
    threads_list = sorted(df["threads"].unique().to_list())
    n_threads = len(threads_list)

    # Setup the custom Diverging Normalization for the 'coolwarm' colormap
    norm = mcolors.TwoSlopeNorm(vcenter=0.05, vmin=0.0, vmax=0.1)
    cmap = plt.get_cmap("coolwarm")

    # Create a 3 x n_threads grid of subplots
    # sharex='col' aligns the patterns on the X axis
    # sharey='row' forces all subplots in a given row to share the same Y axis scale
    fig, axes = plt.subplots(
        3, n_threads, figsize=(4 * n_threads + 2, 16), sharex="col", sharey="row"
    )

    # Ensure axes is always a 2D array even if there is only 1 thread count
    if n_threads == 1:
        axes = axes.reshape((3, 1))

    cap_width = 0.08

    # Iterate through each thread count (columns)
    for i, thr in enumerate(threads_list):
        # Filter dataframe for the current thread count
        df_thr = df.filter(pl.col("threads") == thr)

        patterns = df_thr["pattern"].to_list()
        x = np.arange(len(patterns))

        # Parse p-values back to floats for color mapping
        p_values = df_thr["p_value"].cast(pl.Float64).to_list()
        colors = [cmap(norm(p)) for p in p_values]

        # Helper to extract metric columns as flat 1D numpy arrays
        def get_col(col_name: str) -> np.ndarray:
            return df_thr[col_name].cast(pl.Float64).to_numpy().ravel()

        # Extract metrics
        mean_p = get_col(f"mean_{col1}_{metric}")
        std_p = get_col(f"std_dev_{col1}")
        min_p = get_col(f"min_{col1}")
        max_p = get_col(f"max_{col1}")

        mean_up = get_col(f"mean_{col2}_{metric}")
        std_up = get_col(f"std_dev_{col2}")
        min_up = get_col(f"min_{col2}")
        max_up = get_col(f"max_{col2}")

        # Extract Confidence Intervals
        ci_low = get_col("confidence_interval_low")
        ci_high = get_col("confidence_interval_high")

        # --- PLOT 1: Column1 Values (Row 0) ---
        ax0 = axes[0, i]
        ax0.set_yscale("linear")

        # Mathematical fix: Clamp standard deviation bounding box to actual min to avoid negative visuals
        bottom_p = np.maximum(mean_p - std_p, min_p)
        height_p = (mean_p + std_p) - bottom_p

        ax0.bar(
            x,
            height=height_p,
            bottom=bottom_p,
            color="green",
            edgecolor="black",
            width=0.4,
            zorder=3,
        )
        ax0.vlines(
            x, min_p, max_p, colors="forestgreen", linestyles="solid", lw=1.5, zorder=2
        )
        ax0.hlines(
            min_p,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax0.hlines(
            max_p,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax0.scatter(x, mean_p, color="black", marker="o", s=20, zorder=4)

        ax0.set_title(f"Threads: {thr}")
        if i == 0:
            ax0.set_ylabel(f"{col1.capitalize()} {metric} [Linear]")
        ax0.grid(True, axis="y", linestyle="--", alpha=0.5)

        # --- PLOT 2: Unpinned Values (Row 1) ---
        ax1 = axes[1, i]
        ax1.set_yscale("linear")

        # Mathematical fix: Clamp standard deviation bounding box to actual min
        bottom_up = np.maximum(mean_up - std_up, min_up)
        height_up = (mean_up + std_up) - bottom_up

        ax1.bar(
            x,
            height=height_up,
            bottom=bottom_up,
            color="purple",
            edgecolor="black",
            width=0.4,
            zorder=3,
        )
        ax1.vlines(
            x,
            min_up,
            max_up,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax1.hlines(
            min_up,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax1.hlines(
            max_up,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax1.scatter(x, mean_up, color="black", marker="o", s=25, zorder=4)

        if i == 0:
            ax1.set_ylabel(f"{col2.capitalize()} {metric} [Linear]")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.5)

        # --- PLOT 3: Difference (Column1 vs Column2) (Row 2) ---
        ax2 = axes[2, i]
        ax2.set_yscale("symlog", linthresh=1e4)

        mean_diff = (
            mean_up - mean_p
        )  # positive = column1 faster, negative = column1 slower
        diff_min = min_up - max_p
        diff_max = max_up - min_p

        # The box now represents the Confidence Interval, plotted directly from low to high bounds
        ax2.bar(
            x,
            height=ci_high - ci_low,
            bottom=ci_low,
            color=colors,
            edgecolor="black",
            width=0.4,
            zorder=3,
        )

        # Only assign labels to the first column to prevent duplicate legend entries
        ax2.vlines(
            x,
            diff_min,
            diff_max,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            label="Diff Range Min/Max" if i == 0 else "",
            zorder=2,
        )
        ax2.hlines(
            diff_min,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )
        ax2.hlines(
            diff_max,
            x - cap_width,
            x + cap_width,
            colors="forestgreen",
            linestyles="solid",
            lw=1.5,
            zorder=2,
        )

        ax2.scatter(x, mean_diff, color="black", marker="o", s=25, zorder=4)
        ax2.axhline(
            0,
            color="red",
            linestyle=":",
            alpha=0.7,
            label="Zero Difference" if i == 0 else "",
        )

        if i == 0:
            ax2.set_ylabel(f"Difference {col2}-{col1} (ns) [SymLog]")
            ax2.legend(loc="upper left")

        ax2.set_xlabel("Pattern")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.5)

        # Set X-axis ticks and labels for the bottom row
        ax2.set_xticks(x)
        ax2.set_xticklabels(patterns, rotation=45, ha="right")

    # Formatting and Layout
    fig.suptitle(
        f"{title} - {metric} Summary across Threads ({col1} vs {col2})",
        fontsize=16,
        y=0.92,
    )
    fig.subplots_adjust(
        bottom=0.20, hspace=0.15, wspace=0.05
    )  # Lowered wspace because y-axis labels are shared

    # Global Colorbar Configuration
    cbar_ax = fig.add_axes((0.2, 0.04, 0.6, 0.02))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("p-value (Blue <= 0.05 [Significant] | White = 0.05 | Red >= 0.05)")

    # Save logic
    output_filename = os.path.join(
        OUTPUT_DIR,
        f"{title.lower().replace(' ', '_')}_{col1}_vs_{col2}_{metric}_bootstrap_summary.png",
    )
    plt.savefig(output_filename, bbox_inches="tight", dpi=300)
    plt.close()

    LOG.info(
        "Bootstrap summary plots saved successfully to %s",
        output_filename,
        extra={"tag": "BENCHMARK"},
    )


if __name__ == "__main__":
    # create plot from CSV file(s)
    import argparse

    import polars as pl

    parser = argparse.ArgumentParser(
        description="Generate plots from benchmark results"
    )
    parser.add_argument(
        "--csv",
        "-f",
        type=str,
        required=True,
        help="Path to the CSV file containing the benchmark results",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="results/",
        help="Directory to save the generated plots",
    )
    parser.add_argument(
        "--dir",
        "-d",
        action="store_true",
        help="If set, --csv is treated as a directory containing multiple CSV files to combine and plot",
    )
    # add name of plot to generate, if not provided, generate all plots
    parser.add_argument(
        "title",
        nargs="?",
        type=str,
        default="plot",
        help="Name of the plot to generate",
    )
    # Add the two columns to compare. By defaut, it will compare pinned vs unpinned performance
    parser.add_argument(
        "--col1",
        type=str,
        default="pinned",
        help="First column to compare",
    )
    parser.add_argument(
        "--col2",
        type=str,
        default="unpinned",
        help="Second column to compare",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="Latency",
        help="Metric of the values to compare",
    )
    # parser.add_argument('--type', type=str, choices=["ipc", "latency"], default="scientific", help='Type of plot to generate')
    # only 1 type is supported

    args = parser.parse_args()

    args.title = (
        args.title.replace(".png", "") if args.title.endswith(".png") else args.title
    )

    LOG = logging.getLogger("PLOT")
    LOG.setLevel(logging.DEBUG)
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(levelname)s | %(tag)s | %(message)s")
    ch.setFormatter(formatter)
    LOG.addHandler(ch)

    if args.dir:
        LOG.info("Loading CSV files from directory %s", args.csv, extra={"tag": "PLOT"})
        df = get_data_from_csv_runs(LOG, CSV_DIR=args.csv)
        if df is None:
            LOG.error(
                "No valid CSV data found in directory %s, exiting",
                args.csv,
                extra={"tag": "PLOT"},
            )
            exit(1)
        df = remap_run_by_contiguous_groups(df, offset=0, run_col="run")
        generate_seaborn_plots(df, args.output_dir, LOG, args.title)
        # save the combined DataFrame for reference/debugging
        combined_csv_path = os.path.join(args.output_dir, f"{args.title}_combined.csv")
        df.write_csv(combined_csv_path)
        LOG.info(
            "Combined CSV data saved to %s", combined_csv_path, extra={"tag": "PLOT"}
        )
    else:
        df = pl.read_csv(args.csv)
        LOG.info("CSV file loaded from %s", args.csv, extra={"tag": "PLOT"})
        # generate_scientific_plots(df, args.output_dir, LOG, args.title)
        generate_box_plots_bootstrap_2(
            df, LOG, args.title, args.col1, args.col2, args.metric
        )
