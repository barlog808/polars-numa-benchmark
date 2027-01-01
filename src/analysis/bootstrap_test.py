"""
Conducts the bootstrap test on a given dataset to evaluate the performance of different data processing methods (core bound/unbound).

Input a list of svg files with the column lat_ns and uses the bootstrap method to evaluate p_value and confidence intervals for the mean of the lat_ns column. The results are printed to the console.


----------


Latest version:

Input a csv file with columns to specify and uses the bootstrap method to evaluate p_value and confidence intervals for the mean of the columns. The results are printed to the console and plotted in the results/ folder

Usage:
    python bootstrap_test.py dataset.csv --metric [metric1] [metric2] ... [metric_n]
"""

import argparse
import logging
import os
import sys
from itertools import batched
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import numpy as np
import scipy.stats as stats

import polars as pl
from plots import generate_box_plots_bootstrap_2

# Setup logging
LOG = logging.getLogger(__name__)
LOG.setLevel(logging.DEBUG)
console_handler = logging.StreamHandler()
formatter = logging.Formatter("%(levelname)s | %(tag)s | %(message)s")
console_handler.setFormatter(formatter)
LOG.addHandler(console_handler)
# Prevent my logger's messages from bubbling up to the root logger (fcuks up mathplotlib)
LOG.propagate = False


OUTPUT_DIR = "results/bootstrap"


def single_dataset(dataset: str, metric: str, order: list):
    """
    Performs a comparative bootstrap analysis on a given dataset.

    Loads a CSV containing performance metrics, organizes data into pairs based on
    strategies, sizes, and thread counts, and executes statistical bootstrap
    analysis to compare the two strategies.

    Args:
        dataset (str): Path to the input CSV file. Expects columns: 'strategy',
            'size_kb', 'threads', and 'pattern'.
        metric (str): The column name to be used as the performance metric for
            statistical analysis.

    Returns:
        None: Results are exported to 'bs_results.csv' and 'bs_results.md'
            in the configured OUTPUT_DIR, and box plots are generated.

    Raises:
        ValueError: If fewer than two strategies are found in the dataset.
    """

    df = pl.read_csv(dataset)
    strategies = df["strategy"].unique().sort().to_list()
    if len(strategies) < 2:
        LOG.error(
            "Need at least two strategies in the dataset to compare.",
            extra={"tag": "SINGLE"},
        )
        return
    col1, col2 = strategies[0], strategies[1]  # e.g "numa0", "numa7"

    # order dataset so that we have pairwise patterns ready for for operation
    # deprecated comment, to update
    # pattern = [pinned, unpinned]_size_kb_n_threads
    # eg. pinned_512kb_1_threads , unpinned_512kb_1_threads
    # INFO all of this because i'm too lazy to reorder them manually
    # INFO at least it will support any CSV order as long as patterns are correct

    datasets = df.partition_by(order)
    anchor_strategy = datasets[0]["strategy"][0] if datasets else None

    datasets.sort(
        key=lambda x: (
            int(x[order[0]][0]),
            int(x[order[1]][0]),
            # 0 means the anchor strategy comes first.
            # Change to 1 if you want the *other* unknown strategy to come first.
            0 if x[order[2]][0] == anchor_strategy else 1,
        )
    )

    csv_data = []

    # compute perm_bootstrap and diff_bootstrap on all dataset patterns
    for i, j in batched(datasets, 2):
        LOG.info(
            f"Processing pattern pair: {i['pattern'][0]} vs {j['pattern'][0]}",
            extra={"tag": "SINGLE"},
        )
        csv_data.append(permutation_test({col1: i, col2: j}, col1, col2, metric))

        # append result from diff bootstrap
        csv_data[-1].update(diff_bootstrap({col1: i, col2: j}, col1, col2, metric))

    # save csv
    # save results in csv
    df = pl.DataFrame(csv_data)

    df.write_csv(
        os.path.join(OUTPUT_DIR, "bs_results.csv"),
        float_scientific=True,
        float_precision=4,
    )

    #           A    B     C       D      E      F      G      H     I       J      K     L      M      N
    formats = [
        "",
        ".4e",
        ".4f",
        ".4f",
        ".4f",
        ".4e",
        ".4e",
        ".4e",
        ".4f",
        ".4f",
        ".4e",
        ".4e",
        ".4e",
        ".4e",
    ]
    df.to_pandas().to_markdown(
        buf=os.path.join(OUTPUT_DIR, "bs_results.md"), index=False, floatfmt=formats
    )

    generate_box_plots_bootstrap_2(df, LOG, "box", col1, col2, metric)


def permutation_test(data: dict[str, pl.DataFrame], col1: str, col2: str, metric):
    """
     Executes a permutation test between two datasets and computes performance statistics.

    Performs a two-sided independent permutation test to evaluate the statistical
     significance of the difference in means between two strategies. Calculates
     various performance metrics including observed difference, percentage
     improvement, and per-element latency differences.

     Args:
         data (dict[str, pl.DataFrame]): Dictionary containing the two datasets
             (Polars DataFrames) to compare.
         col1 (str): Key identifying the first strategy in the data dictionary.
         col2 (str): Key identifying the second strategy in the data dictionary.
         metric (str): The column name representing the metric to analyze.

     Returns:
         dict: A dictionary containing comprehensive statistical results, including
             p-value, observed mean difference, percentage improvement, standard
             deviations, and min/max values for both strategies.
    """

    # Perform the permutation test
    def stat_func(x, y, axis=-1):
        return np.mean(x, axis=axis) - np.mean(y, axis=axis)

    pattern = "_".join(data[col1]["pattern"][0].split("_")[1:])

    metric_column = {
        col1: data[col1][metric].cast(pl.Float64).to_numpy(),
        col2: data[col2][metric].cast(pl.Float64).to_numpy(),
    }

    # Perform the permutation test
    perm_res = stats.permutation_test(
        (metric_column[col2], metric_column[col1]),
        stat_func,
        n_resamples=10_000,
        alternative="two-sided",
        permutation_type="independent",
    )

    # scipy.stat.permutation([latency_bound_as_numpy_array, latency_unboud_as_numpy_array], lambda bound, unbound:bound-unbound,  n_resamples=10_000,  alternative='two-sided', permutation_type='independent')

    # Print the results
    LOG.info(
        "Permutation p_value: %f", perm_res.pvalue, extra={"tag": "PERMUTATION_RESULT"}
    )

    observed_diff = np.mean(metric_column[col2]) - np.mean(metric_column[col1])
    """
    # plot the distribution
    plt.title('Permutation Null Distribution of Difference in Mean Latency')
    plt.xlabel('Difference in Mean Latency (ns)')
    plt.ylabel('Density')

    # plotting lines
    plt.axvline(float(observed_diff), color='orange', linestyle='-', label='Observed Difference')
    plt.axvline(0, color='gray', linestyle=':', label='Null Hypothesis (Zero Diff)')
    plt.hist(perm_res.null_distribution, bins=30, density=True, alpha=0.6, color='b', label='Null Distribution')
    plt.axvline(np.percentile(perm_res.null_distribution, 2.5), color='red', linestyle='--', label='2.5th Percentile')
    plt.axvline(np.percentile(perm_res.null_distribution, 97.5), color='green', linestyle='--', label='97.5th Percentile')


    plt.legend()
    # save the plot, name as the pattern of the first dataset
    plt.savefig(f"{OUTPUT_DIR}/{pattern}_permutation.png")
    LOG.info("Plot save in: %s", f"{OUTPUT_DIR}/{pattern}_permutation.png", extra={'tag': 'PERMUTATION_RESULT'})
    plt.close()
    """
    # Save % of improvement between the two datasets
    # 0 is the fastest one, 1 the slowest
    total_seconds = observed_diff / 1e9
    improvement_percent = (observed_diff / np.mean(metric_column[col2])) * 100

    # get size in kb
    if data[col1]["size_kb"] is None:
        size = pattern.split("_")[0][:-2]
        size = int(size)
    else:
        size = int(data[col1]["size_kb"][0])

    per_element_difference = observed_diff / (size * 1024 / 4)

    dict_res = {
        "pattern": pattern,
        "threads": data[col1]["threads"][0],
        "observed_diff": float(observed_diff),
        "p_value": f"{perm_res.pvalue:.4f}",
        "total_seconds": f"{total_seconds:.4f}",
        "improv_percent": f"{improvement_percent:.2f}%",
        f"mean_{col1}_{metric}": float(np.mean(metric_column[col1])),
        f"mean_{col2}_{metric}": float(np.mean(metric_column[col2])),
        "per_element_difference_ns": float(per_element_difference),
        f"std_dev_{col1}": float(np.std(metric_column[col1])),
        f"std_dev_{col2}": float(np.std(metric_column[col2])),
        f"min_{col1}": float(np.min(metric_column[col1])),
        f"max_{col1}": float(np.max(metric_column[col1])),
        f"min_{col2}": float(np.min(metric_column[col2])),
        f"max_{col2}": float(np.max(metric_column[col2])),
    }

    return dict_res


def diff_bootstrap(data: dict[str, pl.DataFrame], col1: str, col2: str, metric: str):
    """
    Performs a bootstrap analysis on the difference of means between two datasets.

    Uses the bootstrap method to estimate the 95% confidence interval for the
    difference in means of a specified metric between two strategies.

    Args:
        lat_ns (tuple): A tuple containing two NumPy arrays representing the
            metric values for the two strategies to compare.
        col1 (str): Identifier for the first strategy.
        col2 (str): Identifier for the second strategy.

    Returns:
        dict: A dictionary containing the 'confidence_interval_low' and
            'confidence_interval_high' values derived from the bootstrap
            distribution.
    """

    lat_ns = {
        col1: data[col1][metric].cast(pl.Float64).to_numpy(),
        col2: data[col2][metric].cast(pl.Float64).to_numpy(),
    }

    LOG.debug("Data: %s", lat_ns, extra={"tag": "DATA_LOADING"})

    # Use an axis parameter to allow SciPy to vectorize the bootstrap calculation
    def stat_func(x, y, axis=-1):
        return np.mean(x, axis=axis) - np.mean(y, axis=axis)

    # Perform the bootstrap method on the difference of means
    bootstrap_res = stats.bootstrap(
        (lat_ns[col2], lat_ns[col1]),
        stat_func,
        confidence_level=0.95,
        n_resamples=10_000,
        alternative="two-sided",
        method="percentile",
    )

    # Print the results
    LOG.info(
        "Bootstrap confidence interval for the difference of mean latency: [%f, %f]",
        bootstrap_res.confidence_interval.low,
        bootstrap_res.confidence_interval.high,
        extra={"tag": "BOOTSTRAP_RESULT"},
    )
    """
    # plot the bootstrap distribution
    plt.hist(
        bootstrap_res.bootstrap_distribution,
        bins=30,
        density=True,
        alpha=0.6,
        color="g",
    )
    plt.title("Bootstrap Distribution of the Difference in Mean Latency")
    plt.xlabel("Difference in Mean Latency (ns)")
    plt.ylabel("Density")

    plt.axvline(
        bootstrap_res.confidence_interval.low,
        color="red",
        linestyle="--",
        label="95% Confidence Interval Low",
    )
    plt.axvline(
        bootstrap_res.confidence_interval.high,
        color="blue",
        linestyle="--",
        label="95% Confidence Interval High",
    )
    plt.axvline(
        float(np.mean(lat_ns[0]) - np.mean(lat_ns[1])),
        color="orange",
        linestyle="-",
        label="Observed Mean Difference",
    )

    # save the plot, name as the pattern of the first dataset
    # plt.savefig(f"{os.path.splitext(os.path.basename(datasets[0]))[0]}_diff.png")
    plt.close()
    """

    return {
        "confidence_interval_low": float(bootstrap_res.confidence_interval.low),
        "confidence_interval_high": float(bootstrap_res.confidence_interval.high),
    }


if __name__ == "__main__":
    """
    Entry point for the bootstrap analysis CLI.

    Parses command-line arguments to specify dataset paths and performance metrics.
    Handles the initialization of the output directory and routes the execution
    flow to either single-dataset analysis or pairwise comparison based on the
    provided input.

    Args:
        datasets (list[str]): Positional arguments representing paths to CSV files.
        --metric (list[str]): Optional list of metrics to process (default: ['lat_ns']).

    Usage:
        python script.py <path_to_dataset1.csv> [path_to_dataset2.csv] --metric lat_ns
    """

    args = argparse.ArgumentParser(description="Bootstrap Test for lat_ns column")
    args.add_argument(
        "datasets",
        type=str,
        default="the two dataset csvs",
        help="Path to the dataset CSV files to be analyzed. Provide at least two datasets for the bootstrap test.",
        nargs="+",
    )
    args.add_argument(  # I added the "metric" argument we can select it amomg lat_ns, cycles, instructions...
        "--metric",
        type=str,
        nargs="+",
        default=["lat_ns"],
        help="The metric that appears on the graphs",
    )
    args.add_argument(
        "--order",
        type=str,
        nargs="+",
        default=["size_kb", "threads", "strategy"],
        help="Order of sorting",
    )
    args = args.parse_args()

    # create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if len(args.datasets) > 1:
        # Load the datasets
        data = {
            args.col1: pl.read_csv(args.datasets[0]),
            args.col2: pl.read_csv(args.datasets[1]),
        }
        # diff_bootstrap(data, args.datasets)
        for current_metric in args.metric:
            permutation_test(data, args.col1, args.col2, current_metric)
    elif len(args.datasets) == 1:
        for current_metric in args.metric:
            single_dataset(args.datasets[0], current_metric, args.order)
    else:
        LOG.error(
            "Please provide at least two dataset CSV files for the bootstrap test.",
            extra={"tag": "ARGUMENT_ERROR"},
        )
