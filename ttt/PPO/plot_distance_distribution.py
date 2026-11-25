"""Plot simulated terminal-distance probabilities from a PPO evaluation CSV.

CSV distance column -> distance bins -> empirical frequencies and normal fit -> PNG and bin CSV
The module contains no classes.

Parameter             Default / range      Entry point and effect
bin width (mm)        0.1 / positive         --bin-width-mm, histogram resolution
CSV input             latest fixed goal    positional path, selects evaluated data
distance column       final_mm             --column, selects the CSV field
input unit            mm / um, mm, cm, m  --input-unit, converts values to mm
output                PPO/结果测试分析    --output, selects the PNG destination
"""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, shapiro


DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "结果测试分析"
DEFAULT_BIN_WIDTH_MM = 0.1
UNIT_TO_MM = {"um": 0.001, "mm": 1, "cm": 10, "m": 1000}


def read_distances(path, column, input_unit):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if column not in (reader.fieldnames or ()):
            raise ValueError(f"CSV must contain the {column!r} column")
        values = []
        for row in reader:
            try:
                values.append(float(Decimal(row[column]) * Decimal(str(UNIT_TO_MM[input_unit]))))
            except (ValueError, TypeError, InvalidOperation) as error:
                raise ValueError(f"Invalid {column!r} value on CSV line {reader.line_num}") from error
        distances = np.asarray(values)
    if not distances.size or not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError(f"{column!r} must contain finite, nonnegative distances")
    return distances


def plot_distribution(distances, width, output):
    step = Decimal(str(width))
    bin_count = int(Decimal(str(distances.max())) // step) + 1
    edges = np.array([float(index * step) for index in range(bin_count + 1)])
    counts, _ = np.histogram(distances, bins=edges)
    percentages = 100 * counts / distances.size
    midpoints = (edges[:-1] + edges[1:]) / 2
    mean, sigma = norm.fit(distances)

    fig, ax = plt.subplots(figsize=(10.5, 5.6), layout="constrained")
    ax.bar(midpoints, percentages, width=width * 0.84, color="#307aab",
           label="Measured probability")
    fitted_percentages = [None] * bin_count
    if sigma > 0:
        fitted_percentages = 100 * np.diff(norm.cdf(edges, mean, sigma))
        ax.plot(midpoints, fitted_percentages, color="#ad4c29", linewidth=2,
                label="Normal fit (mass per bin width)")

    fit_note = ""
    if sigma > 0 and 3 <= distances.size <= 5000:
        fit_note = f"   Shapiro–Wilk p = {shapiro(distances).pvalue:.3g}"
    ax.set_title("Terminal distance distribution", loc="left", weight="bold")
    ax.set_xlabel("Terminal distance (mm)")
    ax.set_ylabel(f"Probability per {width:g} mm window (%)")
    ax.set_xlim(0, edges[-1])
    ax.margins(y=0.18)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    ax.text(0.01, 0.97, f"n = {distances.size}   Mean = {mean:.2f} mm{fit_note}",
            transform=ax.transAxes, va="top", fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    table = output.with_name(f"{output.stem}_bins.csv")
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lower_mm", "upper_mm_exclusive", "count",
                         "observed_percent", "normal_fit_percent"])
        writer.writerows(zip(edges[:-1], edges[1:], counts, percentages, fitted_percentages))
    print(f"PNG: {output}")
    print(f"Bin probabilities: {table}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path)
    parser.add_argument("--bin-width-mm", type=float, default=DEFAULT_BIN_WIDTH_MM)
    parser.add_argument("--column", default="final_mm", help="CSV distance field (default: final_mm)")
    parser.add_argument("--input-unit", choices=UNIT_TO_MM, default="mm",
                        help="Unit of CSV values; output distances are always in mm")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.bin_width_mm) or args.bin_width_mm <= 0:
        parser.error("--bin-width-mm must be finite and positive")
    path = args.csv_path
    if path is None:
        path = max(DEFAULT_LOG_DIR.rglob("fixed_training_goal_distances_step*.csv"),
                   key=lambda candidate: candidate.stat().st_mtime_ns, default=None)
    if path is None:
        parser.error("No fixed-goal evaluation CSV found. Provide a CSV path.")
    output = args.output or DEFAULT_RESULTS_DIR / f"{path.stem}_distribution.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must use a .png extension")
    try:
        distances = read_distances(path, args.column, args.input_unit)
        output.parent.mkdir(parents=True, exist_ok=True)
        plot_distribution(distances, args.bin_width_mm, output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
