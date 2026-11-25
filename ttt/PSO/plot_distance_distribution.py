"""Plot simulated terminal-distance probabilities from a PPO evaluation CSV.

CSV final_mm -> distance bins -> empirical frequencies and normal fit -> PNG
The module contains no classes.

Parameter             Default / range      Entry point and effect
bin width (mm)        5 / positive         --bin-width-mm, histogram resolution
CSV input             latest fixed goal    positional path, selects evaluated data
output                next to input CSV    --output, selects the PNG destination
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, shapiro


DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "PPO" / "logs"


def read_distances(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "final_mm" not in (reader.fieldnames or ()):
            raise ValueError("CSV must contain a final_mm column")
        distances = np.asarray([float(row["final_mm"]) for row in reader])
    if not distances.size or not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("final_mm must contain finite, nonnegative distances")
    return distances


def plot_distribution(distances, width, output):
    bin_count = max(1, int(np.ceil(distances.max() / width)))
    edges = np.arange(bin_count + 1) * width
    counts, _ = np.histogram(distances, bins=edges)
    percentages = counts / distances.size * 100
    midpoints = (edges[:-1] + edges[1:]) / 2
    mean, sigma = norm.fit(distances)

    fig, ax = plt.subplots(figsize=(10.5, 5.6), layout="constrained")
    ax.bar(midpoints, percentages, width=width * 0.84, color="#307aab",
           label="Measured probability")
    if sigma > 0:
        centers = np.linspace(0, edges[-1], 400)
        cdf = norm.cdf(centers + width / 2, mean, sigma)
        cdf -= norm.cdf(centers - width / 2, mean, sigma)
        ax.plot(centers, 100 * cdf, color="#ad4c29", linewidth=2,
                label="Normal fit (mass per bin width)")

    for center, rate in zip(midpoints, percentages):
        if rate > 0:
            ax.annotate(f"{rate:g}%", (center, rate), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9)

    fit_note = ""
    if sigma > 0 and 3 <= distances.size <= 5000:
        fit_note = f"   Shapiro–Wilk p = {shapiro(distances).pvalue:.3g}"
    ax.set_title("Fixed training target: terminal distance distribution", loc="left", weight="bold")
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

    for index, (count, rate) in enumerate(zip(counts, percentages)):
        end = "]" if index == len(counts) - 1 else ")"
        print(f"[{edges[index]:g}, {edges[index + 1]:g}{end} mm  {count:4d}  {rate:6.2f}%")
    print(f"PNG: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path)
    parser.add_argument("--bin-width-mm", type=float, default=5)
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
    output = args.output or path.with_name(f"{path.stem}_distribution.png")
    try:
        plot_distribution(read_distances(path), args.bin_width_mm, output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
