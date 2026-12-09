"""Plot validated speedups from compare_eager_runtime.py JSON files (requires matplotlib)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from compare_eager_runtime import OPERATIONS

LABELS = {
    "small": "64 rows\n4 categories",
    "medium": "4K rows\n32 categories",
    "large": "100K rows\n100 categories",
    "million": "1M rows\n100 categories",
    "high_cardinality": "100K rows\n10K categories",
    "groups_64x64": "64 × 64\ngrouped",
    "groups_1000x64": "1,000 × 64\ngrouped",
    "groups_2000x128": "2,000 × 128\ngrouped",
}


def plot(directory, destination):
    reports = [
        json.loads((directory / f"results-threads{threads}.json").read_text())
        for threads in [16, 1]
    ]
    operations = reports[0].get("operations", OPERATIONS)
    adaptive = reports[0].get("control_name") == "eager_before_adaptive"
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(20, max(7, len(operations) / 2)),
        sharey=True,
        gridspec_kw={"width_ratios": [8, 3]},
    )
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#ededed")
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=4)
    image = None
    for axis, report in zip(axes, reports):
        profiles = list(report["profiles"])
        values = np.full((len(operations), len(profiles)), np.nan)
        lookup = {(c["profile"], c["operation"]): c for c in report["cases"]}
        for row, operation in enumerate(operations):
            for col, profile in enumerate(profiles):
                case = lookup.get((profile, operation))
                if case and case["comparisons"].get("pypi_014") == "equivalent":
                    values[row, col] = (
                        case["builds"]["pypi_014"]["median_ms"]
                        / case["builds"]["eager"]["median_ms"]
                    )
        image = axis.imshow(
            np.ma.masked_invalid(np.log2(values)), cmap=cmap, norm=norm, aspect="auto"
        )
        for row, operation in enumerate(operations):
            for col, profile in enumerate(profiles):
                ratio = values[row, col]
                case = lookup.get((profile, operation))
                if np.isfinite(ratio):
                    label = f"{ratio:.2f}×" if ratio < 0.5 else f"{ratio:.1f}×"
                    axis.text(col, row, label, ha="center", va="center", fontsize=8)
                elif case:
                    axis.add_patch(
                        Rectangle(
                            (col - 0.5, row - 0.5), 1, 1, facecolor="#ffe49a", edgecolor="white"
                        )
                    )
                    axis.text(col, row, "invalid", ha="center", va="center", fontsize=7)
        axis.set_xticks(
            range(len(profiles)),
            [
                LABELS[p].split("\n")[0] if adaptive and not p.startswith("groups_") else LABELS[p]
                for p in profiles
            ],
            fontsize=8,
        )
        axis.set_yticks(
            range(len(operations)), [op.replace("_", " ") for op in operations], fontsize=9
        )
        axis.set_title(f"{report['threads']} thread{'s' if report['threads'] > 1 else ''}", pad=15)
        axis.set_xticks(np.arange(-0.5, len(profiles), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(operations), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1)
        axis.tick_params(which="minor", bottom=False, left=False)
    fig.suptitle(
        ("Adaptive ROC PDS" if adaptive else "Eager PDS")
        + " vs. PyPI polars-ds 0.14.0\nSpeedup = old median / eager median; green is faster, red is slower",
        fontsize=15,
        y=0.97,
    )
    fig.subplots_adjust(left=0.16, right=0.92, top=0.80, bottom=0.23, wspace=0.08)
    color_axis = fig.add_axes([0.94, 0.22, 0.012, 0.56])
    bar = fig.colorbar(image, cax=color_axis, ticks=range(-3, 5))
    bar.ax.set_yticklabels(["0.125×", "0.25×", "0.5×", "1×", "2×", "4×", "8×", "16×"])
    bar.set_label("Speedup (log scale)")
    fig.text(
        0.16,
        0.045,
        "Python 3.10.19 · Polars 2.0.0 · NumPy 2.2.6 · 9 interleaved samples per case\nGray: not measured. Cells marked 'invalid' failed result equivalence and are excluded. Grouped labels are groups × rows/group.\nWarm execution only; data generation, expression construction, imports and result verification are outside the timer.",
        fontsize=9,
    )
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    plot(args.directory, args.output or args.directory / "speedups.png")
