"""Render a bar chart from the saved trade-study results."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


OUTPUT_DIR = Path(__file__).resolve().parent


def render_chart(study):
    results = study["results"]
    payload_labels = {
        "bare 10 cm2, aperture 10 deg": "Bare CCD (10°)",
        "lobster 6U (2x3x1) f=30": "6U · 30 cm",
        "lobster 8U (2x4x1) f=40": "8U · 40 cm",
        "lobster linear 6U f=60": "Linear 6U · 60 cm",
    }
    names = [payload_labels.get(name, name) for name in results]
    metrics = [
        ("Signal", [r["counts_mission"]["signal"] for r in results.values()],
         "Counts", "#e66ca4", True),
        ("Background", [r["counts_mission"]["background"] for r in results.values()],
         "Counts", "#8856be", True),
        ("95% limit", [r["g_limit"] / 1e-10 for r in results.values()],
         "10⁻¹⁰ GeV⁻¹", "#65bde9", False),
    ]

    figure = Figure(figsize=(10, 4.1), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharey=True)
    figure.subplots_adjust(left=0.265, right=0.99, bottom=0.16, top=0.84, wspace=0.16)

    for ax, (title, values, unit, color, use_log) in zip(axes, metrics):
        positive = [value for value in values if value > 0]
        use_log = use_log and bool(positive)
        baseline = 0
        if use_log:
            baseline = min(positive) / 3
            ax.set_xscale("log")
            ax.set_xlim(baseline, max(values) * 65)
        else:
            ax.set_xlim(0, max(values) * 1.55 or 1)
        bars = ax.barh(
            range(len(names)), [max(0, value - baseline) for value in values],
            left=baseline, height=0.56, color=color,
        )
        labels = [f"{value / 1e6:.2f}M" if value >= 1e6 else f"{value / 1e3:.2f}k" if value >= 1e3 else f"{value:.2f}" for value in values]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=17)
        ax.set_title(title, loc="left", fontsize=20, pad=10)
        ax.set_xlabel(f"{unit} (log)" if use_log else unit, fontsize=17)
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e8ed", linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=16, labelleft=ax is axes[0])

    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "trade_results.json")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "trade_comparison.png")
    args = parser.parse_args()
    study = json.loads(args.input.read_text(encoding="utf-8"))
    render_chart(study).savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
