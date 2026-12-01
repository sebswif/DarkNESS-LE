"""Render a comparison table figure from the saved trade-study results."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


OUTPUT_DIR = Path(__file__).resolve().parent
HEADERS = (
    "Payload", "Mission signal\n(counts)", "Mission background\n(counts)",
    "Coupling upper limit\n(GeV⁻¹)",
)


def render_table(study):
    settings = study["settings"]
    rows = []
    for name, result in study["results"].items():
        mission = result["counts_mission"]
        rows.append([
            name,
            f"{mission['signal']:,.2f}", f"{mission['background']:,.2f}",
            f"{result['g_limit']:.3e}",
        ])

    table_height = 0.65 + 0.42 * len(rows)
    height = table_height + 1.45
    figure = Figure(figsize=(10.2, height), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.03, 1 - 0.25 / height, "Payload trade study",
                fontsize=26, fontweight="bold", color="#132941", va="top")
    figure.text(
        0.03, 1 - 0.82 / height,
        f"{settings['h']:g} km altitude  •  {settings['inc']:g}° inclination  •  "
        f"{settings['emin']:g}–{settings['emax']:g} keV  •  "
        f"{settings['years']:g}-year mission  •  "
        f"Reference coupling {settings['g']:.2g} GeV⁻¹",
        fontsize=13, color="#40566d", va="top",
    )
    axes = figure.add_axes((0.03, 0.22 / height, 0.94, table_height / height))
    axes.set_axis_off()
    table = axes.table(
        cellText=rows, colLabels=HEADERS, cellLoc="right",
        colWidths=(0.34, 0.20, 0.23, 0.23),
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    for (row, column), cell in table.get_celld().items():
        cell.PAD = 0.065
        cell.set_edgecolor("white")
        cell.set_linewidth(0.7)
        cell.set_height(0.65 if row == 0 else 0.42)
        label = cell.get_text()
        if column == 0:
            label.set_ha("left")
        if row == 0:
            cell.set_facecolor("#183652")
            label.set_color("white")
            label.set_fontweight("bold")
        else:
            cell.set_facecolor("#edf3f8" if row % 2 else "#f7f9fc")
            label.set_color("#132941")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "trade_results.json")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "trade_comparison.png")
    args = parser.parse_args()
    study = json.loads(args.input.read_text(encoding="utf-8"))
    render_table(study).savefig(args.output, dpi=240)


if __name__ == "__main__":
    main()
