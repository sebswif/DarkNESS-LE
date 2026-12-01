"""Render a comparison table figure from the saved trade-study results."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


OUTPUT_DIR = Path(__file__).resolve().parent
HEADERS = (
    "Payload", "Mission\nsignal\n(counts)", "Mission\nbackground\n(counts)",
    "Coupling upper\nlimit (GeV⁻¹)",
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

    header_height, row_height = 0.9, 0.49
    table_height = header_height + row_height * len(rows)
    height = table_height + 1.88
    figure = Figure(figsize=(9.5, height), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.03, 1 - 0.25 / height, "Payload trade study",
                fontsize=30, fontweight="bold", va="top")
    figure.text(
        0.03, 1 - 0.94 / height,
        f"{settings['h']:g} km altitude  •  {settings['inc']:g}° inclination  •  "
        f"{settings['emin']:g}–{settings['emax']:g} keV  •  "
        f"{settings['years']:g}-year mission\n"
        f"Reference coupling {settings['g']:.2g} GeV⁻¹",
        fontsize=15, va="top",
    )
    axes = figure.add_axes((0.03, 0.22 / height, 0.94, table_height / height))
    axes.set_axis_off()
    table = axes.table(
        cellText=rows, colLabels=HEADERS, cellLoc="right",
        colWidths=(0.38, 0.18, 0.22, 0.22),
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (row, column), cell in table.get_celld().items():
        cell.PAD = 0.065
        cell.set_edgecolor("white")
        cell.set_linewidth(0.7)
        cell.set_height(header_height if row == 0 else row_height)
        label = cell.get_text()
        if column == 0:
            label.set_ha("left")
        if row == 0:
            cell.set_facecolor("#c9d9e7")
            label.set_fontweight("bold")
        else:
            cell.set_facecolor("#edf3f8" if row % 2 else "#f7f9fc")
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
