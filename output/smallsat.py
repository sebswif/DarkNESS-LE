"""Run python output/smallsat.py for half-page PNG exports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import fig_trade as trade
from table_trade import render_chart

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "smallsat"
SIZE = (6.5, 4.5)
DPI = 400


def export(fig, name):
    fig.set_size_inches(*SIZE)
    fig.savefig(OUT / (name + ".png"), dpi=DPI)
    plt.close(fig)


def main(include_orbit=True):
    OUT.mkdir(exist_ok=True)
    study = json.loads((ROOT / "trade_results.json").read_text())
    e = np.geomspace(1, 10, 32)
    configs = trade.payloads(e, 50.0)
    plt.rcParams.update({"font.size": 10, "legend.fontsize": 9})
    for plot in (trade.fig_orbit, trade.fig_area, trade.fig_background, trade.fig_limits):
        if plot == trade.fig_orbit and not include_orbit:
            continue
        args = (e, configs) if plot in (trade.fig_orbit, trade.fig_area) else (study["results"],)
        fig = plot(*args, save=False)
        fig.set_size_inches(*SIZE)
        ax = fig.axes[0]
        if plot in (trade.fig_area, trade.fig_orbit):
            for panel in fig.axes:
                panel.tick_params(labelsize=11)
                panel.xaxis.label.set_size(12)
                panel.yaxis.label.set_size(11)
            ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=14)
            if plot == trade.fig_orbit:
                ax.texts[0].set_fontsize(10)
                fig.axes[1].legend(loc="center right", fontsize=10, labelspacing=.1, handlelength=1)
            else:
                bottom = fig.axes[1]
                bottom.legend(loc="lower left", fontsize=11, labelspacing=.15, handlelength=1.2)
        if plot == trade.fig_background:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
        fig.tight_layout(pad=.65, h_pad=.35)
        export(fig, plot.__name__)

    fig = render_chart(study)
    fig.subplots_adjust(left=.28, bottom=.1, top=.9)
    for ax in fig.axes:
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=13, pad=10)
        ax.xaxis.label.set_fontsize(12)
        ax.tick_params(axis="y", labelsize=11)
        for label in ax.texts:
            label.set_fontsize(11)
    export(fig, "trade_comparison")

    for name in ("geometry", "conversion_map", "fig_lobster_eye"):
        fig = plt.figure(figsize=SIZE, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(plt.imread(ROOT / (name + ".png")))
        ax.axis("off")
        export(fig, name)


if __name__ == "__main__":
    main()
