"""Figure A3: breadth under randomised presentation on ZebraLogic, observed and forecast.

The forecast was fixed before the run. It is recomputed here for the numbers of valid answers that were
observed, because the breadth of a finite sample is biased downwards.
"""

from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from style import COLUMN_WIDTH, MODELS, REFERENCE, add_axes, legend_top, new_figure, read_rows

GROUP = 3.7  # distance between two models; the rows of a model are 1 apart


def draw() -> Figure:
    fig = new_figure(COLUMN_WIDTH, 5.0)
    left, width = 2.75, 4.7
    ax = add_axes(fig, left, 0.85, width, 3.55)
    ticks = []
    for index, row in enumerate(read_rows("figureA3_forecasts.csv")):
        model = MODELS[row["model"]]
        y = -(index // 3 * GROUP + index % 3)
        observed, forecast = 100 * float(row["observed"]), 100 * float(row["forecast"])
        ax.plot([observed, forecast], [y, y], color=REFERENCE, zorder=1)
        for x, face in ((observed, model.colour), (forecast, "white")):
            ax.plot(x, y, marker=model.marker, color=model.colour, markerfacecolor=face, linestyle="none", zorder=3)
        if index % 3 == 1:  # the name stands beside the middle row of the model
            ax.annotate(model.label, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-30, 0),
                        textcoords="offset points", ha="right", va="center")
        ticks.append((y, f"B = {row['n_solutions']}"))
    ax.set_yticks(*zip(*ticks))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(ticks[-1][0] - 0.6, 0.6)
    ax.set_xlim(55, 100)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_xlabel("breadth (%)")
    keys = [Line2D([], [], marker="o", color=REFERENCE, linestyle="none", label="observed"),
            Line2D([], [], marker="o", color=REFERENCE, markerfacecolor="white", linestyle="none",
                   label="forecast at observed valid counts")]
    legend_top(fig, keys, x=(left + width / 2 - 0.6) / COLUMN_WIDTH, ncol=2, handlelength=1.0, columnspacing=1.2)
    return fig
