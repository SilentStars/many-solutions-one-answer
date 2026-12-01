"""Figure 2: concentrated defaults and recoverable alternatives.

Panel A: the modal share among valid outputs minus the share expected under uniform sampling, for every
task and model, with 95% intervals (90% for the public benchmarks). Panel B: the share of problems on which
two models have the same default, for the Symbolic task below the diagonal and for ZebraLogic above it.
Panel C: the share of requests that give each solution in free generation, and when the model is cued towards
it, for the three main models. Symbolic solutions are ranked in name order. ZebraLogic solutions are ranked by
their frequency in free generation, so that the solid curve falls by construction.
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

from style import (GRID, INK, LABEL_SIZE, MODELS, PAGE_WIDTH, REFERENCE, TEXT, TEXT_SIZE, add_axes, add_grid,
                   add_panel_letters, add_text, legend_top, model_keys, new_figure, points, read_rows)

BOTTOM, HEIGHT = 0.95, 3.95  # of the axes, in centimetres
LANE = 0.135  # distance between two models in a row of panel A, in centimetres
FACETS = {  # row labels by task and number of solutions
    "Controlled tasks": {("symbolic", "2"): "Symbolic\nB = 2", ("symbolic", "4"): "Symbolic\nB = 4",
                         ("symbolic", "6"): "Symbolic\nB = 6", ("zebra", ""): "ZebraLogic"},
    "Public benchmarks": {("calendar", ""): "Calendar", ("colouring", ""): "Colouring", ("trip", ""): "Trip\nplanning"},
}
LOW, HIGH = "#e8f0f8", "#1c5a9c"  # colours of 60% and 100% in panel B
CUED_DASHES = (0, (2.6, 1.4))
MAIN_MODELS = tuple(MODELS)[:3]


def draw_concentration(ax: Axes, title: str, labels: dict[tuple[str, str], str]) -> None:
    """Panel A: one row per task, one lane per model."""
    cells = read_rows("figure2_concentration.csv")
    lane = LANE / (HEIGHT / len(labels))
    for index, group in enumerate(labels):
        rows = [row for row in cells if (row["task"], row["n_solutions"]) == group]
        for position, row in enumerate(rows):
            model = MODELS[row["model"]]
            estimate, low, high = points(row)
            y = index + (position - (len(rows) - 1) / 2) * lane
            ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]], fmt=model.marker, color=model.colour,
                        zorder=3)
        if index:
            ax.axhline(index - 0.5, color=GRID, zorder=0)
    ax.axvline(0, color=REFERENCE, zorder=1)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), list(labels.values()), linespacing=1.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-3, 63)
    ax.set_xticks([0, 20, 40, 60])
    add_grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_title(title)


def shade(percent: float) -> str:
    """Fill of a cell in panel B: a linear ramp from 60% to 100%."""
    share = min(max((percent - 60) / 40, 0.0), 1.0)
    return to_hex(tuple(a + (b - a) * share for a, b in zip(to_rgb(LOW), to_rgb(HIGH))))


def text_colour(fill: str) -> str:
    """White or dark text, whichever has the higher contrast ratio (WCAG 2) with the fill."""

    def luminance(colour: str) -> float:
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(colour)]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    background = luminance(fill) + 0.05
    return "white" if 1.05 / background > background / (luminance(TEXT) + 0.05) else TEXT


def draw_shared_defaults(ax: Axes) -> None:
    """Panel B: a matrix with the models in the legend's order."""
    same = {(row["task"], frozenset((row["model_a"], row["model_b"]))): 100 * float(row["same"])
            for row in read_rows("figure2_shared_defaults.csv")}
    size, gap = len(MODELS), 0.07
    for i, first in enumerate(MODELS):
        for j, second in enumerate(MODELS):
            if i == j:
                ax.plot(j + 0.5, i + 0.5, marker=MODELS[first].marker, color=MODELS[first].colour, zorder=3)
                continue
            percent = same["symbolic" if i > j else "zebra", frozenset((first, second))]
            fill = shade(percent)
            ax.add_patch(Rectangle((j + gap / 2, i + gap / 2), 1 - gap, 1 - gap, facecolor=fill, linewidth=0, zorder=1))
            ax.text(j + 0.5, i + 0.52, f"{percent:.0f}", ha="center", va="center", fontsize=TEXT_SIZE,
                    fontweight="bold", color=text_colour(fill), zorder=2)
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    # The task names stand beside their triangles, each with a small corner glyph.
    corner, label = 0.34, {"fontsize": LABEL_SIZE, "fontweight": "bold"}
    glyphs = [[(size - corner, -0.2 - corner), (size, -0.2 - corner), (size, -0.2)],
              [(0, size + 0.2), (0, size + 0.2 + corner), (corner, size + 0.2 + corner)]]
    for glyph in glyphs:
        ax.add_patch(Polygon(glyph, closed=True, facecolor=INK, linewidth=0, clip_on=False))
    ax.text(size - corner - 0.12, -0.14, "ZebraLogic", ha="right", va="bottom", **label)
    ax.text(corner + 0.12, size + 0.14, "Symbolic", ha="left", va="top", **label)


def draw_ranks(ax: Axes, task: str, n_solutions: int, models: tuple[str, ...] = MAIN_MODELS) -> None:
    """Panel C, also used by Figure A2: free (filled) and cued generation (open) by solution rank."""
    rows = [row for row in read_rows("figure2_rank_profiles.csv")
            if row["task"] == task and int(row["n_solutions"]) == n_solutions]
    for name, shift in zip(models, (-0.13, 0.0, 0.13)):
        model = MODELS[name]
        profile = [row for row in rows if row["model"] == name]
        ranks = [int(row["rank"]) + shift for row in profile]
        for column, dashes, face, zorder in (("free_share", "-", model.colour, 3),
                                             ("cued_success", CUED_DASHES, "white", 2)):
            ax.plot(ranks, [100 * float(row[column]) for row in profile], color=model.colour, linestyle=dashes,
                    marker=model.marker, markerfacecolor=face, zorder=zorder)
    ax.set_xlim(0.5, n_solutions + 0.5)
    ax.set_xticks(range(1, n_solutions + 1))
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "", "50", "", "100"])
    add_grid(ax, "y")


def rank_keys() -> list[Line2D]:
    """Legend entries of the two line styles."""
    return [Line2D([], [], color=REFERENCE, marker="o", label="free generation"),
            Line2D([], [], color=REFERENCE, marker="o", markerfacecolor="white", linestyle=CUED_DASHES,
                   label="cued generation")]


def draw() -> Figure:
    fig = new_figure(PAGE_WIDTH, 6.0)
    controlled, public = (add_axes(fig, x, BOTTOM, 1.9, HEIGHT) for x in (1.42, 4.72))
    matrix = add_axes(fig, 7.4, BOTTOM + (HEIGHT - 3.2) / 2, 3.2, 3.2)
    symbolic, zebra = add_axes(fig, 11.55, BOTTOM, 2.35, HEIGHT), add_axes(fig, 14.1, BOTTOM, 1.7, HEIGHT)
    for ax, (title, labels) in zip((controlled, public), FACETS.items()):
        draw_concentration(ax, title, labels)
    draw_shared_defaults(matrix)
    draw_ranks(symbolic, "symbolic", 6)
    draw_ranks(zebra, "zebra", 4)
    symbolic.set_title("Symbolic")
    symbolic.set_ylabel("share of requests (%)")
    zebra.set_title("ZebraLogic")
    zebra.tick_params(labelleft=False)
    for x, label in ((4.02, "modal share above uniform (points)"), (9.0, "same default (% of problems)"),
                     (12.725, "name-order rank"), (14.95, "frequency rank")):
        add_text(fig, x, 0.12, label, ha="center", va="bottom", fontsize=LABEL_SIZE, fontweight="bold")
    legend_top(fig, model_keys() + rank_keys(), ncol=4, handlelength=1.4, columnspacing=1.4)
    add_panel_letters(fig, {"A": controlled, "B": matrix, "C": symbolic})
    return fig
