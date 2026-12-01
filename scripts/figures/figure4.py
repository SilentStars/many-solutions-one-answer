"""Figures 4 and A4: changes in breadth and validity under each intervention.

Each row is one intervention and each lane one model. Breadth gains have 95% intervals. Validity changes have
90% intervals, because the pre-specified joint tests ask whether the lower limit lies above minus the margin
(3 points on the Symbolic task, 5 on ZebraLogic); the shading marks that region. An open marker means that the
joint test of breadth and validity did not pass. The requests for randomness have no such test. For the
random-choice instruction, the two later models have 95% intervals on both axes, and the earlier models have
none on ZebraLogic.
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from style import (CM, GRID, INK, LABEL_SIZE, LETTER_SIZE, LINE_WIDTH, MODELS, PAGE_WIDTH, REFERENCE, TEXT_SIZE,
                   add_axes, add_text, legend_top, model_keys, new_figure, points, read_rows)

GROUPS = {  # the interventions that change the order, and the requests for randomness
    "order": {"randomised": "randomised\npresentation", "randomised_renamed": "randomised, with\nrenamed entities",
              "random_order": "random search\norder"},
    "randomness": {"random_choice": "random-choice\ninstruction", "temperature_plus_0.25": "temperature\n+0.25",
                   "enumerate_then_choose": "enumerate,\nthen choose"},
}
FIGURE_4 = ("randomised", "random_order", "random_choice", "temperature_plus_0.25")
FIGURE_A4 = tuple(condition for group in GROUPS.values() for condition in group)

SCALES = {  # axis limits, ticks and label
    "breadth": ((-16, 56), (0, 20, 40), "breadth gain (points)"),
    "validity": ((-12.5, 6.5), (-10, -5, 0, 5), "validity change (points)"),
}
MARGINS = {"symbolic": 3, "zebra": 5}
PANELS = (  # left edge and width of the axes in centimetres, task and measure
    (2.75, 3.15, "symbolic", "breadth"), (6.2, 2.75, "symbolic", "validity"),
    (9.5, 3.15, "zebra", "breadth"), (12.95, 2.75, "zebra", "validity"),
)
LANE, PADDING = 0.18, 0.32  # distance between two models and space above and below them, in axis units


def row_edges(rows: list[dict[str, str]], conditions: tuple[str, ...]) -> tuple[dict, dict]:
    """The lane of every model and the top and bottom edge of every row, from zero downwards."""
    lanes, edges, top = {}, {}, 0.0
    for condition in conditions:
        models = [model for model in MODELS if any(r["condition"] == condition and r["model"] == model for r in rows)]
        lanes |= {(condition, model): top - PADDING - i * LANE for i, model in enumerate(models)}
        bottom = top - (len(models) - 1) * LANE - 2 * PADDING
        edges[condition] = (top, bottom)
        top = bottom
    return lanes, edges


def draw_change(ax: Axes, row: dict[str, str], y: float) -> None:
    """One estimate with its interval, or an arrow if both lie beyond the left end of the axis."""
    model = MODELS[row["model"]]
    face = "white" if row["joint_test"] == "not passed" else model.colour
    if not row["low"]:  # a descriptive comparison without a stored interval
        ax.plot(100 * float(row["estimate"]), y, marker=model.marker, color=model.colour, linestyle="none", zorder=3)
        return
    estimate, low, high = points(row)
    left = SCALES[row["measure"]][0][0]
    if high < left:
        ax.annotate("", xy=(left, y), xytext=(left + 3.6, y), annotation_clip=False, zorder=3,
                    arrowprops={"arrowstyle": "-|>", "color": model.colour, "lw": LINE_WIDTH, "mutation_scale": 6,
                                "shrinkA": 0, "shrinkB": 0})
        ax.text(left + 4.0, y, f"{estimate:.1f}".replace("-", "−"), ha="left", va="center", color=INK)
        return
    ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]], fmt=model.marker, color=model.colour,
                markerfacecolor=face, zorder=3 if row["joint_test"] == "none" else 4)


def draw_figure(conditions: tuple[str, ...], height: float) -> Figure:
    fig = new_figure(PAGE_WIDTH, height)
    rows = read_rows("figure4_interventions.csv")
    lanes, edges = row_edges(rows, conditions)
    groups = {name: [c for c in members if c in conditions] for name, members in GROUPS.items()}
    bottom, axes_height = 0.8, height - 0.8 - 1.45
    heading = {"va": "bottom", "fontweight": "bold"}
    for index, (left, width, task, measure) in enumerate(PANELS):
        ax = add_axes(fig, left, bottom, width, axes_height)
        limits, ticks, label = SCALES[measure]
        if measure == "validity":
            ax.axvspan(-MARGINS[task], limits[1], color="#ebebeb", linewidth=0, zorder=0)
        ax.axvline(0, color=REFERENCE, zorder=1)
        for row in rows:
            if (row["task"], row["measure"]) == (task, measure) and row["condition"] in conditions:
                draw_change(ax, row, lanes[row["condition"], row["model"]])
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_xlabel(label)
        ax.set_ylim(edges[conditions[-1]][1], 0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for condition in conditions[:-1]:  # a darker rule separates the two groups
            last = condition == groups["order"][-1]
            ax.axhline(edges[condition][1], color=REFERENCE if last else GRID, zorder=1 if last else 0)
        if index == 0:
            label_rows(ax, edges, groups)
    top = bottom + axes_height + 0.12
    for letter, x, name, centre in (("A", 0.0, "Symbolic", 5.85), ("B", 9.2, "ZebraLogic", 12.6)):
        add_text(fig, centre, top, name, ha="center", fontsize=LABEL_SIZE, **heading)
        add_text(fig, x, top, letter, ha="left", fontsize=LETTER_SIZE, **heading)
    legend_top(fig, model_keys(), ncol=len(MODELS), handlelength=0.9, columnspacing=1.6)
    open_marker = Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="white",
                         label="pre-specified test not passed (validity loss not excluded)")
    legend_top(fig, [open_marker], below=0.42, handlelength=0.9)
    return fig


def label_rows(ax: Axes, edges: dict[str, tuple[float, float]], groups: dict[str, list[str]]) -> None:
    """Names of the interventions beside the first axes, and of the two groups at the edge of the figure."""
    edge = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for group, members in groups.items():
        for condition in members:
            ax.annotate(GROUPS[group][condition], xy=(0, sum(edges[condition]) / 2), xycoords=("axes fraction", "data"),
                        xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=TEXT_SIZE,
                        linespacing=1.0)
        middle = (edges[members[0]][0] + edges[members[-1]][1]) / 2
        ax.text(0.08 * CM / ax.figure.get_figwidth(), middle, group, transform=edge, rotation=90, ha="left",
                va="center", fontsize=LABEL_SIZE, fontweight="bold")


def draw() -> Figure:
    return draw_figure(FIGURE_4, 5.0)


def draw_all_interventions() -> Figure:
    return draw_figure(FIGURE_A4, 6.0)
