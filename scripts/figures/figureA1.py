"""Figure A1: one Symbolic problem with four valid solutions, and two ordered searches of it.

It is the first held-out problem on which the two searches reach different first solutions.
"""

from __future__ import annotations

import json

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from style import COLUMN_WIDTH, DATA, INK, LABEL_SIZE, new_figure

HEIGHT = 4.3
SEARCHES = {"name_order": ("name order", "o"), "static_mrv_by_listing": ("fewest candidates first (MRV)", "X")}
CELL = 0.4
LEFT = 1.96  # left edge of the grid


def draw() -> Figure:
    fig = new_figure(COLUMN_WIDTH, HEIGHT)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, COLUMN_WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_axis_off()
    problem = json.loads((DATA / "figureA1_example.json").read_text(encoding="utf-8"))
    entities, values, searches = problem["entities"], problem["values"], problem["searches"]
    centred, bold = {"ha": "center", "va": "center"}, {"fontweight": "bold"}

    # The grid: a cell is grey if a fact excludes the value for the entity.
    ax.text(1.54, HEIGHT - 0.31, "One problem, four valid solutions", fontsize=LABEL_SIZE, va="baseline", **bold)
    top = HEIGHT - 1.38
    x_of = {value: LEFT + (j + 0.5) * CELL for j, value in enumerate(values)}
    y_of = {entity: top - (i + 0.5) * CELL for i, entity in enumerate(entities)}

    def cell(entity: str, value: str, **options) -> None:
        ax.add_patch(Rectangle((x_of[value] - CELL / 2, y_of[entity] - CELL / 2), CELL, CELL, **options))

    for value in values:
        ax.text(x_of[value], top + 0.07, value, ha="center", va="bottom")
    for entity in entities:
        for value in values:
            allowed = value in problem["candidates"][entity]
            cell(entity, value, facecolor="white" if allowed else "#d4d4d4", edgecolor="#b8b8b8", zorder=1)
        ax.text(LEFT - 0.08, y_of[entity], entity, ha="right", va="center")

    # Beside the grid: the number of candidates and the step at which each search visits the entity.
    count_x = LEFT + 5 * CELL + 0.72
    step_x = dict(zip(SEARCHES, (count_x + 0.9, count_x + 1.26)))
    ax.text(count_x, top + 0.07, "candidates", ha="center", va="bottom", **bold)
    ax.text(count_x + 1.08, HEIGHT - 0.46, "visit\norder", ha="center", va="top", linespacing=1.0, **bold)
    for entity in entities:
        ax.text(count_x, y_of[entity], str(len(problem["candidates"][entity])), **centred)
    for name, (_, marker) in SEARCHES.items():
        ax.plot(step_x[name], top + 0.2, marker=marker, color=INK, linestyle="none")
        for step, entity in enumerate(searches[name]["visits"], 1):
            ax.text(step_x[name], y_of[entity], str(step), **centred)

    # The first solution of each search; the cells where the two differ are outlined.
    first_solutions = zip(entities, *(searches[name]["first_solution"] for name in SEARCHES))
    for entity, *chosen in first_solutions:
        same = chosen[0] == chosen[1]
        for value, shift, (_, marker) in zip(chosen, (-0.09, 0.09), SEARCHES.values()):
            ax.plot(x_of[value] + shift * same, y_of[entity], marker=marker, color=INK, linestyle="none", zorder=4)
            if not same:
                cell(entity, value, facecolor="none", edgecolor=INK, zorder=3)

    for line, (label, marker) in enumerate(SEARCHES.values()):
        y = top - 5 * CELL - 0.36 - line * 0.34
        ax.plot(1.7, y, marker=marker, color=INK, linestyle="none")
        ax.text(1.88, y, label, ha="left", va="center")
    return fig
