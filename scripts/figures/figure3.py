"""Figure 3: testing the ordered-search explanation.

Every mark is a difference between two shares of all requests, in points, with a 95% interval (90% for the
calendar and trip tasks). Panel A compares the shares of two predicted solutions: MRV-like against name order,
and fewest candidates against most mentions first. Panel B gives the change in the share of the predicted
solution when an order in the prompt is reversed. Panel C gives the gain of the solution that is reached first
by a search order stated in the prompt.
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory

from style import (CM, LABEL_SIZE, MODELS, PAGE_WIDTH, REFERENCE, add_axes, add_grid, add_panel_letters, legend_top,
                   model_keys, new_figure, points, read_rows)

LANE = 0.2  # distance between two models, in centimetres
# For each panel: left edge and width of the axes, title, tests (centre on the x axis, label) and the task
# names below them (left and right end of the zone). All in centimetres from the left edge of the axes.
PANELS = {
    "A": (1.25, 3.75, "predicting the default",
          {"symbolic.heldout_prediction": (0.66, "MRV-like −\nname order"),
           "symbolic.restated_facts": (1.92, "restated\nfacts"),
           "symbolic.disjunctive_fact": (3.1, "disjunctive\nfact")},
          {"Symbolic, held-out problems": (0.0, 3.75)}),
    "B": (5.3, 4.1, "reversed order",
          {"symbolic.declaration_order": (0.68, "declaration\norder"),
           "symbolic.listing_order": (2.12, "exclusion\nlisting"),
           "zebra.reversed_value_order": (3.45, "value\norder")},
          {"Symbolic": (0.0, 2.8), "ZebraLogic": (2.8, 4.1)}),
    "C": (9.7, 6.25, "specified order",
          {"symbolic.specified_order": (0.55, "both\norders"),
           "symbolic.specified_entity_order": (1.4, "entity\norder"),
           "symbolic.specified_value_order": (2.17, "value\norder"),
           "zebra.specified_order": (3.32, "all\norders"),
           "calendar.stated_order": (4.8, "time\norder"),
           "trip.stated_order": (5.9, "city\norder")},
          {"Symbolic": (0.0, 2.6), "ZebraLogic": (2.6, 4.05), "Calendar": (4.05, 5.55), "Trip": (5.55, 6.25)}),
}


def draw_panel(ax: Axes, rows: list[dict[str, str]], letter: str) -> None:
    _, width, title, tests, zones = PANELS[letter]
    for test, (centre, _) in tests.items():
        members = [row for row in rows if row["test"] == test]
        for position, row in enumerate(members):
            model = MODELS[row["model"]]
            estimate, low, high = points(row)
            x = centre + (position - (len(members) - 1) / 2) * LANE
            ax.errorbar(x, estimate, yerr=[[estimate - low], [high - estimate]], fmt=model.marker, color=model.colour,
                        zorder=3)
    ax.axhline(0, color=REFERENCE, zorder=1)
    ax.set_xlim(0, width)
    ax.set_xticks([centre for centre, _ in tests.values()], [label for _, label in tests.values()])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-25, 100)
    ax.set_yticks([-20, 0, 20, 40, 60, 80, 100])
    add_grid(ax, "y")
    ax.set_title(title)
    below = blended_transform_factory(ax.transData, ax.figure.transFigure)
    for task, (left, right) in zones.items():
        if left:
            ax.axvline(left, color=REFERENCE, zorder=1)
        ax.text((left + right) / 2, 0.12 * CM / ax.figure.get_figheight(), task, transform=below, ha="center",
                va="bottom", fontsize=LABEL_SIZE, fontweight="bold")


def draw() -> Figure:
    fig = new_figure(PAGE_WIDTH, 5.0)
    rows = read_rows("figure3_order_effects.csv")
    axes: dict[str, Axes] = {}
    for letter, (left, width, *_) in PANELS.items():
        axes[letter] = add_axes(fig, left, 1.15, width, 3.0, sharey=axes.get("A"))
        draw_panel(axes[letter], rows, letter)
    first = axes["A"]
    first.set_ylabel("difference in share\n(points)", linespacing=1.0)
    first.axvline(1.3, color=REFERENCE, zorder=1)
    first.text((1.3 + 3.75) / 2, 97, "candidate −\nmention count", ha="center", va="top", linespacing=1.0)
    for letter in "BC":
        axes[letter].tick_params(labelleft=False)
    legend_top(fig, model_keys(), ncol=len(MODELS), handlelength=0.9, columnspacing=1.6)
    add_panel_letters(fig, axes)
    return fig
