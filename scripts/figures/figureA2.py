"""Figure A2: free and cued generation by solution rank for every task, number of solutions and model."""

from __future__ import annotations

from matplotlib.figure import Figure

from figure2 import draw_ranks, rank_keys
from style import CM, LABEL_SIZE, MODELS, PAGE_WIDTH, add_axes, add_panel_letters, add_text, model_keys, new_figure

HEIGHT = 11.3
ROW, ROW_GAP, LEFT, COLUMN_GAP = 1.9, 0.3, 1.4, 0.3
BLOCKS = {  # top edge, task name, numbers of solutions, meaning of the ranks
    "symbolic": (10.75, "Symbolic", (2, 4, 6), "solution rank in name order"),
    "zebra": (5.35, "ZebraLogic", (2, 3, 4), "solution rank by free-generation frequency"),
}


def draw() -> Figure:
    fig = new_figure(PAGE_WIDTH, HEIGHT)
    models = tuple(MODELS)
    corners = []
    for task, (top, name, sizes, meaning) in BLOCKS.items():
        x, shared = LEFT, None
        for size in sizes:
            width = (size + 0.6) * 0.98
            # The three main models are drawn above and the other three below.
            for row, group in enumerate((models[:3], models[3:])):
                ax = add_axes(fig, x, top - ROW - row * (ROW + ROW_GAP), width, ROW, sharey=shared)
                shared = shared or ax
                draw_ranks(ax, task, size, group)
                if size == sizes[0]:
                    ax.set_ylabel("share of\nrequests (%)")
                else:
                    ax.tick_params(labelleft=False)
                if row == 0:
                    ax.set_title(f"{name}, B = {size}")
                    ax.tick_params(labelbottom=False)
            x += width + COLUMN_GAP
        corners.append(shared)
        add_text(fig, (LEFT + x - COLUMN_GAP) / 2, top - 2 * ROW - ROW_GAP - 0.62, meaning, ha="center", va="top",
                 fontsize=LABEL_SIZE, fontweight="bold")
    middle = BLOCKS["zebra"][0] - ROW - ROW_GAP / 2
    fig.legend(handles=model_keys() + rank_keys(), loc="center left", handlelength=1.8, labelspacing=0.6,
               bbox_to_anchor=(12.85 * CM / fig.get_figwidth(), middle * CM / fig.get_figheight()))
    add_panel_letters(fig, dict(zip("AB", corners)), align=False)
    return fig
