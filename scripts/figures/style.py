"""Sizes, colours and small helpers shared by all figures.

Every figure uses the same text sizes, one marker size and one line width, at the column width (7.7 cm) or
the page width (16 cm) of the paper. Positions are in centimetres from the lower-left corner. The text is
set in Liberation Sans (package fonts-liberation on Debian and Ubuntu), which has the metrics of Arial.
Without either font, Matplotlib uses its own DejaVu Sans, which is wider, so that some labels overlap.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parents[2] / "results" / "figures"

CM = 1 / 2.54  # one centimetre in inches
COLUMN_WIDTH, PAGE_WIDTH = 7.7, 16.0
TEXT_SIZE, LABEL_SIZE, LETTER_SIZE = 7.0, 7.5, 8.0  # points: ticks and notes, axis labels and titles, panel letters
MARKER_SIZE, LINE_WIDTH = 4.0, 0.75  # points

TEXT = "#1a1a1a"
INK = "#222222"  # markers and glyphs that do not belong to one model
AXIS = "#3d3d3d"
GRID = "#e4e4e4"
REFERENCE = "#7a7a7a"  # zero lines and rules between groups


class ModelStyle(NamedTuple):
    label: str
    colour: str
    marker: str


# The order of the models in every legend and row; the first three are the main models.
MODELS = {
    "qwen3-1.7b": ModelStyle("Qwen3-1.7B", "#0072B2", "o"),
    "olmo-3.1-32b": ModelStyle("OLMo-3.1-32B", "#D55E00", "s"),
    "gpt-oss-20b": ModelStyle("gpt-oss-20b", "#009E73", "^"),
    "gpt-oss-120b": ModelStyle("gpt-oss-120b", "#CC79A7", "D"),
    "qwen3-30b-a3b": ModelStyle("Qwen3-30B-A3B", "#56B4E9", "v"),
    "gemma-4-26b-a4b": ModelStyle("Gemma-4-26B-A4B", "#E69F00", "P"),
}


def read_rows(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def points(row: Mapping[str, str]) -> tuple[float, float, float]:
    """Estimate and interval limits of a row in percentage points."""
    return 100 * float(row["estimate"]), 100 * float(row["low"]), 100 * float(row["high"])


def new_figure(width: float, height: float) -> Figure:
    """An empty figure of the given size in centimetres, with the common style and Matplotlib's other defaults."""
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": TEXT_SIZE, "legend.fontsize": TEXT_SIZE,
        "xtick.labelsize": TEXT_SIZE, "ytick.labelsize": TEXT_SIZE,
        "axes.titlesize": LABEL_SIZE, "axes.labelsize": LABEL_SIZE,
        "axes.titleweight": "bold", "axes.labelweight": "bold",
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
        "axes.edgecolor": AXIS, "xtick.color": AXIS, "ytick.color": AXIS,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": LINE_WIDTH, "lines.linewidth": LINE_WIDTH, "patch.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE, "lines.markeredgewidth": LINE_WIDTH,
        "xtick.major.width": LINE_WIDTH, "ytick.major.width": LINE_WIDTH,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
        "axes.labelpad": 2.0, "axes.titlepad": 3.0,
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderpad": 0.0, "legend.borderaxespad": 0.0,
        "pdf.fonttype": 42,  # embed TrueType fonts, so that the text stays text
    })
    return plt.figure(figsize=(width * CM, height * CM))


def add_axes(fig: Figure, x: float, y: float, width: float, height: float, **options) -> Axes:
    """Axes at a position in centimetres."""
    w, h = fig.get_figwidth(), fig.get_figheight()
    return fig.add_axes([x * CM / w, y * CM / h, width * CM / w, height * CM / h], **options)


def add_text(fig: Figure, x: float, y: float, text: str, **options) -> None:
    """Text at a position in centimetres."""
    fig.text(x * CM / fig.get_figwidth(), y * CM / fig.get_figheight(), text, **options)


def add_grid(ax: Axes, axis: str) -> None:
    """Light grid lines at the ticks of one axis, beneath the data."""
    ax.grid(True, axis=axis, color=GRID, linewidth=LINE_WIDTH, zorder=0)
    ax.set_axisbelow(True)


def model_keys(models: Iterable[str] = MODELS) -> list[Line2D]:
    """Legend entries of the models."""
    return [Line2D([], [], linestyle="none", marker=MODELS[m].marker, color=MODELS[m].colour, label=MODELS[m].label)
            for m in models]


def legend_top(fig: Figure, handles: Sequence[Line2D], *, x: float = 0.5, below: float = 0.06, **options) -> None:
    """A centred legend whose top edge lies ``below`` centimetres under the top of the figure."""
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x, 1 - below * CM / fig.get_figheight()), **options)


def add_panel_letters(fig: Figure, panels: Mapping[str, Axes], *, align: bool = True) -> None:
    """Bold letters at the top-left corners of the panels, measured with their tick and axis labels.

    With ``align`` all letters stand at the height of the highest one.
    """
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    corners = {}
    for letter, ax in panels.items():
        box = ax.get_tightbbox(fig.canvas.get_renderer())
        corners[letter] = to_figure.transform((box.x0, box.y1))
    top = max(y for _, y in corners.values())
    for letter, (x, y) in corners.items():
        fig.text(max(x, 0.0), top if align else y, letter, fontsize=LETTER_SIZE, fontweight="bold", ha="left", va="top")
