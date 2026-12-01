"""Redraw the figures of the paper from the numbers in results/figures.

    python scripts/figures/make_figures.py                      all figures
    python scripts/figures/make_figures.py --only figure2       one figure

Each figure is written as PDF and PNG. The data files hold shares and differences of shares as proportions.
They are results of our analysis of the individual responses, which are not part of this package:

    figure1_replies.csv          Figure 1    replies per model, prompt and arrangement
    figure2_concentration.csv    Figure 2A   modal share minus its uniform expectation
    figure2_shared_defaults.csv  Figure 2B   problems on which two models share a default (also Table A5)
    figure2_rank_profiles.csv    Figure 2C   free share and cued success by solution rank (also Figure A2)
    figure3_order_effects.csv    Figure 3    effects of predicted, reversed and specified orders
    figure4_interventions.csv    Figure 4    changes in breadth and validity (also Figure A4)
    figureA1_example.json        Figure A1   one Symbolic problem and two searches of it
    figureA3_forecasts.csv       Figure A3   observed and forecast breadth on ZebraLogic

``low`` and ``high`` are the limits of the interval at the given ``level``. The script needs Matplotlib. The
paper used version 3.6.3 with the font Liberation Sans; other versions space the text slightly differently,
and other fonts can make labels overlap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import figure1
import figure2
import figure3
import figure4
import figureA1
import figureA2
import figureA3
from style import DATA, plt

FIGURES = {
    "figure1": figure1.draw,
    "figure2": figure2.draw,
    "figure3": figure3.draw,
    "figure4": figure4.draw,
    "figureA1": figureA1.draw,
    "figureA2": figureA2.draw,
    "figureA3": figureA3.draw,
    "figureA4": figure4.draw_all_interventions,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw the figures of the paper.")
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES), metavar="FIGURE")
    parser.add_argument("--output", type=Path, default=DATA, help="folder for the PDF and PNG files")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name in arguments.only:
        figure = FIGURES[name]()
        # Without these entries the files would record the software version and the time of drawing.
        figure.savefig(arguments.output / f"{name}.pdf",
                       metadata={"Creator": None, "Producer": None, "CreationDate": None})
        figure.savefig(arguments.output / f"{name}.png", dpi=300, metadata={"Software": None})
        plt.close(figure)
        print(arguments.output / f"{name}.pdf")


if __name__ == "__main__":
    main()
