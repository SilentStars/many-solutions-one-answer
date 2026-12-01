"""Does the reasoning get longer with the number of dead ends of a search? (post hoc, descriptive)

    python scripts/checks/reasoning_length.py

A depth-first search gives up some partial assignments, its dead ends, before it reaches its first solution. If the
reasoning followed the search, it should be longer where there are more of them. We take the valid answers of the
three main models that give the solution predicted by the primary procedure of the model, 31,589 in total, and count
the dead ends of this procedure and, for comparison, those of name order. The script computes three things:

"all"                                 the slope of the log number of reasoning tokens on the dead ends, adjusted for
                                      the number of solutions B, in a least-squares regression
"mrv_changed", "name_order_changed"   the slope of the difference between two presentations of a held-out problem that
                                      differ only in value labels: one of these two minus the problem as generated,
                                      with the same draw number
"error"                               the root mean squared error when the first regression predicts the responses to a
                                      structural class of problems that it has not seen

The intervals resample whole classes. results/checks/reasoning_tokens.csv holds the draw numbers and the number of
reasoning tokens of the responses. The data are the free generation on the 72 main problems in four presentations,
the 48 held-out problems, and the experiment with other value labels: the words of the paper ("word_labels") and the
letters P to T ("letter_labels"), which the paper does not report. The results go to reasoning_length.csv beside it.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from searchorder.analysis import read_csv  # noqa: E402
from searchorder.models import model as settings  # noqa: E402
from searchorder.symbolic.problems import AS_GENERATED, load_problems  # noqa: E402
from searchorder.symbolic.procedures import dead_ends  # noqa: E402

CHECKS = ROOT / "results" / "checks"
SEED, RESAMPLES = 5_000_001, 2000
PROCEDURES = ("primary", "name_order")
PAIRS = ("mrv_changed", "name_order_changed")


class Response(NamedTuple):
    cluster: str
    solutions: int
    log_tokens: float
    dead_ends: dict[str, int]  # of the two procedures


def responses() -> dict[str, dict[tuple[str, str, int], Response]]:
    """The responses of each model by problem, presentation and draw."""
    problems = {problem.id: problem for split in ("main", "heldout") for problem in load_problems(split)}
    found: dict[str, dict[tuple[str, str, int], Response]] = defaultdict(dict)
    for row in read_csv(CHECKS / "reasoning_tokens.csv"):
        problem, presentation = problems[row["problem"]], row["unit"] or row["condition"]
        # The other labels have the order of the values that they replace, so the searches do not change.
        relabelled = presentation in ("word_labels", "letter_labels")
        shown = AS_GENERATED if relabelled else problem.presentations[presentation]
        primary = settings(row["model"])["primary_procedure"]
        effort = {"primary": dead_ends(problem, primary, shown), "name_order": dead_ends(problem, "name_order", shown)}
        # The original analysis made each problem with other labels a class of its own.
        cluster = problem.hashed_name if relabelled else problem.structural_class
        for draw, tokens in zip(row["draws"].split(), row["tokens"].split(), strict=True):
            key = problem.id, presentation, int(draw)
            found[row["model"]][key] = Response(cluster, problem.n_solutions, float(np.log(int(tokens))), effort)
    return found


class Regression:
    """Least squares with an intercept, from sums over the clusters, so that resampling them is fast."""

    def __init__(self, target: list[float], clusters: list[str], *predictors: list[int]):
        self.x = np.column_stack([np.ones(len(target)), *predictors])
        self.y = np.array(target)
        names, self.cluster = np.unique(clusters, return_inverse=True)
        self.xx = np.zeros((len(names), self.x.shape[1], self.x.shape[1]))
        self.xy = np.zeros((len(names), self.x.shape[1], 1))
        np.add.at(self.xx, self.cluster, self.x[:, :, None] * self.x[:, None, :])
        np.add.at(self.xy, self.cluster, (self.x * self.y[:, None])[:, :, None])

    def slope(self) -> tuple[float, float, float]:
        """Coefficient of the first predictor and its 95% interval."""
        chosen = np.random.default_rng(SEED).integers(0, len(self.xx), size=(RESAMPLES, len(self.xx)))
        resampled = np.linalg.solve(self.xx[chosen].sum(axis=1), self.xy[chosen].sum(axis=1))[:, 1, 0]
        low, high = np.quantile(resampled, [0.025, 0.975])
        return float(np.linalg.solve(self.xx.sum(axis=0), self.xy.sum(axis=0))[1, 0]), float(low), float(high)

    def error(self) -> float:
        """Root mean squared error of the predictions for clusters that are left out one at a time."""
        without = np.linalg.solve(self.xx.sum(axis=0) - self.xx, self.xy.sum(axis=0) - self.xy)[:, :, 0]
        return float(np.sqrt(np.mean((self.y - (self.x * without[self.cluster]).sum(axis=1)) ** 2)))


def recompute() -> list[dict[str, str | int | float]]:
    """All slopes and errors, rounded to six decimals."""
    results: list[dict[str, str | int | float]] = []

    def add(model: str, procedure: str, analysis: str, count: int, *values: float) -> None:
        rounded = [round(value, 6) for value in values] + [""] * (3 - len(values))
        results.append({"model": model, "procedure": procedure, "analysis": analysis, "responses": count,
                        **dict(zip(("estimate", "low", "high"), rounded))})

    for model, found in responses().items():
        for procedure in PROCEDURES:
            rows = list(found.values())
            regression = Regression([r.log_tokens for r in rows], [r.cluster for r in rows],
                                    [r.dead_ends[procedure] for r in rows], [r.solutions for r in rows])
            add(model, procedure, "all", len(rows), *regression.slope())
            for name in PAIRS:
                pairs = [(r, found[problem, "as_generated", draw]) for (problem, presentation, draw), r in found.items()
                         if presentation == name and (problem, "as_generated", draw) in found]
                regression_of_pairs = Regression(
                    [new.log_tokens - old.log_tokens for new, old in pairs], [old.cluster for _, old in pairs],
                    [new.dead_ends[procedure] - old.dead_ends[procedure] for new, old in pairs])
                add(model, procedure, name, len(pairs), *regression_of_pairs.slope())
            add(model, procedure, "error", len(rows), regression.error())
    return results


def main() -> None:
    results = recompute()
    with (CHECKS / "reasoning_length.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Change in the log number of reasoning tokens for each dead end")
    print(f"{'model':<14}{'dead ends of':<14}{'responses':<20}{'number':>7}   slope")
    for row in results:
        if row["analysis"] != "error":
            print(f"{row['model']:<14}{row['procedure']:<14}{row['analysis']:<20}{row['responses']:>7}   "
                  f"{row['estimate']:.3f} [{row['low']:.3f}, {row['high']:.3f}]")
    print("\nError of the predicted log number of tokens for problems left out")
    for row in results:
        if row["analysis"] == "error":
            print(f"{row['model']:<14}{row['procedure']:<14}{row['estimate']:.4f}")


if __name__ == "__main__":
    main()
