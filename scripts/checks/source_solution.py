"""Do the models prefer the solution of the public puzzle behind a ZebraLogic problem? (post hoc, descriptive)

    python scripts/checks/source_solution.py        (takes about a minute)

Each problem was derived from a public puzzle with a single solution, which is still one of the solutions of the
problem. A model that had seen the puzzle in training could prefer it. We look at the answers under randomised
presentation and report for each model:

observed, forecast   the share of the valid answers that give this solution, averaged over the 48 problems, and the
                     same share in the forecast that was fixed before the runs (searchorder/zebra/forecast.py)
difference           observed minus forecast, with a 95% interval that resamples the problems
gap_closed           The forecast expects more breadth than we observe. We added two fixed solutions to the mixture of
                     procedures: the one of the public puzzle, and the first one if attributes and values are sorted
                     alphabetically. The number is the share of the gap in breadth that this closes, with its interval.

results/checks/source_solution_counts.csv holds the index of the public puzzle's solution, the number of valid
answers, how many of them give this solution, and the breadth. The models were run twice on this task
(docs/reproducibility.md). As in the paper, the numbers of answers are those of the first runs, and the breadth is
that of the second runs. gpt-oss-120b had no forecast. The results go to source_solution.csv beside the data.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from searchorder.analysis import read_csv  # noqa: E402
from searchorder.mixture import fit, forecast_randomised, valid_answers  # noqa: E402
from searchorder.stats import cluster_bootstrap  # noqa: E402
from searchorder.zebra.forecast import PRESENTATIONS, WEIGHTS, expected_breadth, randomised_shares  # noqa: E402
from searchorder.zebra.problems import Problem, load_problems  # noqa: E402
from searchorder.zebra.procedures import PROCEDURES  # noqa: E402

CHECKS = ROOT / "results" / "checks"
DIFFERENCE_SEED, GAP_SEED, RESAMPLES = 10_000_001, 5_200_001, 2000

# Weights of the three searches, the solution of the public puzzle, the alphabetical solution and uniform choice. They
# were fitted, see ``fit_extended_weights``, to the same answers as the weights of the forecast.
EXTENDED_WEIGHTS = {
    "qwen3-1.7b": (0.23750356, 0.00000824, 0.26438142, 0.02139897, 0.0, 0.47670781),
    "olmo-3.1-32b": (0.18060024, 0.00000001, 0.21336130, 0.04046732, 0.0, 0.56557113),
    "gpt-oss-20b": (0.17482242, 0.00002224, 0.19067876, 0.05492739, 0.0, 0.57954919),
}


def alphabetical_solution(problem: Problem) -> int:
    """The first solution, house by house, if attributes and values are sorted alphabetically."""
    names = sorted(problem.attributes, key=str.casefold)
    texts = [[house[name].casefold() for house in solution for name in names] for solution in problem.solutions]
    return texts.index(min(texts))


def fit_extended_weights(outcomes: Iterable[Mapping[str, Any]], source: Mapping[str, int]) -> np.ndarray:
    """The weights that explain the valid answers of one model best. ``source`` gives the public puzzles' solutions."""
    fixed = {problem.id: {"source": source[problem.id], "alphabetical": alphabetical_solution(problem)}
             for problem in load_problems() if problem.id in source}
    rows = ({**row, "structural_class": row["cluster"], "predictions": row["predictions"] | fixed[row["problem"]]}
            for row in outcomes)
    return fit(valid_answers(rows, (*PROCEDURES, "source", "alphabetical")))


def gap_closed(plain: np.ndarray, extended: np.ndarray, observed: np.ndarray) -> tuple[float, float, float]:
    """Share of the gap between forecast and observed breadth that the extended mixture closes, with its interval."""
    def ratio(chosen: np.ndarray) -> np.ndarray:
        forecast, new, found = (values[chosen].mean(axis=-1) for values in (plain, extended, observed))
        return (forecast - new) / (forecast - found)

    size = len(plain)
    low, high = np.quantile(ratio(np.random.default_rng(GAP_SEED).integers(0, size, size=(RESAMPLES, size))), [0.025, 0.975])
    return float(ratio(np.arange(size))), float(low), float(high)


def recompute(presentations: int = PRESENTATIONS) -> list[dict[str, str | float]]:
    """One row per model. The forecasts simulate a number of presentations for each problem."""
    problems = {problem.id: problem for problem in load_problems()}
    shares = {name: randomised_shares(problem, presentations) for name, problem in problems.items()}
    rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(CHECKS / "source_solution_counts.csv"):
        rows[row["model"]].append(row)
    results = []
    for model, found in rows.items():
        found.sort(key=lambda row: problems[row["problem"]].source)  # the order in which the problems are resampled
        observed = np.array([int(row["source_answers"]) / int(row["valid"]) for row in found])
        result: dict[str, str | float] = dict.fromkeys(
            ("model", "observed", "forecast", "difference", "low", "high", "gap_closed", "gap_low", "gap_high"), "")
        result |= {"model": model, "observed": observed.mean()}
        if model in WEIGHTS:
            forecast, plain, extended = [], [], []
            for row in found:
                problem, source = problems[row["problem"]], int(row["source_solution"])
                fixed = np.eye(len(problem.solutions))[[source, alphabetical_solution(problem)]]
                before = forecast_randomised(np.array(WEIGHTS[model]), shares[problem.id])
                after = forecast_randomised(np.array(EXTENDED_WEIGHTS[model]), np.vstack([shares[problem.id], fixed]))
                forecast.append(before[source])
                plain.append(expected_breadth(list(before.values())))
                extended.append(expected_breadth(list(after.values())))
            clusters = [problems[row["problem"]].source for row in found]
            difference = cluster_bootstrap(list(observed - forecast), clusters, seed=DIFFERENCE_SEED)
            gap = gap_closed(np.array(plain), np.array(extended), np.array([float(row["breadth"]) for row in found]))
            result |= {"forecast": np.mean(forecast), "difference": difference.mean, "low": difference.low,
                       "high": difference.high, **dict(zip(("gap_closed", "gap_low", "gap_high"), gap))}
        results.append({name: value if isinstance(value, str) else round(float(value), 6) for name, value in result.items()})
    return results


def main() -> None:
    results = recompute()
    with (CHECKS / "source_solution.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Valid answers with the solution of the public puzzle (%), and share of the gap in breadth that is closed (%)")
    print(f"{'model':<14}{'observed':>9}{'forecast':>9}   {'difference':<19}gap closed")
    for row in results:
        cells = [f"{100 * row['observed']:9.1f}"]
        if row["forecast"] != "":
            cells.append(f"{100 * row['forecast']:9.1f}")
            for names in (("difference", "low", "high"), ("gap_closed", "gap_low", "gap_high")):
                estimate, low, high = (100 * row[name] for name in names)
                cells.append(f"   {f'{estimate:.1f} [{low:.1f}, {high:.1f}]':<16}")
        print(f"{row['model']:<14}{''.join(cells)}".rstrip())


if __name__ == "__main__":
    main()
