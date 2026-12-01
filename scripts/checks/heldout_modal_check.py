"""Do the two predictions name the most frequent answer on the held-out problems? (post hoc, descriptive)

    python scripts/checks/heldout_modal_check.py

For each of the 192 presentations of the 48 held-out Symbolic problems, a prediction earns credit 1/t if its
solution is one of t equally frequent modes of the valid answers to the 32 requests, and none otherwise. The
share is the credit per presentation. Its 95% interval resamples the 48 problems with their presentations. A
uniformly drawn solution would earn 1/B on average.

results/checks/heldout_modal_check.csv holds the published shares of all six models over all presentations,
over those on which the two predictions differ ("discriminating"), and for each of the four presentations of a
problem: "as_generated"; "mrv_changed" and "name_order_changed", relabelled so that only the named prediction
moves to another solution; and "tie_rules_differ", listed in reverse order so that the two tie rules of static
MRV disagree. This script recomputes the 30 rows for which the package has answer counts and prints them next
to the published ones: all presentations for Qwen3-30B-A3B and Gemma (results/counts/symbolic.csv), and the
problems as generated for the three main models (results/checks/heldout_counts_as_generated.csv).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from searchorder.analysis import read_csv  # noqa: E402
from searchorder.models import model as settings  # noqa: E402
from searchorder.symbolic import build_requests  # noqa: E402

CHECKS = ROOT / "results" / "checks"
SEED, RESAMPLES = 10_600_001, 2000
PREDICTIONS = ("mrv_like", "name_order")
MAIN_MODELS = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b")


def modal_credit(counts: Sequence[int], predicted: int) -> float:
    """Credit of a prediction, given the number of valid answers for each solution."""
    top = max(counts)
    modes = [solution for solution, count in enumerate(counts) if count == top > 0]
    return 1 / len(modes) if predicted in modes else 0.0


def share_with_interval(credit: Sequence[float], presentations: Sequence[int]) -> tuple[float, float, float]:
    """Credit per presentation over all problems, with a percentile interval from resampled problems.

    Both arguments have one entry per problem: its total credit and its number of presentations.
    """
    credits, sizes = np.asarray(credit, dtype=float), np.asarray(presentations, dtype=float)
    chosen = np.random.default_rng(SEED).integers(0, len(credits), size=(RESAMPLES, len(credits)))
    shares = credits[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)
    low, high = np.percentile(shares, [2.5, 97.5])
    return float(credits.sum() / sizes.sum()), float(low), float(high)


class Cell(NamedTuple):
    """The answers to one presentation of one held-out problem."""

    model: str
    problem: str
    presentation: str
    counts: list[int]
    predicted: dict[str, int]  # the solution that each of the two predictions names


def cells() -> Iterator[Cell]:
    """All presentations with known answer counts."""
    for row in read_csv(CHECKS / "heldout_counts_as_generated.csv"):
        counts = [int(row[f"solution_{i}"]) for i in range(int(row["n_solutions"]))]
        yield Cell(row["model"], row["problem"], "as_generated", counts, {name: int(row[name]) for name in PREDICTIONS})
    rows = [row for row in read_csv(ROOT / "results" / "counts" / "symbolic.csv") if row["condition"] == "heldout"]
    for model in dict.fromkeys(row["model"] for row in rows):
        shown = {(r.problem, r.unit): r.key["predictions"] for r in build_requests(model, ["heldout"], draws=1)}
        for row in rows:
            if row["model"] == model:
                predictions = shown[row["problem"], row["unit"]]
                predicted = {"mrv_like": predictions[settings(model)["primary_procedure"]], "name_order": predictions["name_order"]}
                yield Cell(model, row["problem"], row["unit"], [int(count) for count in row["counts"].split()], predicted)


def recompute() -> dict[tuple[str, str, str], tuple[float, float, float]]:
    """Share and interval by model, prediction and set of presentations."""
    credits: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for cell in cells():
        sets = [cell.presentation]
        if cell.model not in MAIN_MODELS:
            sets += ["all"] + ["discriminating"] * (cell.predicted["mrv_like"] != cell.predicted["name_order"])
        for name in sets:
            for prediction, solution in cell.predicted.items():
                credits[cell.model, prediction, name][cell.problem].append(modal_credit(cell.counts, solution))
    return {
        key: share_with_interval([sum(credit) for credit in problems.values()], [len(credit) for credit in problems.values()])
        for key, problems in credits.items()
    }


def main() -> None:
    published = {(row["model"], row["prediction"], row["presentations"]): row for row in read_csv(CHECKS / "heldout_modal_check.csv")}
    print("Presentations whose most frequent answer is the predicted one (%)")
    print(f"{'model':<17}{'prediction':<12}{'presentations':<20}{'recomputed':<20}published")
    for key, values in recompute().items():
        stored = [float(published[key][name]) for name in ("share", "low", "high")]
        print("{:<17}{:<12}{:<20}".format(*key) + "".join(
            f"{f'{100 * share:.1f} [{100 * low:.1f}, {100 * high:.1f}]':<20}" for share, low, high in (values, stored)).rstrip())


if __name__ == "__main__":
    main()
