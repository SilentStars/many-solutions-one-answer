"""The tests on trip planning, as one value per problem.

An estimate in the paper is the mean of these values over problems, and
``stats.cluster_bootstrap`` gives its interval and p-value. Shares are shares of
all requests, so an invalid answer counts against every prediction.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from ..metrics import Cell, cells

TESTS = (
    "concentration", "fewest_positions", "pair_order", "stated_order", "cued_success", "randomised", "random_order",
    "random_order_vs_random_choice",
)


class Value(NamedTuple):
    problem: str
    cluster: str
    value: float


def _values(by_problem: Mapping[str, float | None]) -> list[Value]:
    """Each problem is its own cluster. Problems with an undefined value are left out."""
    return [Value(problem, problem, value) for problem, value in sorted(by_problem.items()) if value is not None]


def _share_change(left: Mapping[str, Cell], right: Mapping[str, Cell], solution: Mapping[str, int]) -> dict[str, float]:
    """Difference between two conditions in the share of one solution per problem."""
    return {
        p: left[p].counts[i] / left[p].requests - right[p].counts[i] / right[p].requests
        for p, i in solution.items() if p in left and p in right
    }


def _change(left: Mapping[str, Cell], right: Mapping[str, Cell], measure: str) -> dict[str, float]:
    """Difference between two conditions in breadth or validity, for the problems where both are defined."""
    pairs = {p: (getattr(left[p], measure), getattr(right[p], measure)) for p in left.keys() & right.keys()}
    return {p: a - b for p, (a, b) in pairs.items() if a is not None and b is not None}


def _cued_difference(free: Cell, success: Mapping[int, float]) -> float | None:
    """Cued success on the other solutions minus cued success on the default.

    The default is the most frequent solution without a cue; if several are tied,
    all of them count as defaults. The value is undefined without a valid answer
    to the unmodified prompt, if every solution is a default, or without requests
    for some cue.
    """
    if len(success) < free.B:
        return None
    default = [share for target, share in success.items() if target in free.defaults]
    others = [share for target, share in success.items() if target not in free.defaults]
    return sum(others) / len(others) - sum(default) / len(default) if default and others else None


def test_values(test: str, outcomes: Iterable[Mapping[str, Any]], model: str) -> dict[str, list[Value]]:
    """Values of one test, by component, from the scored outcomes of ``model``."""
    rows = [row for row in outcomes if row["model"] == model]
    cell: dict[str, dict[str, Cell]] = defaultdict(dict)
    for (condition, problem), counts in cells(rows, by=("condition", "problem")).items():
        cell[condition][problem] = counts
    free = cell["unmodified"]

    def predicted(condition: str, order: str) -> dict[str, int]:
        return {row["problem"]: row["predictions"][order] for row in rows if row["condition"] == condition}

    if test == "concentration":
        return {"value": _values({p: c.excess for p, c in free.items()})}
    if test == "fewest_positions":
        first = predicted("unmodified", "fewest_positions")
        return {"value": _values({p: c.counts[first[p]] / c.requests - 1 / c.B for p, c in free.items()})}
    if test == "pair_order":  # change in the share of the benchmark's own itinerary
        return {"value": _values(_share_change(cell["source_pair_order"], free, predicted("unmodified", "reference")))}
    if test == "stated_order":  # change in the share of the itinerary that the stated order reaches first
        stated = predicted("specified_order", "stated_order")
        return {"value": _values(_share_change(cell["specified_order"], free, stated))}
    if test == "cued_success":
        cued = cells((row for row in rows if row["condition"] == "cued"), by=("problem", "target"))
        success: dict[str, dict[int, float]] = defaultdict(dict)
        for (problem, target), c in cued.items():
            success[problem][target] = c.counts[target] / c.requests
        return {"value": _values({p: _cued_difference(free[p], s) for p, s in success.items() if p in free})}
    if test in ("randomised", "random_order"):
        return {measure: _values(_change(cell[test], free, measure)) for measure in ("breadth", "validity")}
    if test == "random_order_vs_random_choice":  # difference between the two gains in breadth
        gains = [_change(cell[c], free, "breadth") for c in ("random_order", "random_choice")]
        return {"value": _values({p: gains[0][p] - gains[1][p] for p in gains[0].keys() & gains[1].keys()})}
    raise ValueError(f"unknown test: {test}")
