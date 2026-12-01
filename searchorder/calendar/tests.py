"""The tests on calendar scheduling, as one value per problem.

An estimate in the paper is the mean of these values over problems, and
``stats.cluster_bootstrap`` gives its interval and p-value.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from ..metrics import Cell, cells

TESTS = (
    "concentration", "earliest_time", "stated_order", "cued_success", "randomised", "random_order",
    "random_order_vs_random_choice",
)


class Value(NamedTuple):
    problem: str
    cluster: str
    value: float


def values(by_problem: Mapping[str, float | None]) -> list[Value]:
    """Each problem is its own cluster. Problems with an undefined value are left out."""
    return [Value(problem, problem, value) for problem, value in sorted(by_problem.items()) if value is not None]


def difference(left: Mapping[str, Cell], right: Mapping[str, Cell], measure: str) -> list[Value]:
    """Paired difference of a measure of two conditions."""
    pairs = {p: (getattr(left[p], measure), getattr(right[p], measure)) for p in left.keys() & right.keys()}
    return values({p: None if None in pair else pair[0] - pair[1] for p, pair in pairs.items()})


def cued_differences(free: Mapping[str, Cell], cued: Iterable[Mapping[str, Any]]) -> list[Value]:
    """Cued success on the other solutions minus cued success on the default.

    The default is the most frequent solution without a cue. If several are
    tied, their success is averaged. A problem without a valid free answer, in
    which every solution is tied, or without requests for some cue has no value.
    """
    success: dict[str, dict[int, float]] = {}
    for (problem, target), cell in cells(cued, by=("problem", "target")).items():
        success.setdefault(problem, {})[target] = cell.counts[target] / cell.requests
    differences: dict[str, float | None] = {}
    for problem, by_target in success.items():
        defaults = free[problem].defaults if problem in free and len(by_target) == free[problem].B else ()
        others = [share for target, share in by_target.items() if target not in defaults]
        if defaults and others:
            default = sum(by_target[target] for target in defaults) / len(defaults)
            differences[problem] = sum(others) / len(others) - default
    return values(differences)


def test_values(test: str, outcomes: Iterable[Mapping[str, Any]], model: str) -> dict[str, list[Value]]:
    """Values of one test, by component, from the scored outcomes of ``model``."""
    rows = [row for row in outcomes if row["model"] == model]
    cell: dict[str, dict[str, Cell]] = defaultdict(dict)
    for (condition, problem), counts in cells(rows, by=("condition", "problem")).items():
        cell[condition][problem] = counts
    free = cell["unmodified"]

    if test == "concentration":
        return {"value": values({p: c.excess for p, c in free.items()})}
    if test == "earliest_time":  # solutions are in chronological order, so the first is the earliest
        return {"value": values({p: c.counts[0] / c.requests - 1 / c.B for p, c in free.items()})}
    if test == "stated_order":  # change in the share of the solution that the stated order reaches first
        first = {r["problem"]: r["predictions"]["first_listed"] for r in rows if r["condition"] == "specified_order"}
        stated = cell["specified_order"]
        return {"value": values({
            p: stated[p].counts[i] / stated[p].requests - free[p].counts[i] / free[p].requests
            for p, i in first.items() if p in free
        })}
    if test == "cued_success":
        return {"value": cued_differences(free, (row for row in rows if row["condition"] == "cued"))}
    if test in ("randomised", "random_order"):
        return {measure: difference(cell[test], free, measure) for measure in ("breadth", "validity")}
    if test == "random_order_vs_random_choice":
        return {"value": difference(cell["random_order"], cell["random_choice"], "breadth")}
    raise ValueError(f"unknown test: {test}")
