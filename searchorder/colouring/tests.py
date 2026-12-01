"""The tests on graph colouring, as one value per problem.

An estimate in the paper is the mean of these values over problems, and
``stats.cluster_bootstrap`` gives its interval and p-value.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from ..calendar.tests import Value, cued_differences, difference, values
from ..metrics import Cell, cells

TESTS = ("concentration", "static_mrv_vs_degree", "cued_success", "randomised")


def test_values(test: str, outcomes: Iterable[Mapping[str, Any]], model: str) -> dict[str, list[Value]]:
    """Values of one test, by component, from the scored outcomes of ``model``."""
    rows = [row for row in outcomes if row["model"] == model]
    cell: dict[str, dict[str, Cell]] = defaultdict(dict)
    for (condition, problem), counts in cells(rows, by=("condition", "problem")).items():
        cell[condition][problem] = counts
    free = cell["unmodified"]

    if test == "concentration":
        return {"value": values({p: c.excess for p, c in free.items()})}
    if test == "static_mrv_vs_degree":  # only problems on which the two procedures reach different solutions
        first = {r["problem"]: r["predictions"] for r in rows if r["condition"] == "unmodified"}
        pairs = {p: (predictions["static_mrv"], predictions["degree_first"]) for p, predictions in first.items()}
        return {"value": values({
            p: free[p].counts[static] / free[p].requests - free[p].counts[degree] / free[p].requests
            for p, (static, degree) in pairs.items() if static != degree
        })}
    if test == "cued_success":
        return {"value": cued_differences(free, (row for row in rows if row["condition"] == "cued"))}
    if test == "randomised":
        return {measure: difference(cell[test], free, measure) for measure in ("breadth", "validity")}
    raise ValueError(f"unknown test: {test}")
