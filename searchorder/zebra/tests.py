"""The tests on ZebraLogic, as one value per puzzle.

An estimate in the paper is the mean of these values over the puzzles, and
``stats.cluster_bootstrap`` gives its interval and p-value. The share of a
solution counts all requests, so an invalid answer counts against every
prediction. Breadth and the modal share are defined on the valid answers, and a
puzzle without any has no value.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from ..calendar.tests import cued_differences
from ..metrics import Cell, cells

TESTS = (
    "concentration", "reversed_value_order", "specified_order", "cued_success", "randomised",
    "randomised_vs_random_choice", "random_order",
)

# The test of the reversed value lists compares the first solution for the original lists with that for the reversed
# ones. For this model, the published value takes the former from the search that starts with the fewest candidates. It
# is not that of the house-by-house search in 6 of the 48 puzzles. In one of these, it is also the first solution for
# the reversed lists, so that the puzzle has no value and the published value is the mean over the other 47.
ORIGINAL_ORDER_SEARCH = {"gpt-oss-120b": "dynamic_mrv"}


class Value(NamedTuple):
    problem: str
    cluster: str        # the source puzzle
    value: float
    valid: int = 0      # only for the concentration, whose null needs the numbers of valid answers and of solutions
    solutions: int = 0


def test_values(test: str, outcomes: Iterable[Mapping[str, Any]], model: str) -> dict[str, list[Value]]:
    """Values of one test, by component, from the scored outcomes of ``model``."""
    rows = [row for row in outcomes if row["model"] == model]
    cluster = {row["problem"]: row["cluster"] for row in rows}
    cell: dict[str, dict[str, Cell]] = defaultdict(dict)
    for (condition, problem), counts in cells(rows, by=("condition", "problem")).items():
        cell[condition][problem] = counts
    free = cell["unmodified"]

    def values(by_puzzle: Mapping[str, float]) -> list[Value]:
        return [Value(puzzle, cluster[puzzle], value) for puzzle, value in sorted(by_puzzle.items())]

    def first(condition: str, search: str) -> dict[str, int]:
        """The solution that a search reaches first for the prompts of a condition."""
        return {row["problem"]: row["predictions"][search] for row in rows if row["condition"] == condition}

    def gain(condition: str, solution: Mapping[str, int]) -> dict[str, float]:
        """The share of one solution per puzzle under a condition, minus its share with the unmodified prompt."""
        return {
            p: c.counts[solution[p]] / c.requests - free[p].counts[solution[p]] / free[p].requests
            for p, c in cell[condition].items() if p in free
        }

    def change(condition: str, measure: str) -> dict[str, float]:
        """Breadth or validity under a condition, minus that with the unmodified prompt, where both are defined."""
        pairs = {p: (getattr(c, measure), getattr(free[p], measure)) for p, c in cell[condition].items() if p in free}
        return {p: after - before for p, (after, before) in pairs.items() if after is not None and before is not None}

    if test == "concentration":
        return {"value": [Value(p, cluster[p], c.excess, c.valid, c.B) for p, c in sorted(free.items()) if c.valid]}
    if test == "reversed_value_order":
        # With the reversed lists, a house-by-house search reaches another solution first in all 48 puzzles. Its share
        # should rise when the lists are reversed, and that of the first solution with the original lists should fall.
        original = first("unmodified", ORIGINAL_ORDER_SEARCH.get(model, "house_by_house"))
        turned = first("reversed_values", "house_by_house")
        fall, rise = gain("reversed_values", original), gain("reversed_values", turned)
        return {"value": values({p: (rise[p] - fall[p]) / 2 for p in rise if original[p] != turned[p]})}
    if test == "specified_order":
        return {"value": values(gain(test, first(test, "instructed_order")))}
    if test == "cued_success":
        found = cued_differences(free, (row for row in rows if row["condition"] == "cued"))
        return {"value": values({value.problem: value.value for value in found})}
    if test in ("randomised", "random_order"):
        return {measure: values(change(test, measure)) for measure in ("breadth", "validity")}
    if test == "randomised_vs_random_choice":  # so also only where the unmodified prompt has a valid answer
        randomised, chosen = change("randomised", "breadth"), change("random_choice", "breadth")
        return {"value": values({p: randomised[p] - chosen[p] for p in randomised.keys() & chosen.keys()})}
    raise ValueError(f"unknown test: {test}")
