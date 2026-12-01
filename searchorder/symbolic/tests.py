"""The tests on the Symbolic task, as one value per problem.

An estimate in the paper is the mean of these values over problems, and
``stats.cluster_bootstrap`` gives its interval and p-value.

Two denominators occur. The share of a solution counts all requests, so an
invalid answer counts against every prediction. Breadth and the modal share are
defined on the valid answers, and a problem without any has no value.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from operator import itemgetter
from typing import Any, NamedTuple

import numpy as np

from ..metrics import Cell, cells
from ..models import model as settings

TESTS = (
    "concentration", "cued_success_by_rank", "cued_success", "heldout_prediction", "reversed_orders",
    "declaration_order", "listing_order", "specified_order", "specified_entity_order", "specified_value_order",
    "randomised", "randomised_renamed", "renaming_gain", "randomised_vs_random_choice", "random_order",
    "temperature_validity",
)

REQUESTS, CUED_REQUESTS = 32, 8  # for each problem and condition, or for each cued solution

Row = Mapping[str, Any]
Key = tuple[Any, ...]


class Value(NamedTuple):
    problem: str
    cluster: str
    value: float
    solutions: int | None = None  # how many the problem has, if the resampling depends on it


def first_rows(
    rows: Iterable[Row], condition: str, by: tuple[str, ...] = ("problem",), requests: int = REQUESTS
) -> Iterator[Row]:
    """The first requests of every cell, in the order of their draws.

    Cells with fewer requests are left out, unless the whole condition was run with fewer.
    """
    groups: dict[Key, list[Row]] = defaultdict(list)
    for row in rows:
        if row["condition"] == condition:
            groups[tuple(row[name] for name in by)].append(row)
    enough = min(requests, max(map(len, groups.values()), default=0))
    for group in groups.values():
        if len(group) >= enough:
            yield from sorted(group, key=itemgetter("draw"))[:requests]


def first_requests(
    rows: Iterable[Row], condition: str, by: tuple[str, ...] = ("problem",), requests: int = REQUESTS
) -> dict[Key, Cell]:
    """Counts over the first requests of every cell."""
    return cells(first_rows(rows, condition, by, requests), by)


def share(cell: Cell, solution: int) -> float:
    """Share of all requests that give a solution."""
    return cell.counts[solution] / cell.requests


def cued_differences(free: Mapping[Key, Cell], cued: Mapping[Key, Cell]) -> dict[Key, float]:
    """Success on the other solutions minus success on the default, for each problem.

    The default is the most frequent solution without a cue. Tied solutions are
    all defaults and count equally. A problem has no value if it has no valid
    free answer or if all its solutions are tied.
    """
    differences = {}
    for (problem,), cell in free.items():
        success = [share(cued[problem, i], i) for i in range(cell.B) if (problem, i) in cued]
        others = [success[i] for i in range(cell.B) if i not in cell.defaults] if len(success) == cell.B else []
        if cell.defaults and others:
            differences[problem,] = float(np.mean(others) - np.mean([success[i] for i in cell.defaults]))
    return differences


def slope_over_rank(cued: Mapping[Key, Cell]) -> dict[Key, float]:
    """Change in cued success from one solution to the next, with the solutions in name order."""
    success: dict[Key, dict[int, float]] = defaultdict(dict)
    for (problem, solution), cell in cued.items():
        success[problem, cell.B][solution] = share(cell, solution)
    slopes = {}
    for (problem, b), found in success.items():
        if len(found) == b:
            rank = np.arange(b) - (b - 1) / 2
            slopes[problem,] = float(rank @ [found[i] for i in range(b)] / (rank @ rank))
    return slopes


def test_values(test: str, outcomes: Iterable[Row], model: str) -> dict[str, list[Value]]:
    """Values of one test, by component, from the scored outcomes of ``model``.

    Most tests have the single component ``value``. Joint tests have ``breadth``
    and ``validity``. ``cued_success_by_rank`` has one component for each B. A
    test with several components passes only if all of them do.
    """
    rows = [row for row in outcomes if row["model"] == model]
    cluster = {row["problem"]: row["cluster"] for row in rows}
    primary = settings(model).get("primary_procedure")

    def values(found: Mapping[Key, float]) -> list[Value]:
        return [Value(":".join(key), cluster[key[0]], value) for key, value in sorted(found.items())]

    def compare(value: Callable[..., float], *by_condition: Mapping[Key, Any]) -> list[Value]:
        """``value`` for every problem that all the given conditions have."""
        shared = set.intersection(*(set(found) for found in by_condition))
        return values({key: value(*(found[key] for found in by_condition)) for key in shared})

    def first(condition: str, requests: int = REQUESTS) -> dict[Key, Cell]:
        return first_requests(rows, condition, requests=requests)

    def breadth(condition: str) -> dict[Key, float]:
        return {key: cell.breadth for key, cell in first(condition).items() if cell.valid}

    def predicted(condition: str, procedure: str, by: tuple[str, ...] = ("problem",)) -> dict[Key, int]:
        chosen = (row for row in rows if row["condition"] == condition)
        return {tuple(row[name] for name in by): row["predictions"][procedure] for row in chosen}

    free = first("unmodified")
    if test == "concentration":
        return {"value": values({key: cell.excess for key, cell in free.items() if cell.valid})}
    if test == "cued_success":
        cued = first_requests(rows, "cued", ("problem", "target"), CUED_REQUESTS)
        return {"value": values(cued_differences(free, cued))}
    if test == "cued_success_by_rank":  # over all cued requests: Qwen3-1.7B has 16 for each solution
        cued = cells((row for row in rows if row["condition"] == "cued"), ("problem", "target"))
        return {
            f"B={b}": values(slope_over_rank({key: cell for key, cell in cued.items() if cell.B == b}))
            for b in sorted({cell.B for cell in cued.values()})
        }
    if test == "heldout_prediction":  # only where the primary procedure and name order predict different solutions
        by = ("problem", "unit")
        mrv, name_order = (predicted("heldout", procedure, by) for procedure in (primary, "name_order"))
        return {"value": values({
            key: share(cell, mrv[key]) - share(cell, name_order[key])
            for key, cell in first_requests(rows, "heldout", by).items() if mrv[key] != name_order[key]
        })}
    if test in ("reversed_orders", "declaration_order", "listing_order"):
        # Share of the prediction for the first order of the words, minus that of the prediction for its reverse.
        ahead, behind = predicted("word_labels", primary), predicted("word_labels_reversed", primary)

        def lead(condition: str) -> dict[Key, float]:
            return {
                key: share(cell, ahead[key]) - share(cell, behind[key]) for key, cell in first(condition).items()
                if key in ahead and key in behind and (test != "reversed_orders" or ahead[key] != behind[key])
            }

        both, neither = lead("word_labels"), lead("word_labels_reversed")
        if test == "reversed_orders":
            return {"value": compare(lambda a, b: (a - b) / 2, both, neither)}
        list_reversed, facts_reversed = lead("word_labels_list_reversed"), lead("word_labels_facts_reversed")
        if test == "listing_order":
            list_reversed, facts_reversed = facts_reversed, list_reversed
        return {"value": compare(
            lambda a, b, c, d: ((a - b) + (c - d)) / 4, both, list_reversed, facts_reversed, neither
        )}
    if test in ("specified_order", "specified_entity_order", "specified_value_order"):
        instructed = predicted(test, "instructed_order")
        return {"value": compare(lambda new, old, i: share(new, i) - share(old, i), first(test), free, instructed)}
    if test in ("randomised", "randomised_renamed", "random_order"):
        return {
            "breadth": compare(lambda new, old: new - old, breadth(test), breadth("unmodified")),
            "validity": compare(lambda new, old: new.validity - old.validity, first(test), free),
        }
    if test == "renaming_gain":
        return {"value": compare(lambda new, old: new - old, breadth("randomised_renamed"), breadth("randomised"))}
    if test == "randomised_vs_random_choice":  # also only where the unmodified prompt has a valid answer
        names = ("randomised", "random_choice", "unmodified")
        return {"value": compare(lambda new, old, _: new - old, *map(breadth, names))}
    if test == "temperature_validity":
        # Two models have 24 requests per problem at the higher temperature, and we compare them with as many.
        requests = REQUESTS if model == "qwen3-1.7b" else 24
        hot, normal = (first(condition, requests) for condition in ("temperature_plus_0.5", "unmodified"))
        return {"value": compare(lambda new, old: new.validity - old.validity, hot, normal)}
    raise ValueError(f"unknown test: {test}")
