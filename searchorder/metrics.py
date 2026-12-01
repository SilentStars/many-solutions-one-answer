"""Concentration, breadth and validity of the answers to one problem.

A *cell* is one problem under one condition. ``counts[i]`` is the number of
valid responses that give solution ``i`` of the problem's ``B`` solutions.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class Cell:
    """Outcome counts of one problem under one condition."""

    requests: int
    counts: tuple[int, ...]

    @property
    def B(self) -> int:
        return len(self.counts)

    @property
    def valid(self) -> int:
        return sum(self.counts)

    @property
    def validity(self) -> float:
        """Share of all requests with a valid answer."""
        return self.valid / self.requests

    @property
    def modal_share(self) -> float | None:
        """Share of the valid answers that give the most frequent solution."""
        return max(self.counts) / self.valid if self.valid else None

    @property
    def excess(self) -> float | None:
        """Modal share minus its expectation under uniform sampling."""
        if not self.valid:
            return None
        return self.modal_share - expected_modal_share(self.valid, self.B)

    @property
    def breadth(self) -> float | None:
        """Effective number of solutions as a share of ``B`` (Equation 1)."""
        if not self.valid:
            return None
        return 1.0 / (self.B * sum((c / self.valid) ** 2 for c in self.counts))

    @property
    def defaults(self) -> tuple[int, ...]:
        """The most frequent solutions; more than one if they are tied."""
        top = max(self.counts)
        return tuple(i for i, c in enumerate(self.counts) if c == top) if top else ()


def cells(outcomes: Iterable[Mapping[str, Any]], by: Sequence[str] = ("problem",)) -> dict[tuple[Hashable, ...], Cell]:
    """Group scored outcomes into cells, keyed by the fields named in ``by``."""
    requests: dict[tuple, int] = defaultdict(int)
    counts: dict[tuple, list[int]] = {}
    for row in outcomes:
        group = tuple(row[name] for name in by)
        requests[group] += 1
        tally = counts.setdefault(group, [0] * int(row["n_solutions"]))
        if row["status"] == "valid":
            tally[int(row["solution"])] += 1
    return {group: Cell(requests[group], tuple(tally)) for group, tally in counts.items()}


@lru_cache(maxsize=None)
def expected_modal_share(n: int, b: int) -> float:
    """Exact ``E[max count] / n`` for ``n`` uniform draws from ``b`` solutions."""
    if n < 1 or b < 1:
        raise ValueError("n and b must be positive")

    def assignments_with_maximum(limit: int) -> int:
        """Ways to assign n labelled draws to b solutions, at most ``limit`` each."""
        ways = [1] + [0] * n
        for _ in range(b):
            updated = [0] * (n + 1)
            for used, count in enumerate(ways):
                if count:
                    for extra in range(min(limit, n - used) + 1):
                        updated[used + extra] += count * math.comb(used + extra, extra)
            ways = updated
        return ways[n]

    cumulative = [assignments_with_maximum(limit) for limit in range(n + 1)]
    expected = sum(limit * (cumulative[limit] - cumulative[limit - 1]) for limit in range(1, n + 1))
    return expected / (n * b**n)


def coverage(counts: Sequence[int], k: int, n: int = 32) -> float:
    """Expected share of the solutions seen among ``k`` of the ``n`` requests."""
    subsets = math.comb(n, k)
    found = sum(subsets - math.comb(n - c, k) for c in counts if c)
    return found / (len(counts) * subsets)


def breadth_of(probabilities: Iterable[float], b: int) -> float:
    """Breadth of a predicted distribution over ``b`` solutions."""
    return 1.0 / (b * sum(p * p for p in probabilities))
