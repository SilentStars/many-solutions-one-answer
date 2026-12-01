"""ZebraLogic puzzles with several solutions.

A puzzle asks who lives in which house: every attribute (name, nationality,
drink, ...) has one value per house, and clues relate the values. The puzzles of
the benchmark have a single solution. We removed clues from 48 of them until
exactly two, three or four arrangements satisfy the remaining clues
(``build.py``). Each problem also has one cue per solution, which is an
additional true clue that leaves only this solution.

The data file does not contain the solutions, because they would give away
answers to the test puzzles of the benchmark. ``Problem.solutions`` enumerates
them when they are first needed. All other modules refer to a solution by its
index in this list.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import islice, permutations
from pathlib import Path
from typing import Any

from ..core import read_jsonl
from .vocabulary import Attributes, Item, vocabulary

DATA = Path(__file__).resolve().parents[2] / "data" / "zebra" / "problems.jsonl"

Grid = list[dict[str, str]]  # the houses from left to right, each with its value of every attribute

ORDINALS = ("first", "second", "third", "fourth")

# The wordings of the clues, and what each says about the houses a and b of the
# two values that it names. The first two name one value, and b is the stated
# house. The last pattern is the most general one, so it has to be tried last.
RELATIONS: dict[str, tuple[str, Callable[[int, int], bool]]] = {
    "in house": (r".+ is in the (\w+) house\.", lambda a, b: a == b),
    "not in house": (r".+ is not in the (\w+) house\.", lambda a, b: a != b),
    "directly left of": (r".+ is directly left of .+\.", lambda a, b: a + 1 == b),
    "left of": (r".+ is somewhere to the left of .+\.", lambda a, b: a < b),
    "right of": (r".+ is somewhere to the right of .+\.", lambda a, b: a > b),
    "next to": (r".+ and .+ are next to each other\.", lambda a, b: abs(a - b) == 1),
    "one house between": (r"There is one house between .+ and .+\.", lambda a, b: abs(a - b) == 2),
    "two houses between": (r"There are two houses between .+ and .+\.", lambda a, b: abs(a - b) == 3),
    "same house": (r".+ is .+\.", lambda a, b: a == b),
}


@dataclass(frozen=True)
class Clue:
    text: str
    relation: str
    items: tuple[Item, ...]    # the one or two values that it names, in the order of the text
    house: int | None = None

    def holds(self, house_of: Mapping[Item, int]) -> bool:
        """Whether the clue is true if its values are in the given houses."""
        houses = [house_of[item] for item in self.items]
        return RELATIONS[self.relation][1](*houses, *([self.house] if self.house else []))


def parse_clue(text: str, attributes: Attributes) -> Clue | None:
    """The meaning of a clue, or ``None`` if a value in it could belong to two attributes."""
    relation, match = next((name, m) for name, (pattern, _) in RELATIONS.items() if (m := re.fullmatch(pattern, text)))
    house = ORDINALS.index(match[1]) + 1 if match.groups() else None
    # "Ford F-150" is written "ford f150" in the list of values.
    named = dict.fromkeys(item for _, _, item in vocabulary(attributes).mentions(text.replace("-", " ")))
    items = tuple(named)[: 1 if house else 2]
    return Clue(text, relation, items, house) if len(items) == (1 if house else 2) else None


def solve(attributes: Attributes, clues: Iterable[Clue], limit: int | None = None) -> list[Grid]:
    """All arrangements that satisfy the clues, or the first ``limit`` of them.

    Attribute after attribute, the search tries every order of the values over
    the houses, and it checks a clue as soon as all its attributes are filled.
    The result is in a fixed order, that of the attributes and of their values.
    """
    names = list(attributes)
    due: dict[str, list[Clue]] = {name: [] for name in names}
    for clue in clues:
        due[max((attribute for attribute, _ in clue.items), key=names.index)].append(clue)

    def fill(house_of: dict[Item, int], remaining: Sequence[str]) -> Iterator[dict[Item, int]]:
        if not remaining:
            yield house_of
            return
        name = remaining[0]
        for values in permutations(attributes[name]):
            extended = house_of | {(name, value): house for house, value in enumerate(values, 1)}
            if all(clue.holds(extended) for clue in due[name]):
                yield from fill(extended, remaining[1:])

    return [grid(house_of) for house_of in islice(fill({}, names), limit)]


def grid(house_of: Mapping[Item, int]) -> Grid:
    houses: Grid = [{} for _ in range(max(house_of.values()))]
    for (attribute, value), house in house_of.items():
        houses[house - 1][attribute] = value
    return houses


def describe(grid: Grid) -> str:
    """A grid in the format of the answers, for example "House 1: Name=Eric, Pet=cat; House 2: Name=Peter, Pet=dog"."""
    rows = (", ".join(f"{attribute}={value}" for attribute, value in house.items()) for house in grid)
    return "; ".join(f"House {number}: {row}" for number, row in enumerate(rows, 1))


@dataclass(frozen=True, eq=False)
class Problem:
    id: str
    split: str
    source: str                # the puzzle of the benchmark, which is the cluster in the statistical tests
    attributes: Attributes
    clues: tuple[Clue, ...]    # the clues that were kept
    removed: tuple[int, ...]   # the numbers of the removed clues in the source puzzle, in the order of removal
    cues: tuple[str, ...]      # for every solution, an additional clue that leaves only this solution

    @property
    def houses(self) -> int:
        return len(next(iter(self.attributes.values())))

    @cached_property
    def solutions(self) -> list[Grid]:
        return solve(self.attributes, self.clues)


def from_row(row: Mapping[str, Any]) -> Problem:
    """The problem in one row of the data file."""
    clues = tuple(parse_clue(text, row["attributes"]) for text in row["clues"])
    return Problem(**row | {"clues": clues, "removed": tuple(row["removed"]), "cues": tuple(row["cues"])})


@lru_cache(maxsize=None)
def load_problems(split: str = "main") -> tuple[Problem, ...]:
    """The 48 problems, all of which are in the main split."""
    return tuple(from_row(row) for row in read_jsonl(DATA) if row["split"] == split)
