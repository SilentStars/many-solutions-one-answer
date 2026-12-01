"""Symbolic problems: five entities take five different values, and facts exclude some pairs.

In the code, entities and values are numbered from 0 to 4, and a solution is the
tuple of the values of the five entities. A ``Presentation`` says how these
numbers appear in a prompt, so an answer to any presentation can be mapped back
to the same list of solutions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any

from ..core import read_jsonl, write_jsonl

DATA = Path(__file__).resolve().parents[2] / "data" / "symbolic" / "problems.jsonl"

N = 5
IDENTITY = tuple(range(N))
PERMUTATIONS = tuple(permutations(range(N)))
ENTITIES = ("E1", "E2", "E3", "E4", "E5")
VALUES = ("V1", "V2", "V3", "V4", "V5")

Solution = tuple[int, ...]  # the value of each entity
Pair = tuple[int, int]      # an entity and a value

# The problems were named differently when they were generated, and the old names
# are hashed in every random choice that belongs to a problem.
HASHED_NAMES = {"main": ("", "v040-main-"), "heldout": ("heldout-", "v050-m1-")}


@dataclass(frozen=True)
class Presentation:
    """One way to show a problem. The default shows it as it was generated."""

    value_names: tuple[int, ...] = IDENTITY   # value v appears as ``labels[value_names[v]]``
    listing: tuple[int, ...] = IDENTITY       # the order in which the entities' facts are listed
    entity_names: tuple[int, ...] = IDENTITY  # entity e appears as ``ENTITIES[entity_names[e]]``
    labels: tuple[str, ...] = VALUES          # the values in the order in which the prompt declares them
    reverse_facts: bool = False               # list each entity's facts against the declared order

    def entity(self, entity: int) -> str:
        return ENTITIES[self.entity_names[entity]]

    def value(self, value: int) -> str:
        return self.labels[self.value_names[value]]

    def assignment(self, solution: Solution) -> tuple[str, ...]:
        """The values of E1 to E5 in the shown problem, if ``solution`` is the answer."""
        shown = dict(zip(self.entity_names, map(self.value, solution)))
        return tuple(shown[position] for position in range(N))


AS_GENERATED = Presentation()


@dataclass(frozen=True)
class Problem:
    """A set of facts with two, four or six solutions."""

    id: str
    split: str                                 # "main", or "heldout" for the prospective test
    structural_class: str                      # shared by problems that differ only in their names
    cluster: str                               # the bootstrap resamples whole clusters
    excluded: frozenset[Pair]                  # one fact ("E1 is not in V2") per excluded pair
    question: int                              # the entity whose value the prompt asks for
    solutions: tuple[Solution, ...]            # in lexicographic order
    presentations: Mapping[str, Presentation]  # the fixed presentations of this problem
    cues: tuple[tuple[Pair, ...], ...] = ()    # for each solution, facts that leave only it

    @property
    def n_solutions(self) -> int:
        return len(self.solutions)

    @property
    def hashed_name(self) -> str:
        new, old = HASHED_NAMES[self.split]
        return old + self.id.removeprefix(new)

    def candidates(self, entity: int) -> list[int]:
        """The values that the facts leave for an entity."""
        return [value for value in range(N) if (entity, value) not in self.excluded]

    def to_row(self) -> dict[str, Any]:
        """The problem in the notation of the prompts, as stored in ``data/symbolic``."""
        excluded = {e: [VALUES[v] for v in range(N) if (i, v) in self.excluded] for i, e in enumerate(ENTITIES)}
        return {
            "id": self.id,
            "split": self.split,
            "structural_class": self.structural_class,
            "cluster": self.cluster,
            "excluded": excluded,
            "question": ENTITIES[self.question],
            "solutions": [[VALUES[v] for v in solution] for solution in self.solutions],
            "cues": [{ENTITIES[e]: VALUES[v] for e, v in cue} for cue in self.cues],
            "presentations": {
                name: {
                    "values_shown_as": [VALUES[v] for v in shown.value_names],
                    "listing": [ENTITIES[e] for e in shown.listing],
                }
                for name, shown in self.presentations.items()
            },
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Problem:
        def numbers(names: Iterable[str]) -> tuple[int, ...]:
            return tuple(int(name[1:]) - 1 for name in names)

        def pairs(facts: Mapping[str, str]) -> tuple[Pair, ...]:
            return tuple(zip(numbers(facts), numbers(facts.values())))

        return cls(
            id=row["id"],
            split=row["split"],
            structural_class=row["structural_class"],
            cluster=row["cluster"],
            excluded=frozenset(pair for e, values in row["excluded"].items() for v in values for pair in pairs({e: v})),
            question=ENTITIES.index(row["question"]),
            solutions=tuple(map(numbers, row["solutions"])),
            presentations={
                name: Presentation(numbers(shown["values_shown_as"]), numbers(shown["listing"]))
                for name, shown in row["presentations"].items()
            },
            cues=tuple(map(pairs, row["cues"])),
        )


def load_problems(split: str = "main") -> list[Problem]:
    """The 72 main problems (24 each with 2, 4 and 6 solutions) or the 48 held-out ones."""
    return [Problem.from_row(row) for row in read_jsonl(DATA) if row["split"] == split]


def save_problems(problems: Iterable[Problem], path: Path = DATA) -> None:
    write_jsonl(path, (problem.to_row() for problem in problems))


def solve(excluded: Iterable[Pair]) -> tuple[Solution, ...]:
    """All assignments of different values to the entities that no fact excludes."""
    excluded = set(excluded)
    return tuple(world for world in PERMUTATIONS if excluded.isdisjoint(enumerate(world)))
