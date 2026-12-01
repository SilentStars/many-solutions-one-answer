"""Graph-colouring problems from the NPHardEval benchmark.

Each problem asks for a proper colouring of a graph with as few colours as
possible. We give some vertices a fixed colour, so that two to six colourings
remain. A solution is an index into ``Problem.solutions``. Colourings that
differ only by an exchange of colours are different solutions.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations, islice
from pathlib import Path
from string import ascii_uppercase
from typing import Any

from ..core import read_jsonl, write_jsonl
from .procedures import Graph, colourings, colourings_by_degree, degree_first, static_mrv

DATA = Path(__file__).resolve().parents[2] / "data" / "colouring" / "problems.jsonl"


@dataclass(frozen=True)
class Problem:
    id: str                             # benchmark file and position of the graph in it
    split: str                          # "main", or "pilot" for problems used to test the setup
    graph: Graph
    precoloured: Mapping[int, str]
    solutions: tuple[str, ...]          # every proper colouring, one letter per vertex
    cues: tuple[tuple[int, str], ...]   # per solution, a vertex and its colour that no other solution has

    @cached_property
    def predictions(self) -> dict[str, int]:
        """The solution that each search procedure reaches first."""
        return {
            "static_mrv": self.solutions.index(static_mrv(self.graph, self.precoloured)),
            "degree_first": self.solutions.index(degree_first(self.graph, self.precoloured)),
        }

    @property
    def procedures_differ(self) -> bool:
        return self.predictions["static_mrv"] != self.predictions["degree_first"]


# Rebuilding the problem file from the benchmark.

SELECTION_SEED = 10000001
MAIN_COUNTS = {2: 7, 3: 14, 4: 26, 5: 1}  # number of solutions -> problems in the study
PILOT_COUNT = 8


def chromatic_number(size: int, edges: tuple[tuple[int, int], ...]) -> int:
    """The smallest number of colours that allows a proper colouring."""
    return next(k for k in range(1, size + 1) if any(colourings(Graph(size, ascii_uppercase[:k], edges), {})))


def parse(path: Path) -> Iterator[tuple[str, Graph]]:
    """The graphs of one benchmark file, in DIMACS format and separated by blank lines."""
    blocks = [block for block in path.read_text(encoding="utf-8").split("\n\n") if block.strip()]
    for index, block in enumerate(blocks):
        size, n_edges = map(int, re.search(r"^p edge (\d+) (\d+)$", block, re.M).groups())
        pairs = [(int(a), int(b)) for a, b in re.findall(r"^e (\d+) (\d+)", block, re.M)]
        edges = tuple(sorted((min(pair), max(pair)) for pair in pairs))
        colours = chromatic_number(size, edges)
        if len(edges) != n_edges or colours != int(re.search(r"chromatic number (\d+)", block)[1]):
            raise ValueError(f"graph {index} of {path.name} does not match its description")
        yield f"{path.stem}:{index:02d}", Graph(size, ascii_uppercase[:colours], edges)


def _precolourings(graph: Graph) -> Iterator[dict[int, str]]:
    """Parts of proper colourings of the graph: one vertex, two vertices, and so on up to seven."""
    for colouring in islice(colourings(graph, {}), 64):
        for size in range(1, min(8, graph.size)):
            for chosen in combinations(graph.vertices, size):
                yield {vertex: colouring[vertex - 1] for vertex in chosen}


def _cue(solution: str, solutions: Sequence[str], precoloured: Mapping[int, str]) -> tuple[int, str] | None:
    """The first vertex whose colour singles the solution out."""
    for vertex, letter in enumerate(solution, start=1):
        if vertex not in precoloured and sum(other[vertex - 1] == letter for other in solutions) == 1:
            return vertex, letter
    return None


def derive(name: str, graph: Graph) -> Problem | None:
    """Pre-colour some vertices so that two to six colourings remain, each with a cue of its own.

    Of the first 10,000 candidates we take the first one on which the two search
    procedures reach different solutions, or else the first one that is usable.
    """
    fallback = None
    for precoloured in islice(_precolourings(graph), 10_000):
        solutions = tuple(islice(colourings(graph, precoloured), 7))
        if not 2 <= len(solutions) <= 6:
            continue
        cues = tuple(_cue(solution, solutions, precoloured) for solution in solutions)
        if None in cues:
            continue
        if set(solutions) != colourings_by_degree(graph, precoloured):
            raise ValueError(f"the two solvers disagree on {name}")
        problem = Problem(name, "", graph, precoloured, solutions, cues)
        if problem.procedures_differ:
            return problem
        fallback = fallback or problem
    return fallback


def select(problems: Sequence[Problem]) -> tuple[list[Problem], list[Problem]]:
    """Draw the problems of the study and of the pilot.

    Problems on which the two procedures differ go to the study first. The pilot
    prefers the others, and among these the ones with two solutions.
    """
    shuffled = list(problems)
    random.Random(SELECTION_SEED).shuffle(shuffled)
    differ = [problem for problem in shuffled if problem.procedures_differ]
    same = [problem for problem in shuffled if not problem.procedures_differ]
    pilot = (sorted(same, key=lambda p: len(p.solutions) != 2) + differ)[:PILOT_COUNT]
    main = []
    for b, count in MAIN_COUNTS.items():
        main += [p for p in differ + same if len(p.solutions) == b and p not in pilot][:count]
    return sorted(main, key=lambda p: p.id), sorted(pilot, key=lambda p: p.id)


def rebuild(source: str | Path, destination: str | Path = DATA) -> dict[str, int]:
    """Write the problem file again from the benchmark's folder of graph-colouring files.

    Returns how many graphs pass each step.
    """
    graphs = [graph for path in sorted(Path(source).glob("synthesized_data_GCP_*.txt")) for graph in parse(path)]
    problems = [problem for name, graph in graphs if (problem := derive(name, graph))]
    main, pilot = select(problems)
    write_jsonl(destination, [_to_json(replace(p, split="main")) for p in main]
                + [_to_json(replace(p, split="pilot")) for p in pilot])
    return {"benchmark": len(graphs), "derived": len(problems), "main": len(main), "pilot": len(pilot)}


def _to_json(problem: Problem) -> dict[str, Any]:
    return {
        "id": problem.id,
        "split": problem.split,
        "vertices": problem.graph.size,
        "colours": problem.graph.palette,
        "edges": problem.graph.edges,
        "precoloured": problem.precoloured,
        "solutions": problem.solutions,
        "cues": problem.cues,
    }


def _from_json(row: Mapping[str, Any]) -> Problem:
    return Problem(
        id=row["id"],
        split=row["split"],
        graph=Graph(row["vertices"], row["colours"], tuple((a, b) for a, b in row["edges"])),
        precoloured={int(vertex): letter for vertex, letter in row["precoloured"].items()},
        solutions=tuple(row["solutions"]),
        cues=tuple((vertex, letter) for vertex, letter in row["cues"]),
    )


def load_problems(split: str = "main") -> tuple[Problem, ...]:
    """The 48 problems of the study, or the eight of the pilot."""
    return tuple(_from_json(row) for row in read_jsonl(DATA) if row["split"] == split)
