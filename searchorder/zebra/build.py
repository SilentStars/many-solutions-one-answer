"""Derives the 48 problems from the puzzles of the ZebraLogic benchmark.

``rebuild`` reads the test split of ``allenai/ZebraLogicBench`` (configuration
``grid_mode``) as a Parquet or JSON-lines file. The files with model answers in
the benchmark's GitHub repository contain the same puzzles, and such a JSON
file works too. Only the fields ``id``, ``size`` and ``puzzle`` are used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, islice
from pathlib import Path
from typing import Any

from ..core import read_jsonl, write_jsonl
from ..hashing import stable_digest
from .problems import DATA, ORDINALS, Clue, Grid, parse_clue, solve
from .vocabulary import DESCRIPTIONS, Attributes, Item, table, vocabulary

SIZES = ("3*3", "3*4", "4*3", "4*4")  # houses times attributes
PER_SIZE = 6                          # problems of each size, once with two and once with three or four solutions

# These texts are hashed to order the clues and puzzles and to choose the cues.
# They keep the exact wording of the original runs.
NAMESPACE = "v0.5.0-zebra"
REMOVAL_NAMESPACE = "v0.5.0-Z-removal"
POOL_KEY = "v050-Z"

# A small pilot used these puzzles to choose the sizes, so the study does not.
PILOT = {
    f"lgp-test-{name}"
    for name in ("3x3-11 3x3-23 3x3-27 3x3-34 3x4-7 3x4-29 3x4-30 3x4-39 "
                 "4x3-14 4x3-24 4x3-27 4x3-28 4x4-8 4x4-9 4x4-32 4x4-36").split()
}


@dataclass(frozen=True)
class Puzzle:
    """A puzzle of the benchmark with all its clues."""

    id: str
    attributes: Attributes
    clues: tuple[Clue, ...]


def parse(row: Mapping[str, Any]) -> Puzzle | None:
    """Read a puzzle from its text, or return ``None`` if a clue in it can be read in two ways."""
    names = {description: name for name, description in DESCRIPTIONS.items()}
    attributes = {
        names[description]: tuple(re.findall(r"`(.+?)`", values))
        for description, values in re.findall(r"^ - (.+?): (`.+)$", row["puzzle"], re.MULTILINE)
    }
    clues = [parse_clue(text, attributes) for text in re.findall(r"^\d+\. (.+)$", row["puzzle"], re.MULTILINE)]
    return None if None in clues else Puzzle(row["id"], attributes, tuple(clues))


def remove_clues(puzzle: Puzzle, target: int) -> tuple[list[int], list[Clue]] | None:
    """Remove clues until exactly ``target`` solutions remain, if that is possible.

    The clues are tried once each, in an order given by a hash. A clue stays if
    the puzzle would have too many solutions without it. Returns the numbers of
    the removed clues and the remaining clues.
    """
    kept = dict(enumerate(puzzle.clues, 1))
    removed: list[int] = []
    order = sorted(kept, key=lambda i: stable_digest((puzzle.id, i, kept[i].text), REMOVAL_NAMESPACE))
    for number in order:
        trial = {i: clue for i, clue in kept.items() if i != number}
        count = len(solve(puzzle.attributes, trial.values(), limit=target + 1))
        if count <= target:
            kept = trial
            removed.append(number)
        if count == target:
            return removed, list(kept.values())
    return None


def person(item: Item, puzzle: Puzzle) -> str:
    """A noun phrase for the person who has a value, such as "the person who loves tennis".

    It is taken from the first clue of the source puzzle that names the value,
    or from the vocabulary file if there is none.
    """
    for clue in puzzle.clues:
        previous = 0
        for start, end, named in vocabulary(puzzle.attributes).mentions(clue.text.replace("-", " ")):
            if named == item:
                article = re.search(r"\b(?:the|an?) (?!left |right )", clue.text[previous:start], re.IGNORECASE)
                if article or item[0] == "Name":
                    begin = previous + article.start() if article else start
                    rest = re.search(r" (?:is|are|and|somewhere|directly|not|between|next)\b|\.$", clue.text[end:])
                    phrase = clue.text[begin : end + rest.start()]
                    phrase = phrase.replace("person's child is", "person whose child is")
                    return re.sub(r"^The ", "the ", phrase)
            previous = end
    return table()[item]["phrase"]


def cue(puzzle: Puzzle, solutions: Sequence[Grid], target: int) -> str:
    """An additional clue that is true in one solution and false in all others.

    It names the house of one value if some value has another house in every
    other solution. If not, it says that two values are in the same house. A
    hash chooses among the clues that qualify.
    """
    places = [{item: i for i, house in enumerate(grid, 1) for item in house.items()} for grid in solutions]
    items = vocabulary(puzzle.attributes).items

    def only_here(statements: Sequence[tuple[Item, Item | int]]) -> list[tuple[Item, Item | int]]:
        """The statements (value, house) or (value, value) that hold in the target and in no other solution."""
        return [
            (item, other) for item, other in statements
            if [i for i, house_of in enumerate(places) if house_of[item] == house_of.get(other, other)] == [target]
        ]

    statements = only_here([(item, places[target][item]) for item in items]) or only_here(list(combinations(items, 2)))
    item, other = min(statements, key=lambda statement: stable_digest((puzzle.id, "cue", statement), NAMESPACE))
    house = f"{ORDINALS[other - 1]} house" if isinstance(other, int) else f"same house as {person(other, puzzle)}"
    text = f"{person(item, puzzle)} is in the {house}."
    return text[0].upper() + text[1:]


def derive(puzzle: Puzzle, target: int) -> dict[str, Any] | None:
    """The problem with ``target`` solutions as a row of the data file, if clue removal reaches this number."""
    if len(solve(puzzle.attributes, puzzle.clues, limit=2)) != 1 or not (result := remove_clues(puzzle, target)):
        return None
    removed, kept = result
    solutions = solve(puzzle.attributes, kept)
    return {
        "id": f"{puzzle.id}:B{target}:{stable_digest(removed, NAMESPACE)[:12]}",
        "split": "main",
        "source": puzzle.id,
        "attributes": puzzle.attributes,
        "clues": [clue.text for clue in kept],
        "removed": removed,
        "cues": [cue(puzzle, solutions, i) for i in range(target)],
    }


def read_source(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix == ".parquet":
        from pyarrow import parquet  # needed for this file format only

        return parquet.read_table(path, columns=["id", "size", "puzzle"]).to_pylist()
    return json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else list(read_jsonl(path))


def rebuild(source: str | Path, destination: str | Path = DATA) -> dict[str, int]:
    """Write the problem file again from the puzzles of the benchmark.

    Of every size, it takes the first puzzles, in an order given by a hash, for
    which clue removal works. Returns how many puzzles pass each step.
    """
    benchmark = read_source(source)
    sized = [row for row in benchmark if row["size"] in SIZES]
    readable = [(row["size"], puzzle) for row in sized if (puzzle := parse(row))]
    readable.sort(key=lambda entry: stable_digest((POOL_KEY, entry[1].id), NAMESPACE))
    problems: list[dict[str, Any]] = []
    for two_solutions in (True, False):
        for size in SIZES:
            used = PILOT | {problem["source"] for problem in problems}
            candidates = (puzzle for entry_size, puzzle in readable if entry_size == size and puzzle.id not in used)
            derived = (derive(puzzle, 2 if two_solutions else _three_or_four(puzzle)) for puzzle in candidates)
            problems += islice(filter(None, derived), PER_SIZE)
    write_jsonl(destination, problems)
    return {"benchmark": len(benchmark), "sizes": len(sized), "readable": len(readable), "main": len(problems)}


def _three_or_four(puzzle: Puzzle) -> int:
    """Choose three or four solutions by the parity of one digit of a hash."""
    return 4 if int(stable_digest((puzzle.id, "target"), NAMESPACE)[-2], 16) % 2 else 3
