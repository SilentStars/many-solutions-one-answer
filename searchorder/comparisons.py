"""The tests that compare two models.

* ``shared_defaults`` (Symbolic and ZebraLogic): on how many more problems two models have the same default than they
  would if one of them had its answers relabelled at random.
* ``own_procedure_at_scale`` and ``shared_defaults_at_scale`` (Symbolic): gpt-oss-120b against gpt-oss-20b.
* ``stages.*`` (Symbolic): the checkpoints of Olmo 3 7B Think, DPO minus SFT and RLVR minus DPO. The two tests with
  the same system prompt for both checkpoints are in ``followups/tests.py``.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from .followups import tests as followups
from .followups.tests import DPO, MRV, NAMES, SFT, lead, two_presentations
from .metrics import cells
from .models import model as settings_of
from .symbolic.problems import load_problems
from .symbolic.tests import Key, Row, first_requests, first_rows, share
from .zebra.problems import load_problems as load_puzzles

PAPER = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b", "gpt-oss-120b", "qwen3-30b-a3b", "gemma-4-26b-a4b")
SCALE = ("gpt-oss-120b", "gpt-oss-20b")
STAGES = {"dpo-minus-sft": (DPO, SFT), "rlvr-minus-dpo": ("olmo-3-7b-think-rlvr", DPO)}

RELABELLINGS = 1000
FEWEST_VALID = 8  # valid answers that both models need for a comparison of their defaults
READABLE = ("valid", "invalid")


def pair(settings: Mapping[str, str]) -> tuple[str, str] | None:
    """The two models that a test of ``results/tests.csv`` compares, or ``None`` for a test of a single model."""
    task, name = settings["test"].split(".")
    if task == "stages":
        return STAGES[settings["model"]]
    if name.endswith("_at_scale"):
        return SCALE
    first, _, second = settings["model"].partition("|")
    return (first, second) if second else None


def numbering(task: str) -> dict[str, list[int]]:
    """The number of every solution of a problem in the random relabellings.

    It is its place in the alphabetical order, which is the order of the solutions on Symbolic but not on ZebraLogic.
    """
    if task == "symbolic":
        return {problem.id: list(range(problem.n_solutions)) for problem in load_problems()}
    found = {}
    for problem in load_puzzles():
        texts = [json.dumps([list(house.values()) for house in grid], separators=(",", ":"), ensure_ascii=False) for grid in problem.solutions]
        found[problem.id] = [sorted(texts).index(text) for text in texts]
    return found


def shared_defaults(
    task: str, outcomes: Mapping[str, Sequence[Row]], seed: int
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """How often two models have the same default, minus how often they would by chance, for each problem.

    Tied defaults count as fractions. For the chance level, the solutions that the second model gave are exchanged at
    random. The relabellings of all pairs of the paper's models come from a single stream of random numbers, and we
    draw them for the pairs without outcomes too, so that a pair does not depend on which other models were run.
    """
    number = numbering(task)
    free = {name: first_requests(outcomes[name], "unmodified") for name in PAPER if name in outcomes}
    problems = sorted({name for found in free.values() for name, in found})
    # Resampled are the structural classes of Symbolic, also at two solutions, and the source puzzles of ZebraLogic.
    cluster = {row["problem"]: row.get("structural_class", row["cluster"]) for rows in outcomes.values() for row in rows}
    rng = np.random.default_rng(seed)
    found = {}
    for one, other in combinations(PAPER, 2):
        rows = []
        for name in problems:
            relabelled = np.array([rng.permutation(len(number[name])) for _ in range(RELABELLINGS)])
            first, second = (free[model].get((name,)) if model in free else None for model in (one, other))
            if first and second and min(first.valid, second.valid) >= FEWEST_VALID:
                a, b = ([number[name][solution] for solution in cell.defaults] for cell in (first, second))
                same = len(set(a) & set(b)) / (len(a) * len(b))
                by_chance = np.isin(relabelled[:, b], a).sum(axis=1) / (len(a) * len(b))
                rows.append({"problem": name, "cluster": cluster[name], "value": same - float(np.mean(by_chance))})
        found[one, other] = rows
    return found


def own_procedure(rows: Sequence[Row], model: str) -> dict[Key, float]:
    """Share of the solution that the search selected for ``model`` predicts, for both prompts of a problem."""
    core = two_presentations(rows)
    predicted = {(row["problem"], row["unit"]): row["predictions"] for row in core}
    primary = settings_of(model)["primary_procedure"]
    return {key: share(cell, predicted[key][primary]) for key, cell in first_requests(core, "core", ("problem", "unit")).items()}


def first_default(rows: Iterable[Row]) -> dict[Key, tuple[int, ...]]:
    """The default of every problem as an assignment. Of tied solutions, it is the one that was given first."""
    solutions = {problem.id: problem.solutions for problem in load_problems()}
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in first_rows(rows, "unmodified"):
        if row["status"] == "valid":
            counts[row["problem"]][row["solution"]] += 1
    return {(name,): solutions[name][max(found, key=found.__getitem__)] for name, found in counts.items()}


def modal_share(rows: Sequence[Row]) -> dict[Key, float]:
    return {key: cell.modal_share for key, cell in first_requests(rows, "unmodified").items() if cell.valid}


def ordered_search(rows: Sequence[Row]) -> dict[Key, float]:
    """Share of the prediction of static MRV minus that of name order, for both prompts where the two differ."""
    return lead(two_presentations(rows), "core", MRV, NAMES)


def cued_validity(rows: Sequence[Row]) -> dict[Key, float]:
    """Success with each cue, among the answers that state a complete assignment."""
    stated = (row for row in rows if row["condition"] == "cued" and row["status"] in READABLE)
    return {key: share(cell, key[1]) for key, cell in cells(stated, ("problem", "target")).items()}


def label_following(rows: Sequence[Row]) -> dict[Key, tuple[float, float]]:
    """How far the answers move with the names of the values, on problems where relabelling changes what name order predicts.

    The first number is how much the share of the new prediction grows after relabelling. The second is how much it
    would grow if it took over the share that the old prediction had before. The test takes the ratio of their sums over
    problems, which is one if the answers follow the names completely.
    """
    before, after = (first_requests(rows, condition) for condition in ("unmodified", "relabelled"))
    predicted = {
        (row["condition"], row["problem"]): row["predictions"][NAMES]
        for row in rows if row["condition"] in ("unmodified", "relabelled")
    }
    found = {}
    for key in before.keys() & after.keys():
        old, new = predicted["unmodified", key[0]], predicted["relabelled", key[0]]
        if old != new:
            baseline = share(before[key], new)
            found[key] = share(after[key], new) - baseline, share(before[key], old) - baseline
    return found


STAGE_TESTS: dict[str, Callable[[Sequence[Row]], dict[Key, Any]]] = {
    "modal_share": modal_share, "ordered_search": ordered_search, "cued_validity": cued_validity,
    "label_following": label_following,
}


def values(settings: Mapping[str, str], outcomes: Mapping[str, Sequence[Row]]) -> list[dict[str, Any]]:
    """The rows for ``analysis.evaluate`` of one test, except for ``shared_defaults``."""
    name = settings["test"].split(".")[1]
    new, old = pair(settings)
    cluster = {row["problem"]: row["cluster"] for row in (*outcomes[new], *outcomes[old])}
    if name in followups.TESTS["stages"]:
        both = [*outcomes[new], *outcomes[old]]
        return [value._asdict() for value in followups.test_values(name, both, settings["model"])["value"]]
    if name == "own_procedure_at_scale":
        first, second = (own_procedure(outcomes[model], model) for model in (new, old))
    elif name == "shared_defaults_at_scale":
        first, second = (first_default(outcomes[model]) for model in (new, old))
    else:
        first, second = (STAGE_TESTS[name](outcomes[model]) for model in (new, old))
    keys = sorted(first.keys() & second.keys())
    if settings["method"] == "ratio" and not all(sum(found[key][1] for key in keys) for found in (first, second)):
        return []  # nothing to divide by: the answers favoured neither prediction before
    if settings["method"] in ("permutation", "ratio"):  # these need both models, not only their difference
        return [{"problem": key[0], "cluster": cluster[key[0]], "new": first[key], "old": second[key]} for key in keys]
    return [{"problem": key[0], "cluster": cluster[key[0]], "value": first[key] - second[key]} for key in keys]


def compare(
    task: str, outcomes: Mapping[str, Sequence[Row]], published: Iterable[Mapping[str, str]]
) -> Iterator[tuple[Mapping[str, str], list[dict[str, Any]]]]:
    """Every test of the paper between two models that both have ``outcomes`` on ``task``, with its values."""
    panels: dict[int, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    for settings in published:
        models = pair(settings)
        if models is None or not set(models) <= outcomes.keys():
            continue
        prefix, name = settings["test"].split(".")
        if ("symbolic" if prefix == "stages" else prefix) != task:
            continue
        if name == "shared_defaults":
            seed = int(settings["seed"])
            if seed not in panels:
                panels[seed] = shared_defaults(task, outcomes, seed)
            yield settings, panels[seed][models]
        else:
            yield settings, values(settings, outcomes)
