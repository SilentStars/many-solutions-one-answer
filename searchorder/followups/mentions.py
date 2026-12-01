"""Candidates or mentions: which entity does the search take first? (Symbolic)

Every fact of the main problems mentions an entity and excludes one of its values. The entity with the fewest
candidates is therefore also the one that is mentioned most often, and two rules make the same predictions:
static MRV and a search that takes the most mentioned entity first. Two changes of the facts separate them.
Neither changes which values are excluded, so the solutions and the predictions of static MRV stay the same.

* ``restated_facts``: the facts about one entity are repeated in other words ("V3 is not assigned to E2.") until
  no other entity is mentioned as often. This entity does not have the fewest candidates.
* ``disjunctive_fact``: the facts about the entity with the fewest candidates become a single fact
  ("E4 is V1 or V5."), so that it is mentioned only once.

The control presentations change another entity in the same way. Both rules then still predict the same solution,
except for four of the problems with a disjunctive fact.

``python -m searchorder.followups.mentions`` selects the 42 problems again and rewrites their file.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import lru_cache

from ..core import Request, read_jsonl, user
from ..hashing import stable_digest
from ..symbolic.generate import NAMESPACE, differing, pairs, structural_classes
from ..symbolic.problems import AS_GENERATED, DATA, ENTITIES, N, VALUES, Problem, save_problems, solve
from ..symbolic.problems import load_problems as load_core_problems
from ..symbolic.procedures import first_solution, in_order, predict
from ..symbolic.prompts import ANY_SOLUTION, DRAWS, NO_CUE, compose, facts, present, question

MENTIONS_DATA = DATA.with_name("mentions.jsonl")
CONDITIONS = ("restated_facts", "disjunctive_fact")
PRESENTATIONS = ("separating", "control")

SIZES = (5, 6, 3, 4, 2)  # numbers of solutions, in the order in which the structural classes were searched
# Three classes that qualify were first left out, because they were on a list of planned held-out problems that was
# never used. Two of them were added later, at the end, and the third one was not.
ADDED_LATER, LEFT_OUT = ("B6-o032aafd", "B6-o032aebb"), "B6-o032bb1e"
QUESTION_KEY = "v103-dc-{index:03d}-b{b}-{structural_class}"  # hashed to choose the entity that a problem asks for


@lru_cache(maxsize=None)
def load_problems() -> tuple[Problem, ...]:
    """The 42 problems, one of each structural class. They have 3, 5 or 6 solutions."""
    return tuple(map(Problem.from_row, read_jsonl(MENTIONS_DATA)))


def changed_facts(problem: Problem, condition: str, presentation: str) -> tuple[list[str], list[int]]:
    """The facts with one change, and how often they mention each entity."""
    candidates = [problem.candidates(entity) for entity in range(N)]
    fewest = min(range(N), key=lambda entity: len(candidates[entity]))
    most = max((entity for entity in range(N) if entity != fewest), key=lambda entity: len(candidates[entity]))
    changed = fewest if (condition == "disjunctive_fact") == (presentation == "separating") else most
    lines = facts(problem)  # one line for the names, and then one for every excluded value, ordered by entity
    counts = [N - len(values) for values in candidates]
    end = 1 + sum(counts[: changed + 1])
    if condition == "disjunctive_fact":
        values = " or ".join(VALUES[value] for value in candidates[changed])
        lines[end - counts[changed] : end] = [f"{ENTITIES[changed]} is {values}."]
        counts[changed] = 1
    else:
        excluded = [value for value in range(N) if value not in candidates[changed]]
        times = max(1, max(counts) + 1 - counts[changed])
        lines[end:end] = [f"{VALUES[value]} is not assigned to {ENTITIES[changed]}." for value in excluded] * times
        counts[changed] += times * len(excluded)
    return lines, counts


def most_mentioned_first(problem: Problem, counts: list[int]) -> int:
    """The first solution of a search that takes the most mentioned entity first, with ties by name."""
    return first_solution(problem, in_order(sorted(range(N), key=lambda entity: -counts[entity])))


def mentions(task: str, model: str, problems: Iterable[Problem] | None, draws: int | None) -> Iterator[Request]:
    """Each problem in four presentations. ``Request.unit`` says whether a presentation separates the rules."""
    for problem in load_problems() if problems is None else problems:
        _, key = present(replace(problem, presentations={"unmodified": AS_GENERATED}), "unmodified", model)
        for condition in CONDITIONS:
            for presentation in PRESENTATIONS:
                lines, counts = changed_facts(problem, condition, presentation)
                prompt = compose(lines, [NO_CUE, ANY_SOLUTION, *question(problem)])
                predicted = key["predictions"] | {"most_mentioned_first": most_mentioned_first(problem, counts)}
                for draw in range(draws or DRAWS):
                    yield Request(
                        task, model, condition, problem.id, problem.cluster, draw, user(prompt),
                        key | {"predictions": predicted}, unit=presentation,
                    )


def make_problem(allowed: int, structural_class: str, index: int = 0) -> Problem:
    """The problem of a structural class. ``allowed`` is its set of pairs as in ``symbolic/generate.py``."""
    excluded = frozenset(pairs(~allowed))
    solutions = solve(excluded)
    name = QUESTION_KEY.format(index=index, b=len(solutions), structural_class=structural_class)
    return Problem(
        id=f"mentions-{index:03d}", split="mentions", structural_class=structural_class, cluster=structural_class,
        excluded=excluded, solutions=solutions, presentations={},
        question=min(differing(solutions), key=lambda entity: stable_digest((name, "q", entity), NAMESPACE)),
    )


def separable(problem: Problem) -> bool:
    """Whether both changes are possible and make the two rules predict different solutions."""
    sizes = [len(problem.candidates(entity)) for entity in range(N)]
    return min(sizes) > 1 and max(sizes) < N and all(
        predict(problem, "static_mrv_by_name")
        != most_mentioned_first(problem, changed_facts(problem, condition, "separating")[1])
        for condition in CONDITIONS
    )


def select_problems() -> list[Problem]:
    """One problem of every structural class that separates the rules and that no core problem belongs to."""
    used = {problem.structural_class for split in ("main", "heldout") for problem in load_core_problems(split)}
    found = [
        (name, allowed) for b in SIZES for name, allowed in sorted(structural_classes(b).items())
        if name not in used and name != LEFT_OUT and separable(make_problem(allowed, name))
    ]
    found.sort(key=lambda item: item[0] in ADDED_LATER)
    return [make_problem(allowed, name, index) for index, (name, allowed) in enumerate(found)]


if __name__ == "__main__":
    save_problems(select_problems(), MENTIONS_DATA)
