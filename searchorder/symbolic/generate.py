"""Generates the Symbolic problems from scratch.

``python -m searchorder.symbolic.generate`` rewrites ``data/symbolic/problems.jsonl``.

We list all structural classes, that is, all sets of facts that differ in more
than the names of the entities and values, and then draw instances of them.
Every draw takes the item with the smallest hash, so that the same problems come
out on every machine.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import cache
from itertools import combinations

import numpy as np

from ..hashing import stable_digest
from .problems import (
    AS_GENERATED, IDENTITY, N, PERMUTATIONS, Pair, Presentation, Problem, Solution, save_problems, solve,
)
from .procedures import fewest_candidates

# Strings that are hashed to choose the problems and their presentations.
NAMESPACE, INSTANCES, HELDOUT_RELABELLING = "v0.4.0", "v0.4.0.instance", "v0.5.0"
MAIN, HELDOUT = "main-B", "v050-M1-B"

REVERSED = IDENTITY[::-1]
PER_SIZE = 24  # problems with the same number of solutions in a problem set

# In this module, a set of pairs is an integer whose bit 5 * entity + value stands for one pair.
SOLUTIONS = np.array([sum(1 << (N * e + v) for e, v in enumerate(solution)) for solution in PERMUTATIONS])
RENAMINGS = np.array([
    [N * e + v for e in entities for v in values] for entities in PERMUTATIONS for values in PERMUTATIONS
])


def pairs(allowed: int) -> list[Pair]:
    return [divmod(bit, N) for bit in range(N * N) if allowed >> bit & 1]


def instances(allowed: int) -> list[int]:
    """All problems of a structural class: the same facts under every renaming of entities and values."""
    bits = [N * entity + value for entity, value in pairs(allowed)]
    return np.unique(np.bitwise_or.reduce(1 << RENAMINGS[:, bits], axis=1)).tolist()


@cache
def problems_with_diagonal() -> tuple[np.ndarray, np.ndarray]:
    """The problems that have V1 to V5 in order as a solution, and how many solutions each has.

    The facts of a problem exclude exactly the pairs that occur in none of its solutions.
    """
    diagonal = int(SOLUTIONS[0])
    allowed = np.array([diagonal])
    for bit in range(N * N):
        if not diagonal >> bit & 1:
            allowed = np.concatenate([allowed, allowed | 1 << bit])
    count, used = np.zeros_like(allowed), np.zeros_like(allowed)
    for solution in SOLUTIONS:
        holds = allowed & solution == solution
        count += holds
        used |= np.where(holds, solution, 0)
    return allowed[used == allowed], count[used == allowed]


@cache
def structural_classes(n_solutions: int) -> dict[str, int]:
    """The structural classes with this many solutions: their names and one instance of each.

    Every class has an instance with V1 to V5 in order as a solution.
    """
    allowed, count = problems_with_diagonal()
    left = set(allowed[count == n_solutions].tolist())
    classes = {}
    while left:
        members = instances(left.pop())
        left.difference_update(members)
        classes[f"B{n_solutions}-o{min(members):07x}"] = min(members)
    return classes


def ranked(names: Iterable[str], key: str) -> list[str]:
    """Structural classes in the order in which they are used."""
    return sorted(names, key=lambda name: stable_digest((key, name), NAMESPACE))


def ranked_instances(name: str, allowed: int, key: str) -> list[int]:
    """The instances of a structural class in the order in which they are used."""
    return sorted(instances(allowed), key=lambda instance: stable_digest((key, name, instance), INSTANCES))


def differing(solutions: Sequence[Solution]) -> list[int]:
    """The entities on which the solutions disagree."""
    return [entity for entity in range(N) if len({solution[entity] for solution in solutions}) > 1]


def make_problem(allowed: int, structural_class: str, id: str, split: str) -> Problem:
    """A problem with its question, but without cues and presentations."""
    excluded = frozenset(pairs(~allowed))
    solutions = solve(excluded)
    problem = Problem(
        id=id,
        split=split,
        structural_class=structural_class,
        cluster=id if len(solutions) == 2 else structural_class,
        excluded=excluded,
        question=0,
        solutions=solutions,
        presentations={},
    )
    question = min(differing(solutions), key=lambda e: stable_digest((problem.hashed_name, "q", e), NAMESPACE))
    return replace(problem, question=question)


def cue(problem: Problem, target: Solution) -> tuple[Pair, ...]:
    """The smallest set of assignments that leaves only the target and says nothing about the queried entity."""
    usable = [(entity, value) for entity, value in enumerate(target) if entity != problem.question]
    for size in range(1, N):
        cues = [
            chosen for chosen in combinations(usable, size)
            if [s for s in problem.solutions if all(s[e] == v for e, v in chosen)] == [target]
        ]
        if cues:
            return min(cues, key=lambda chosen: stable_digest((problem.hashed_name, "cue", chosen), NAMESPACE))
    raise ValueError(f"no cue for {target}")


def relabelling(problem: Problem) -> tuple[int, ...]:
    """New value names under which the first solution in name order comes as late as possible."""

    def position(names: tuple[int, ...]) -> int:
        shown = [[names[value] for value in solution] for solution in problem.solutions]
        return sorted(shown).index(shown[0])

    latest = max(map(position, PERMUTATIONS))
    return min(
        (names for names in PERMUTATIONS if position(names) == latest),
        key=lambda names: stable_digest((problem.hashed_name, "sigma", names), NAMESPACE),
    )


def main_problems() -> list[Problem]:
    """24 problems for each of B = 2, 4, 6.

    For B = 2 we use eight instances of each class in which the two solutions
    differ in at least three entities, and otherwise one instance per class.
    """
    problems = []
    for b in (2, 4, 6):
        key = f"{MAIN}{b}"
        classes = structural_classes(b)
        if b == 2:
            classes = {name: a for name, a in classes.items() if len(differing(solve(pairs(~a)))) >= 3}
        per_class = 8 if b == 2 else 1
        chosen = [
            (allowed, name) for name in ranked(classes, key)[: PER_SIZE // per_class]
            for allowed in ranked_instances(name, classes[name], key)[:per_class]
        ]
        for index, (allowed, name) in enumerate(chosen):
            problem = make_problem(allowed, name, f"b{b}-{index:02d}", "main")
            names = relabelling(problem)
            problems.append(replace(
                problem,
                cues=tuple(cue(problem, solution) for solution in problem.solutions),
                presentations={
                    "unmodified": AS_GENERATED,
                    "relabelled": Presentation(value_names=names),
                    "reversed_listing": Presentation(listing=REVERSED),
                    "relabelled_reversed": Presentation(value_names=names, listing=REVERSED),
                },
            ))
    return problems


def heldout_presentations(problem: Problem) -> dict[str, Presentation] | None:
    """Four presentations that tell the procedures apart, or ``None`` if they do not all exist.

    Under the second one, static MRV reaches another first solution than in the
    problem as generated and name order does not; under the third one it is the
    other way round. The fourth one lists the facts in reverse, and static MRV
    gives different predictions if ties are broken by name and by listing order.
    """
    solutions = np.array(problem.solutions)

    def first(entities: Sequence[int]) -> np.ndarray:
        """First solution of a search in this entity order, under each of the 120 relabellings."""
        shown = np.array(PERMUTATIONS)[:, solutions[:, entities]]
        return (shown @ N ** np.arange(N)[::-1]).argmin(axis=1)

    name_order, mrv = first(IDENTITY), first(fewest_candidates(problem, IDENTITY))
    mrv_by_listing = first(fewest_candidates(problem, REVERSED))
    wanted = {
        "mrv_changed": (mrv != mrv[0]) & (name_order == name_order[0]),
        "name_order_changed": (mrv == mrv[0]) & (name_order != name_order[0]),
        "tie_rules_differ": mrv != mrv_by_listing,
    }
    if not all(map(np.any, wanted.values())):
        return None

    def choose(name: str) -> tuple[int, ...]:
        if wanted[name][0]:  # no relabelling needed
            return IDENTITY
        return min(
            (PERMUTATIONS[i] for i in np.flatnonzero(wanted[name])),
            key=lambda names: stable_digest((problem.hashed_name, "M1", names), HELDOUT_RELABELLING),
        )

    return {
        "as_generated": AS_GENERATED,
        "mrv_changed": Presentation(value_names=choose("mrv_changed")),
        "name_order_changed": Presentation(value_names=choose("name_order_changed")),
        "tie_rules_differ": Presentation(value_names=choose("tie_rules_differ"), listing=REVERSED),
    }


def heldout_problems(main: Iterable[Problem]) -> list[Problem]:
    """24 problems for each of B = 4, 6, one per structural class, none of them a main problem."""
    used = {problem.excluded for problem in main}
    problems = []
    for b in (4, 6):
        key = f"{HELDOUT}{b}"
        classes = structural_classes(b)
        found: list[Problem] = []
        for class_index, name in enumerate(ranked(classes, key), start=1):
            unused = (a for a in ranked_instances(name, classes[name], key) if frozenset(pairs(~a)) not in used)
            for index, allowed in enumerate(unused, start=1):
                problem = make_problem(allowed, name, f"heldout-b{b}-o{class_index:03d}-i{index:02d}", "heldout")
                if presentations := heldout_presentations(problem):
                    found.append(replace(problem, presentations=presentations))
                    break
            if len(found) == PER_SIZE:
                break
        problems += found
    return problems


if __name__ == "__main__":
    main = main_problems()
    save_problems([*main, *heldout_problems(main)])
