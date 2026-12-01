"""Noisy search: an ordered search that sometimes takes a random branch.

At each step, with probability delta, the search fills a random unassigned entity
instead of the one that its procedure chooses. With probability epsilon, it tries
a random one of the remaining consistent values instead of the first in the
declared order. It still backtracks out of dead ends.

We compute the probability that each solution is found first exactly. It is a
polynomial in epsilon and delta, stored as an array whose entry [i, j] is the
coefficient of epsilon**i * delta**j.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from functools import cache, partial
from typing import Any

import numpy as np

from . import mixture
from .mixture import Answers
from .symbolic.problems import AS_GENERATED, N, Pair, Presentation, Problem, load_problems
from .symbolic.procedures import next_entity

EPSILON, DELTA = -2, -1             # the axes of a polynomial
TERMS = (N * (N - 1) // 2 + 1, N)   # the largest powers that five entities and five values can give, plus one


def noisy_choice(branches: list[np.ndarray], noise: int) -> np.ndarray:
    """Take the first branch, or a random one with probability epsilon or delta (the axis ``noise``)."""
    first, average = branches[0], sum(branches) / len(branches)
    return first + np.roll(average - first, 1, axis=noise)  # shifting the powers multiplies by the noise


def first_solution_polynomials(problem: Problem, procedure: str, shown: Presentation = AS_GENERATED) -> np.ndarray:
    """For each solution, the probability that the noisy search finds it first."""
    choose = next_entity(problem, procedure, shown)
    declared = sorted(range(N), key=shown.value_names.__getitem__)

    @cache
    def search(assigned: frozenset[Pair]) -> np.ndarray:
        """From a partial assignment that some solution completes."""
        left = [i for i, solution in enumerate(problem.solutions) if assigned <= set(enumerate(solution))]
        if len(left) == 1:
            certain = np.zeros((problem.n_solutions, *TERMS))
            certain[left[0], 0, 0] = 1
            return certain
        filled = dict(assigned)
        first = choose(filled)
        others = [entity for entity in range(N) if entity not in filled and entity != first]
        return noisy_choice([fill(assigned, entity, left) for entity in (first, *others)], DELTA)

    def fill(assigned: frozenset[Pair], entity: int, left: list[int]) -> np.ndarray:
        """Try the values of one entity until one leads to a solution."""
        used = {value for _, value in assigned}
        completable = {problem.solutions[i][entity] for i in left}

        def attempt(values: list[int]) -> np.ndarray:
            return noisy_choice([
                search(assigned | {(entity, value)}) if value in completable
                else attempt([other for other in values if other != value])
                for value in values
            ], EPSILON)

        return attempt([value for value in declared if value in problem.candidates(entity) and value not in used])

    return search(frozenset())


def evaluate(polynomials: np.ndarray, epsilon: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Values of the polynomials for all pairs of an epsilon and a delta, along two new last axes."""
    powers = [np.power.outer(noise, np.arange(terms)) for noise, terms in zip((epsilon, delta), TERMS)]
    return np.einsum("...ij,ei,dj->...ed", polynomials, *powers)


def valid_answers(outcomes: Iterable[Mapping[str, Any]], procedure: str) -> Answers:
    """The valid answers to fixed presentations, with their probabilities under a noisy procedure."""
    problems = {problem.id: problem for split in ("main", "heldout") for problem in load_problems(split)}
    valid = (row for row in outcomes if row["status"] == "valid")
    groups = Counter((row["problem"], row["unit"] or row["condition"], row["solution"]) for row in valid)
    polynomials = {
        (id, shown): first_solution_polynomials(problems[id], procedure, problems[id].presentations[shown])
        for id, shown in {group[:2] for group in groups}
    }
    return Answers(
        terms=np.array([polynomials[id, shown][solution] for id, shown, solution in groups]),
        counts=np.array(list(groups.values())),
        clusters=np.array([problems[id].structural_class for id, _, _ in groups]),
    )


def fit(answers: Answers, grid: int = 15, refinements: int = 6) -> np.ndarray:
    """Maximum-likelihood epsilon and delta: a grid search that is repeated around the best point."""
    low, high = np.zeros(2), np.ones(2)
    best, parameters = -np.inf, low
    for size in [grid] + [max(7, grid // 2 + 1)] * refinements:
        points = np.linspace(low, high, size)
        likelihood = np.tensordot(answers.counts, np.log(np.maximum(evaluate(answers.terms, *points.T), 1e-300)), 1)
        i, j = np.unravel_index(likelihood.argmax(), likelihood.shape)
        if likelihood[i, j] > best:
            best, parameters = likelihood[i, j], np.array([points[i, 0], points[j, 1]])
        step = (high - low) / (size - 1)
        low, high = np.maximum(0, parameters - step), np.minimum(1, parameters + step)
    return parameters


def log_likelihood(parameters: np.ndarray, answers: Answers) -> float:
    """Mean log-probability of a valid answer under the given epsilon and delta."""
    probabilities = evaluate(answers.terms, *parameters[:, None])[..., 0, 0]
    return float(answers.counts @ np.log(np.maximum(probabilities, 1e-300)) / answers.counts.sum())


def leave_one_cluster_out(answers: Answers) -> float:
    """As for the mixture. The fits without one structural class use a coarser grid."""
    return mixture.leave_one_cluster_out(answers, partial(fit, grid=5, refinements=2), log_likelihood)
