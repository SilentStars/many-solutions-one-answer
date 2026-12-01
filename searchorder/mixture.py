"""The procedure mixture: how much of the answers the eight searches explain, and forecasts of breadth.

For one presentation of a problem with B solutions, every procedure reaches one
solution first. The mixture gives a solution the total weight of the procedures
that reach it first, plus the weight of uniform choice divided by B. All
problems share the weights. They are fitted to the valid answers of free
generation and are then kept fixed: to forecast another condition, we only apply
the procedures to the presentations of that condition.

The functions below take scored outcomes of one model. In the paper these are the
answers to the 72 main problems in the four fixed presentations (the first two for
the two new models).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
from typing import Any, NamedTuple

import numpy as np

from .metrics import cells
from .symbolic.problems import IDENTITY, PERMUTATIONS, Presentation, Problem
from .symbolic.procedures import PROCEDURES, follow, predict

COMPONENTS = (*PROCEDURES, "uniform")
RANDOMISED_SEED, RANDOM_ORDER_SEED = 5_000_001, 6_000_001  # for the simulated answers in the forecasts


class Answers(NamedTuple):
    """Groups of valid answers that a model of the answers cannot tell apart."""

    terms: np.ndarray     # for each group, the probability of the answer under every component
    counts: np.ndarray    # number of answers
    clusters: np.ndarray  # structural class of the problem

    def where(self, chosen: np.ndarray) -> Answers:
        return Answers(*(array[chosen] for array in self))


def valid_answers(outcomes: Iterable[Mapping[str, Any]], procedures: Sequence[str] = PROCEDURES) -> Answers:
    """The valid answers with the predictions of some procedures, followed by uniform choice."""
    groups = Counter(
        (row["structural_class"], row["n_solutions"], *(row["predictions"][p] == row["solution"] for p in procedures))
        for row in outcomes if row["status"] == "valid"
    )
    return Answers(
        terms=np.array([[*predicted, 1 / b] for _, b, *predicted in groups], dtype=float),
        counts=np.array(list(groups.values())),
        clusters=np.array([group[0] for group in groups]),
    )


def fit(answers: Answers, iterations: int = 1000, tolerance: float = 1e-10) -> np.ndarray:
    """Maximum-likelihood weights of the components, by expectation-maximisation from equal weights."""
    weights = np.full(answers.terms.shape[1], 1 / answers.terms.shape[1])
    for _ in range(iterations):
        joint = answers.terms * weights
        previous, weights = weights, answers.counts @ (joint / joint.sum(axis=1, keepdims=True)) / answers.counts.sum()
        if np.abs(weights - previous).max() < tolerance:
            break
    return weights


def log_likelihood(weights: np.ndarray, answers: Answers) -> float:
    """Mean log-probability of a valid answer."""
    return float(answers.counts @ np.log(answers.terms @ weights) / answers.counts.sum())


def leave_one_cluster_out(
    answers: Answers,
    fit: Callable[[Answers], np.ndarray] = fit,
    log_likelihood: Callable[[np.ndarray, Answers], float] = log_likelihood,
) -> float:
    """Mean log-probability of the answers when the parameters are fitted without their structural class."""
    total = 0.0
    for cluster in np.unique(answers.clusters):
        held_out = answers.clusters == cluster
        score = log_likelihood(fit(answers.where(~held_out)), answers.where(held_out))
        total += score * answers.counts[held_out].sum()
    return float(total / answers.counts.sum())


def procedure_shares(outcomes: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Share of the valid answers that each procedure predicts on its own, averaged over presentations.

    A model's primary procedure is the one with the largest share.
    """
    rows = list(outcomes)
    predicted = {(row["problem"], row["condition"]): row["predictions"] for row in rows}
    counts = {key: cell for key, cell in cells(rows, ("problem", "condition")).items() if cell.valid}
    return {
        procedure: float(np.mean([cell.counts[predicted[key][procedure]] / cell.valid for key, cell in counts.items()]))
        for procedure in PROCEDURES
    }


def forecast_unmodified(weights: np.ndarray, problem: Problem) -> dict[int, float]:
    """Probability of each solution when the problem is shown as it was generated."""
    forecast: dict[int, float] = {}
    for procedure, weight in zip(PROCEDURES, weights):
        solution = predict(problem, procedure)
        forecast[solution] = forecast.get(solution, 0.0) + weight
    for solution in range(problem.n_solutions):
        forecast[solution] = forecast.get(solution, 0.0) + weights[-1] / problem.n_solutions
    return forecast


def randomised_shares(problem: Problem) -> np.ndarray:
    """How often each procedure reaches each solution first in the 120 x 120 randomised presentations."""
    shares = []
    for procedure in PROCEDURES:
        listings = PERMUTATIONS if "listing" in procedure else [IDENTITY]  # the others ignore the listing order
        first = [predict(problem, procedure, Presentation(*orders)) for orders in product(PERMUTATIONS, listings)]
        shares.append(np.bincount(first, minlength=problem.n_solutions) / len(first))
    return np.array(shares)


def forecast_randomised(weights: np.ndarray, shares: np.ndarray) -> dict[int, float]:
    """Probability of each solution under randomised presentation, from ``randomised_shares``."""
    return dict(enumerate(weights[:-1] @ shares + weights[-1] / shares.shape[1]))


def forecast_random_order(problem: Problem) -> dict[int, float]:
    """Probability of each solution if the model follows an instructed random order. This needs no weights."""
    first = [follow(problem, *orders) for orders in product(PERMUTATIONS, repeat=2)]
    return dict(enumerate(np.bincount(first, minlength=problem.n_solutions) / len(first)))


def expected_breadth(forecast: Mapping[int, float], seed: int = RANDOMISED_SEED, answers: int = 32) -> float:
    """Expected breadth of a number of valid answers drawn from a forecast, by simulation."""
    probabilities = np.array(list(forecast.values()))
    counts = np.random.default_rng(seed).multinomial(answers, probabilities / probabilities.sum(), size=2000)
    return float(np.mean(answers**2 / (counts**2).sum(axis=1) / len(probabilities)))
