"""Forecasts of the solutions given under randomised presentation and under a random order.

Both were fixed before the runs. For randomised presentation, a mixture of the
three searches and of uniform choice predicts the answers
(``mixture.forecast_randomised``). It uses ``WEIGHTS`` and, for each search, how
often it reaches each solution first in 4,000 randomly drawn presentations. For
the random order, the forecast assumes that the model follows the instruction.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from itertools import product
from typing import Any

import numpy as np

from ..hashing import stable_seed
from ..mixture import fit, valid_answers
from .problems import Problem
from .procedures import PROCEDURES, house_by_house, random_order, shuffle

PRESENTATIONS = 4000
PRESENTATIONS_KEY = "v0.5.1-F1|5000001|{problem}"  # hashed to draw them, in the exact wording of the original

# Weights of the searches, in the order of PROCEDURES, and of uniform choice. They were fitted, see ``fit_weights``, to
# the valid answers of the first free-generation runs. These had the unmodified prompts, the prompts with reversed
# values, and prompts with reversed clues that the paper does not report. gpt-oss-120b had no forecast.
WEIGHTS = {
    "qwen3-1.7b": (0.23632563, 0.00011622, 0.26284307, 0.50071509),
    "olmo-3.1-32b": (0.17869390, 0.00000096, 0.20886103, 0.61244411),
    "gpt-oss-20b": (0.16998493, 0.00196960, 0.18648110, 0.64156436),
}


def fit_weights(outcomes: Iterable[Mapping[str, Any]]) -> np.ndarray:
    """The weights that explain the valid answers of one model best, in the same order as in ``WEIGHTS``."""
    rows = ({**row, "structural_class": row["cluster"]} for row in outcomes)
    return fit(valid_answers(rows, tuple(PROCEDURES)))


def randomised_shares(problem: Problem, presentations: int = PRESENTATIONS) -> np.ndarray:
    """How often each search (row) reaches each solution (column) first in randomly drawn presentations."""
    rng = random.Random(stable_seed(PRESENTATIONS_KEY.format(problem=problem.id)))
    counts = np.zeros((len(PROCEDURES), len(problem.solutions)))
    for _ in range(presentations):
        shown, _ = shuffle(problem, rng)
        for row, search in enumerate(PROCEDURES.values()):
            counts[row, search(problem, shown)] += 1
    return counts / presentations


def random_order_shares(problem: Problem, requests: int = 32) -> np.ndarray:
    """How often the instructed orders of the requests lead to each solution."""
    first = [house_by_house(problem, random_order(problem, draw)) for draw in range(requests)]
    return np.bincount(first, minlength=len(problem.solutions)) / requests


@lru_cache(maxsize=None)
def _possible_counts(answers: int, solutions: int) -> np.ndarray:
    """All ways to distribute a number of answers over the solutions."""
    free = (counts for counts in product(range(answers + 1), repeat=solutions - 1) if sum(counts) <= answers)
    return np.array([(*counts, answers - sum(counts)) for counts in free])


def expected_breadth(probabilities: Sequence[float], answers: int = 32) -> float:
    """Expected breadth of a number of valid answers drawn from the forecast, computed exactly."""
    probabilities = np.array(probabilities) / np.sum(probabilities)
    counts = _possible_counts(answers, len(probabilities))
    log_factorials = np.cumsum(np.log(np.maximum(np.arange(answers + 1), 1)))
    orderings = np.exp(log_factorials[answers] - log_factorials[counts].sum(axis=1))
    likelihood = orderings * np.prod(probabilities**counts, axis=1)
    return float(likelihood @ (answers**2 / (counts**2).sum(axis=1)) / len(probabilities))
