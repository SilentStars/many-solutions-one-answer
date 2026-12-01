"""Components of randomised presentation, one at a time (Symbolic).

``randomised`` renames the values and lists the facts in a new order. The three
conditions here draw a new order for a single part in every request: the names
of the values, the order of the facts, or the names of the entities.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..core import Request, user
from ..hashing import stable_seed
from ..mixture import expected_breadth, forecast_randomised
from ..symbolic.problems import N, PERMUTATIONS, Presentation, Problem, load_problems
from ..symbolic.procedures import PROCEDURES, predict
from ..symbolic.prompts import DRAWS, present

# The part of a presentation that each condition randomises.
PARTS = {"labels_only": "value_names", "fact_order_only": "listing", "names_only": "entity_names"}

# The text that is hashed to draw the order of a request, with the names of that time for models and conditions.
ORDER_KEY = "v1.0.3|PA|main|{model}|{condition}|{problem}|{draw}|first"
HASHED_MODELS = {
    "qwen3-1.7b": "Q17-ON", "olmo-3.1-32b": "OLMO-32B", "gpt-oss-20b": "OSS-20B", "gpt-oss-120b": "GPT-OSS-120B",
}
HASHED_CONDITIONS = {"labels_only": "PA-V", "fact_order_only": "PA-L", "names_only": "PA-N"}

# The mixture of search procedures (``mixture.COMPONENTS``) that the forecasts below are made with. Its weights were
# fitted before these experiments, to the answers to the four fixed presentations (``scripts/checks/mixture_fit.py``).
MIXTURES = {
    "qwen3-1.7b": (
        0, 0.03427454, 0.06133252, 0.26987245, 0.10715410, 0.04125746, 0.01238306, 0, 0.47372587,
    ),
    "olmo-3.1-32b": (
        0.00022871, 0.01736380, 0.18976486, 0.26739190, 0.17054919, 0.02878880, 0.04098003, 0.00105514, 0.28387755,
    ),
    "gpt-oss-20b": (
        0, 0, 0.15515494, 0.17154817, 0.10174301, 0.02199863, 0.04671114, 0.02386331, 0.47898080,
    ),
}
FORECAST_SEED = 10_300_001  # for the simulated answers in the forecasts


def one_part(problem: Problem, condition: str, model: str, draw: int) -> Presentation:
    """The problem as it was generated, except for a random order of one part."""
    key = ORDER_KEY.format(
        model=HASHED_MODELS[model], condition=HASHED_CONDITIONS[condition], problem=problem.hashed_name, draw=draw
    )
    return Presentation(**{PARTS[condition]: tuple(random.Random(stable_seed(key)).sample(range(N), N))})


def components(task: str, model: str, problems: Iterable[Problem] | None, draws: int | None) -> Iterator[Request]:
    problems = load_problems() if problems is None else list(problems)
    for condition in PARTS:
        for problem in problems:
            for draw in range(draws or DRAWS):
                shown = {"unmodified": one_part(problem, condition, model, draw)}
                prompt, key = present(replace(problem, presentations=shown), "unmodified", model)
                yield Request(task, model, condition, problem.id, problem.cluster, draw, user(prompt), key)


@lru_cache(maxsize=None)
def forecast_breadth(model: str, condition: str) -> dict[str, float]:
    """Expected breadth of 32 answers to each main problem, if the model follows its mixture of search procedures.

    The forecast averages over all 120 orders of the part that the condition randomises.
    """
    orders = [Presentation(**{PARTS[condition]: order}) for order in PERMUTATIONS]
    found = {}
    for problem in load_problems():
        first = [[predict(problem, procedure, shown) for shown in orders] for procedure in PROCEDURES]
        shares = np.array([np.bincount(solutions, minlength=problem.n_solutions) for solutions in first]) / len(orders)
        forecast = forecast_randomised(np.array(MIXTURES[model]), shares)
        found[problem.id] = expected_breadth(forecast, FORECAST_SEED)
    return found
