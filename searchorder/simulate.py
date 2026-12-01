"""Synthetic responses, for trying the pipeline without a GPU.

These are not outputs of a language model. The simulated model behaves as the paper
describes real ones: in most responses it gives the solution that an ordered search
reaches first, otherwise one of the solutions at random, and now and then no answer.
The responses have the raw format of the model that a request names, so that reading,
scoring and all tests run on them as they do on real responses.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from .core import Request
from .models import model

FOLLOWS_SEARCH = 0.6  # probability of the first solution of the search
NO_ANSWER = 0.03

# How a raw output wraps the reasoning and the answer.
RAW = {
    "none": "{answer}",
    "think": "<think>\n(synthetic)\n</think>\n\n{answer}",
    "harmony": "<|channel|>analysis<|message|>(synthetic)<|end|>"
               "<|start|>assistant<|channel|>final<|message|>{answer}<|return|>",
    "gemma": "<|channel>thought\n(synthetic)<channel|>{answer}",
}

# The search that the simulated model follows: the first of these names for which the request has a prediction.
SEARCHES = {
    "zebra": ("instructed_order", "house_by_house"),
    "calendar": ("first_listed",),
    "colouring": ("static_mrv",),
    "trip": ("stated_order", "fewest_positions"),
}


def _symbolic(key: dict[str, Any], solution: int) -> str:
    values = key["solutions"][solution]
    entities = [f"E{number}" for number in range(1, len(values) + 1)]
    pairs = ", ".join(f"{entity}={value}" for entity, value in zip(entities, values))
    return f"FINAL: {pairs}; consequence={values[entities.index(key['question'])]}"


def _zebra(key: dict[str, Any], solution: int) -> str:
    houses = (", ".join(f"{name}={value}" for name, value in house.items()) for house in key["solutions"][solution])
    return "FINAL: " + "; ".join(f"House {number}: {house}" for number, house in enumerate(houses, 1))


def _calendar(key: dict[str, Any], solution: int) -> str:
    return f"FINAL ANSWER: Here is the proposed time: {key['solutions'][solution]}"


def _colouring(key: dict[str, Any], solution: int) -> str:
    pairs = (f"{vertex}: {colour}" for vertex, colour in enumerate(key["solutions"][solution], 1))
    return f"<final_answer>{{{', '.join(pairs)}}}</final_answer>"


def _trip(key: dict[str, Any], solution: int) -> str:
    stays = [stay.rsplit(" ", 1) for stay in key["solutions"][solution].split(", ")]
    lines = [f"Day {stays[0][1]}: Visit {stays[0][0]}"]
    for (origin, _), (city, days) in zip(stays, stays[1:]):
        lines += [f"Day {days.split('-')[0]}: Fly from {origin} to {city}", f"Day {days}: Visit {city}"]
    return "\n".join(["FINAL:", *lines])


WRITERS: dict[str, Callable[[dict[str, Any], int], str]] = {
    "symbolic": _symbolic, "zebra": _zebra, "calendar": _calendar, "colouring": _colouring, "trip": _trip,
}


def choose(request: Request, rng: random.Random) -> int | None:
    """The solution that the simulated model gives, or ``None`` for no answer."""
    key = request.key
    if rng.random() < NO_ANSWER:
        return None
    if "target" in key:  # the cue leaves one solution
        return key["target"]
    names = SEARCHES.get(request.task) or ("instructed_order", model(request.model).get("primary_procedure", "static_mrv_by_name"))
    predicted = [key["predictions"][name] for name in (*names, *key["predictions"]) if name in key["predictions"]]
    return predicted[0] if predicted and rng.random() < FOLLOWS_SEARCH else rng.randrange(key["n_solutions"])


def output(request: Request) -> str:
    """A raw output, as the model would write it."""
    rng = random.Random(request.seed)

    def answer() -> str:
        solution = choose(request, rng)
        return "I could not find a solution." if solution is None else WRITERS[request.task](request.key, solution)

    if request.condition == "verbalized_sampling":  # five answers in one output
        text = json.dumps({"responses": [{"text": answer(), "probability": 0.2} for _ in range(5)]})
    else:
        text = answer().removeprefix(request.prefill or "")
    raw = RAW[model(request.model)["reasoning"]]
    if request.sampling.get("reasoning") is False:  # the prompt has closed the reasoning already
        raw = raw[raw.index("{answer}") :]
    return raw.replace("{answer}", text)


def simulate(requests: Iterable[Request]) -> Iterator[dict[str, Any]]:
    """One synthetic response per request, in the format of ``generation.generate``."""
    for request in requests:
        text = output(request)
        yield {"request_id": request.request_id, "text": text, "new_tokens": len(text.split()), "truncated": False, "attempts": 1}
