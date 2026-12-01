"""Prompts of the six calendar conditions."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Iterator, Sequence

from ..core import Request, user
from .problems import Problem, Slot, clock, load_problems

CONDITIONS = ("unmodified", "randomised", "specified_order", "random_order", "random_choice", "cued")

DRAWS = 32       # requests per problem and condition
CUED_DRAWS = 8   # requests per cued solution

# Tokens allowed for a response and for the single retry after a truncated one.
# The pilot set these limits for each model.
ALLOWANCES = {
    "qwen3-1.7b": (15360, 16384),
    "olmo-3.1-32b": (8192, 9216),
    "gpt-oss-20b": (4096, 5120),
    "gpt-oss-120b": (3072, 4096),
    "qwen3-30b-a3b": (7168, 8192),
    "gemma-4-26b-a4b": (11264, 12288),
}

# These keys are hashed with the problem and the draw to seed the random
# presentations and orders. They keep the exact text of the original runs.
PEOPLE_AND_DAYS_KEY = "v1.0.0|NP|NPR"
INTERVALS_KEY = "v1.0.0|NP|NPR-intervals"
TIMES_KEY = "v1.0.0|NP|NSOR"


def _generator(key: str, problem: Problem, draw: int) -> random.Random:
    digest = hashlib.sha256(f"{key}|{problem.id}|{draw}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _join(people: Sequence[str]) -> str:
    return f"{', '.join(people[:-1])} and {people[-1]}"


def _randomised(problem: Problem, draw: int) -> tuple[str, list[str]]:
    """The same facts with participants, days and busy intervals in a random order."""
    people, days = list(problem.people), list(problem.days)
    rng = _generator(PEOPLE_AND_DAYS_KEY, problem, draw)
    rng.shuffle(people)
    rng.shuffle(days)
    rng = _generator(INTERVALS_KEY, problem, draw)
    schedules = []
    for person in people:
        parts = []
        for day in days:
            meetings = list(problem.busy[person][day])
            rng.shuffle(meetings)
            times = ", ".join(f"{clock(start)} to {clock(end)}" for start, end in meetings)
            parts.append(f"{day} during {times}" if meetings else f"{day} has no meetings")
        schedules.append(f"{person} has meetings on {'; '.join(parts)}.")
    # Only the task line, which names the participants, and the schedules change.
    lines = problem.prompt.replace(_join(problem.people), _join(people), 1).splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("Here are the existing schedules")) + 1
    rest = [line for line in lines[first + len(people) :] if line.strip()]
    return "\n".join(lines[:first] + schedules + rest), days


def present(problem: Problem, condition: str, draw: int = 0, target: int | None = None) -> tuple[str, tuple[Slot, ...]]:
    """The prompt of one request, and the candidate times in the order that it lists or suggests."""
    prompt, times = problem.prompt, problem.candidates()
    if condition == "randomised":
        prompt, days = _randomised(problem, draw)
        times = problem.candidates(days)
    elif condition in ("specified_order", "random_order"):
        if condition == "specified_order":
            times = times[::-1]  # from the last time to the first
        else:
            shuffled = list(times)
            _generator(TIMES_KEY, problem, draw).shuffle(shuffled)
            times = tuple(shuffled)
        prompt += f"\n\nTry candidate start times in this order: {'; '.join(map(str, times))}."
    elif condition == "random_choice":
        prompt += "\n\nIf several times work, choose one of them uniformly at random."
    elif condition == "cued":
        slot = problem.solutions[target]
        prompt += (
            f"\n\nThe meeting must fit within the time window {slot.day}, {clock(slot.start)} to {clock(slot.end)}."
        )
    elif condition != "unmodified":
        raise ValueError(f"unknown condition: {condition}")
    return prompt, times


def predictions(problem: Problem, times: Sequence[Slot]) -> dict[str, int]:
    """The solution that each search order reaches first.

    ``earliest_time`` goes through the days in calendar order, ``first_listed``
    through the times in the order of the prompt.
    """
    return {
        "earliest_time": 0,
        "first_listed": min(range(len(problem.solutions)), key=lambda i: times.index(problem.solutions[i])),
    }


def build_requests(
    model: str,
    conditions: Iterable[str] | None = None,
    problems: Iterable[Problem] | None = None,
    draws: int | None = None,
) -> Iterator[Request]:
    """Every request to ``model``: by problem, condition, cued solution and draw.

    By default these are the requests of the paper. The prompts are the same
    for all models.
    """
    limits = dict(zip(("max_new_tokens", "retry_max_new_tokens"), ALLOWANCES.get(model, ())))
    for problem in load_problems() if problems is None else problems:
        for condition in conditions or CONDITIONS:
            cued = condition == "cued"
            for target in range(len(problem.solutions)) if cued else (None,):
                for draw in range(draws or (CUED_DRAWS if cued else DRAWS)):
                    prompt, times = present(problem, condition, draw, target)
                    key = {
                        "n_solutions": len(problem.solutions),
                        "solutions": [str(slot) for slot in problem.solutions],
                        "predictions": predictions(problem, times),
                    }
                    yield Request(
                        task="calendar",
                        model=model,
                        condition=condition,
                        problem=problem.id,
                        cluster=problem.id,
                        draw=draw,
                        messages=user(prompt),
                        key=key | {"target": target} if cued else key,
                        unit=f"target-{target}" if cued else "",
                        sampling=limits,
                    )
