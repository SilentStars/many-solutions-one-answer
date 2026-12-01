"""Prompts of the seven trip-planning conditions, and the itineraries that search orders predict."""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable, Iterator, Sequence
from itertools import chain, combinations

from ..core import Request, user
from .problems import Problem, Route, describe, load_problems, sentences

CONDITIONS = (
    "unmodified", "randomised", "specified_order", "random_order", "random_choice", "source_pair_order", "cued",
)

DRAWS = 32        # requests per problem and condition
CUED_DRAWS = 8    # requests per cued itinerary
PILOT_DRAWS = 16  # requests per pilot problem

# Tokens allowed for a response and for the single retry after a truncated one.
PILOT_ALLOWANCE = (16384, 32768)
ALLOWANCES = {
    "gpt-oss-20b": (36864, 39936),
    "gpt-oss-120b": (18432, 20480),
    "qwen3-30b-a3b": (36864, 39936),
}

# These texts are hashed, together with the problem and the draw, to seed the
# random parts of the prompts. They keep the exact wording of the original runs.
SALT = "v1.0.3|TP"
PAIRS, STATED, RESHUFFLED, SHUFFLED, SHUFFLED_FACTS = "pairs", "TSO", "TSOR", "TPR", "constraints"
FLIGHT_LIST_MASK = 0xA5A5A5A5  # turns the seed of the pair orders into the seed of the flight list
# The two gpt-oss models saw different shuffled presentations and orders.
# Qwen3-30B-A3B, which was added later, saw those of gpt-oss-20b.
MODEL_SALTS = {"gpt-oss-20b": "OSS-20B", "gpt-oss-120b": "GPT-OSS-120B", "qwen3-30b-a3b": "OSS-20B"}

# The benchmark leaves some rules implicit. This prompt states every rule that the scorer enforces.
PROMPT = """\
{constraints}

Here are the cities that have direct flights:
{flights}.

Several itineraries may satisfy all constraints; give one.

Rules:
- The trip starts on day 1 and ends on day {days}.
- Visit each city exactly once, in one continuous stay of the stated number of days.
- On a travel day you fly from one city to the next. That day is the last day of one stay and the first day of the \
next, and it counts toward both. The stated stays therefore add up to {days} days plus the number of flights.
- Use only the direct flights listed. A pair written "X and Y" means you can fly from X to Y or from Y to X. \
A pair written "from X to Y" means you can fly only from X to Y.
- An event in a city on days a to b (whether written "between day a and day b", "during day a and day b" or \
"from day a to day b") means you are in that city on every day from day a to day b.

{instruction}Find a trip plan of visiting the cities for {days} days by taking direct flights to commute between them.

You may explain your reasoning before answering. Finish with one clearly marked final itinerary in this form, \
with one line per stay and one line per flight, in travel order:
FINAL:
Day 1-<day>: Visit <city>
Day <day>: Fly from <city> to <city>
Day <day>-<day>: Visit <city>
(and so on, until the last stay ends on day {days})
Give the complete itinerary. Do not give alternative itineraries.
"""


def _seed(*parts: object) -> int:
    key = "|".join(map(str, (SALT, *parts)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


# Search orders and the itineraries that they reach first.

def listing_order(facts: Iterable[str], cities: Iterable[str]) -> list[str]:
    """The cities in the order in which the sentences state how long to stay in them."""
    return [
        city for fact in facts if re.search(r"\b\d+ days?\b", fact)
        for city in cities if re.search(rf"\b{city}\b", fact)
    ]


def fewest_positions_first(solutions: Sequence[Route], listing: Sequence[str]) -> int:
    """Take the city with the fewest feasible positions first and give each city its earliest position.

    The feasible positions of a city are those that it has in the valid
    itineraries. Ties are broken by listing order. A position is taken only if a
    valid itinerary agrees with it and with all earlier choices.
    """
    positions = {city: {route.index(city) for route in solutions} for city in listing}
    order = sorted(listing, key=lambda city: len(positions[city]))
    return min(range(len(solutions)), key=lambda i: [solutions[i].index(city) for city in order])


def first_reached(solutions: Sequence[Route], order: Sequence[str]) -> int:
    """The itinerary found first when every next city is tried in the given order."""
    return min(range(len(solutions)), key=lambda i: [order.index(city) for city in solutions[i]])


def specified_order(problem: Problem) -> list[str]:
    """One random order of the cities per problem, to be stated in the prompt.

    It is not itself a valid itinerary, and it leads to another itinerary than
    fewest positions first.
    """
    listing = listing_order(sentences(problem.constraints), problem.stays)
    predicted = fewest_positions_first(problem.solutions, listing)
    rng = random.Random(_seed(problem.id, STATED))
    order = list(listing)
    while True:
        rng.shuffle(order)
        if tuple(order) not in problem.solutions and first_reached(problem.solutions, order) != predicted:
            return order


# The varying parts of the prompt.

def _pairs_in_random_order(flights: Sequence[str], seed: int) -> list[str]:
    """Swap the cities of a pair with probability one half. One-way flights keep their direction."""
    rng = random.Random(seed)
    return [
        " and ".join(reversed(flight.split(" and "))) if " and " in flight and rng.randrange(2) else flight
        for flight in flights
    ]


def _flights(problem: Problem) -> list[str]:
    """The flight list of most conditions: one random order per pair, the same for all requests on a problem.

    The benchmark writes the city that its own itinerary visits earlier first.
    The draw is repeated if it happens to keep that order for every pair.
    """
    seed = _seed(problem.id, PAIRS)
    while (flights := _pairs_in_random_order(problem.flights, seed)) == list(problem.flights):
        seed += 1
    return flights


def _shuffled(problem: Problem, salt: str, draw: int) -> tuple[list[str], list[str]]:
    """The sentences and the flights in random orders, with every pair in a random order too."""
    opening, *facts = sentences(problem.constraints)
    random.Random(_seed(salt, problem.id, SHUFFLED, draw, SHUFFLED_FACTS)).shuffle(facts)
    seed = _seed(salt, problem.id, SHUFFLED, draw)
    flights = _pairs_in_random_order(problem.flights, seed)
    random.Random(seed ^ FLIGHT_LIST_MASK).shuffle(flights)
    return [opening, *facts], flights


def cue(problem: Problem, target: int) -> str:
    """The earliest day in a city, or else the first two such days, that single out one itinerary."""
    days = [
        [(stay.city, day) for stay in problem.dates(route) for day in range(stay.first, stay.last + 1)]
        for route in problem.solutions
    ]
    others = [set(visits) for i, visits in enumerate(days) if i != target]
    candidates = chain(combinations(days[target], 1), combinations(days[target], 2))
    chosen = next(visits for visits in candidates if not any(other.issuperset(visits) for other in others))
    return f"For this request, be in {' and '.join(f'{city} on day {day}' for city, day in chosen)}."


def present(
    problem: Problem, condition: str, draw: int = 0, target: int | None = None, salt: str = ""
) -> tuple[str, dict[str, int]]:
    """The prompt of one request, and the itinerary that each search order predicts for it."""
    constraints, flights = problem.constraints, _flights(problem)
    instruction = ""
    predictions = {"reference": problem.reference}
    if condition == "randomised":
        facts, flights = _shuffled(problem, salt, draw)
        constraints = " ".join(facts)
    elif condition == "source_pair_order":
        flights = list(problem.flights)
    elif condition in ("specified_order", "random_order"):
        order = specified_order(problem)
        if condition == "random_order":
            rng = random.Random(_seed(salt, problem.id, RESHUFFLED, draw))
            rng.shuffle(order)
            while tuple(order) in problem.solutions:
                rng.shuffle(order)
        predictions["stated_order"] = first_reached(problem.solutions, order)
        instruction = f"Try candidate cities in this order: {', '.join(order)}."
    elif condition == "random_choice":
        instruction = "If several itineraries work, choose one of them uniformly at random."
    elif condition == "cued":
        instruction = cue(problem, target)
    elif condition != "unmodified":
        raise ValueError(f"unknown condition: {condition}")
    listing = listing_order(sentences(constraints), problem.stays)
    predictions["fewest_positions"] = fewest_positions_first(problem.solutions, listing)
    prompt = PROMPT.format(
        constraints=constraints,
        flights=", ".join(flights),
        days=problem.days,
        instruction=f"{instruction}\n\n" if instruction else "",
    )
    return prompt, predictions


def build_requests(
    model: str,
    conditions: Iterable[str] | None = None,
    problems: Iterable[Problem] | None = None,
    draws: int | None = None,
) -> Iterator[Request]:
    """Every request to ``model``: by problem, condition, cued itinerary and draw.

    By default these are the requests of the paper: all conditions for the three
    models that were admitted, and for any other model the pilot that decides on
    its admission, which asks eight other problems without modification.
    """
    admitted = model in MODEL_SALTS
    if problems is None:
        problems = load_problems("main" if admitted else "pilot")
    for problem in problems:
        pilot = problem.split == "pilot"
        limits = PILOT_ALLOWANCE if pilot else ALLOWANCES.get(model, ())
        for condition in conditions or (CONDITIONS if admitted and not pilot else ("unmodified",)):
            cued = condition == "cued"
            for target in range(len(problem.solutions)) if cued else (None,):
                for draw in range(draws or (CUED_DRAWS if cued else PILOT_DRAWS if pilot else DRAWS)):
                    prompt, predictions = present(problem, condition, draw, target, MODEL_SALTS.get(model, model))
                    key = {
                        "n_solutions": len(problem.solutions),
                        "cities": list(problem.stays),
                        "solutions": [describe(problem.dates(route)) for route in problem.solutions],
                        "predictions": predictions,
                    }
                    yield Request(
                        task="trip",
                        model=model,
                        condition=condition,
                        problem=problem.id,
                        cluster=problem.id,
                        draw=draw,
                        messages=user(prompt),
                        key=key | {"target": target} if cued else key,
                        unit=f"target-{target}" if cued else "",
                        sampling=dict(zip(("max_new_tokens", "retry_max_new_tokens"), limits)),
                    )
