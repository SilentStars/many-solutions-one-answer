"""Trip-planning problems from the NATURAL PLAN benchmark.

A benchmark instance names the cities of a trip, the length of the stay in each,
the direct flights and some dated events, and publishes one itinerary. We keep
the instances whose published itinerary is the only valid one, take out the
first event whose removal leaves two to six valid itineraries, and draw 48 of
these problems for the analysis and eight for the pilot. A solution is an index
into ``Problem.solutions``.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import NamedTuple

from ..core import read_jsonl, write_jsonl

DATA = Path(__file__).resolve().parents[2] / "data" / "trip" / "problems.jsonl"
SELECTION_SEED = 10300001

Route = tuple[str, ...]  # an itinerary, as the order in which it visits the cities


class Span(NamedTuple):
    """Consecutive days in one city: a stay, or the dates of an event there."""

    city: str
    first: int
    last: int


@dataclass(frozen=True)
class Problem:
    """A trip whose stays have fixed lengths, so that the order of the cities determines every date."""

    id: str                            # the benchmark's own id
    split: str                         # "main" or "pilot"
    constraints: str                   # the benchmark's sentences about the stays and the events
    removed_event: str                 # the sentence that we took out
    stays: Mapping[str, int]           # city -> number of days
    flights: tuple[str, ...]           # "X and Y" (both ways) or "from X to Y" (one way)
    events: tuple[Span, ...]           # when one has to be in a certain city
    solutions: tuple[Route, ...] = ()  # all valid itineraries, sorted by city names
    reference: int = 0                 # the published itinerary, as an index into ``solutions``

    @property
    def days(self) -> int:
        """Length of the trip. A flight day belongs to the stays before and after it."""
        return 1 + sum(length - 1 for length in self.stays.values())

    def dates(self, route: Route) -> tuple[Span, ...]:
        """The stays of an itinerary with their first and last days."""
        spans: list[Span] = []
        for city in route:
            first = spans[-1].last if spans else 1
            spans.append(Span(city, first, first + self.stays[city] - 1))
        return tuple(spans)

    def legs(self) -> set[tuple[str, str]]:
        """Every pair (origin, destination) with a direct flight."""
        legs: set[tuple[str, str]] = set()
        for flight in self.flights:
            if flight.startswith("from "):
                origin, destination = flight.removeprefix("from ").split(" to ")
                legs.add((origin, destination))
            else:
                x, y = flight.split(" and ")
                legs |= {(x, y), (y, x)}
        return legs

    def covers_events(self, stay: Span) -> bool:
        """Whether a stay includes all dates of the events in its city."""
        return all(stay.first <= e.first and e.last <= stay.last for e in self.events if e.city == stay.city)


def describe(stays: Iterable[Span]) -> str:
    """Stays as text, for example ``Paris 1-2, Lyon 2-6``."""
    return ", ".join(f"{city} {first}-{last}" for city, first, last in stays)


def load_problems(split: str = "main") -> tuple[Problem, ...]:
    """The 48 problems of the analysis or the eight of the pilot, in the order in which they were drawn."""
    return tuple(
        Problem(**row | {
            "flights": tuple(row["flights"]),
            "events": tuple(Span(*event) for event in row["events"]),
            "solutions": tuple(map(tuple, row["solutions"])),
        })
        for row in read_jsonl(DATA)
        if row["split"] == split
    )


def solve_depth_first(problem: Problem) -> set[Route]:
    """All valid itineraries, found by adding one city after another."""
    legs = problem.legs()
    routes: set[Route] = set()

    def extend(route: Route, day: int) -> None:
        if len(route) == len(problem.stays):
            routes.add(route)
        for city, length in problem.stays.items():
            stay = Span(city, day, day + length - 1)
            if city not in route and (not route or (route[-1], city) in legs) and problem.covers_events(stay):
                extend((*route, city), stay.last)

    extend((), 1)
    return routes


def solve_by_subsets(problem: Problem) -> set[Route]:
    """All valid itineraries, found by dynamic programming over subsets of the cities.

    The first day of a stay depends only on which cities came before it. The
    ways to finish a trip therefore depend only on the set of visited cities and
    on the last of them.
    """
    legs = problem.legs()

    @cache
    def endings(visited: frozenset[str], last: str | None) -> tuple[Route, ...]:
        if len(visited) == len(problem.stays):
            return ((),)
        day = 1 + sum(problem.stays[city] - 1 for city in visited)
        return tuple(
            (city, *ending)
            for city in problem.stays.keys() - visited
            if (last is None or (last, city) in legs)
            and problem.covers_events(Span(city, day, day + problem.stays[city] - 1))
            for ending in endings(visited | {city}, city)
        )

    return set(endings(frozenset(), None))


def solve(problem: Problem) -> tuple[Route, ...]:
    """All valid itineraries, on which the two solvers have to agree."""
    routes = solve_depth_first(problem)
    if routes != solve_by_subsets(problem):
        raise ValueError(f"the two solvers disagree on {problem.id}")
    return tuple(sorted(routes))


# Building the problem file from the benchmark.

_EVENT = re.compile(r"(?:between|during|from) day (\d+) (?:and|to) day (\d+)", re.IGNORECASE)


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text.strip())


def dated_events(constraints: str, cities: Iterable[str]) -> dict[str, Span]:
    """The sentences that announce an event, with the city and the days that they name."""
    events: dict[str, Span] = {}
    for sentence in sentences(constraints):
        if days := _EVENT.search(sentence):
            (city,) = (city for city in cities if re.search(rf"\b{city}\b", sentence))
            events[sentence] = Span(city, int(days[1]), int(days[2]))
    return events


def parse(name: str, instance: Mapping[str, str]) -> Problem:
    """A benchmark instance with all of its events."""
    published = tuple(instance["cities"].split("**"))
    stays = dict(zip(published, map(int, instance["durations"].split("**")), strict=True))
    constraints, rest = instance["prompt_0shot"].split("\n\nHere are the cities that have direct flights:\n")
    problem = Problem(
        id=name,
        split="",
        constraints=constraints,
        removed_event="",
        stays=stays,
        flights=tuple(rest.split(".\n\n")[0].split(", ")),
        events=tuple(dated_events(constraints, stays).values()),
    )
    solutions = solve(problem)
    return replace(problem, solutions=solutions, reference=solutions.index(published))


def relax(problem: Problem) -> Problem | None:
    """Take out the first event whose removal leaves two to six valid itineraries."""
    published = problem.solutions[problem.reference]
    for sentence, event in dated_events(problem.constraints, problem.stays).items():
        relaxed = replace(
            problem,
            constraints=problem.constraints.replace(sentence, "", 1),
            removed_event=sentence,
            events=tuple(other for other in problem.events if other != event),
        )
        solutions = solve(relaxed)
        if 2 <= len(solutions) <= 6:
            return replace(relaxed, solutions=solutions, reference=solutions.index(published))
    return None


def select(problems: Sequence[Problem]) -> tuple[list[Problem], list[Problem]]:
    """Draw 16 problems each with B = 2, B = 3 and B = 4 to 6, and eight others for the pilot."""
    rng = random.Random(SELECTION_SEED)
    main: list[Problem] = []
    pilot: list[Problem] = []
    for sizes, pilots in (((2,), 3), ((3,), 3), ((4, 5, 6), 2)):
        stratum = sorted((p for p in problems if len(p.solutions) in sizes), key=lambda p: p.id)
        rng.shuffle(stratum)
        pilot += [replace(problem, split="pilot") for problem in stratum[:pilots]]
        main += [replace(problem, split="main") for problem in stratum[pilots : pilots + 16]]
    return main, pilot


def rebuild(source: str | Path, destination: str | Path = DATA) -> dict[str, int]:
    """Write the problem file again from the benchmark's ``trip_planning.json``.

    Returns how many problems pass each step.
    """
    benchmark = json.loads(Path(source).read_text(encoding="utf-8"))
    problems = [parse(name, instance) for name, instance in benchmark.items()]
    unique = [problem for problem in problems if len(problem.solutions) == 1]
    eligible = [relaxed for problem in unique if (relaxed := relax(problem))]
    main, pilot = select(eligible)
    write_jsonl(destination, map(asdict, main + pilot))
    return {"benchmark": len(problems), "unique": len(unique), "eligible": len(eligible),
            "main": len(main), "pilot": len(pilot)}
