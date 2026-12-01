"""Calendar-scheduling problems from the NATURAL PLAN benchmark.

Each problem asks for one meeting time that suits every participant. The
benchmark publishes a single answer, the earliest feasible time, although many
problems have several. We rebuild every problem from its prompt, keep those for
which the published answer is indeed the earliest time that we find, remove the
request for the earliest availability, and use problems with two to six feasible
times. A solution is an index into ``Problem.solutions``, which lists the
feasible times in chronological order.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..core import read_jsonl, write_jsonl

DATA = Path(__file__).resolve().parents[2] / "data" / "calendar" / "problems.jsonl"

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
WORK_START, WORK_END = 9 * 60, 17 * 60  # times are minutes after midnight
HALF_HOUR = 30                          # all meetings start and end on the half-hour

# Seeds of the two random draws of problems: 16 for the pilot, then 72 for the study.
PILOT_SEED, MAIN_SEED = 10000002, 10000001


def clock(minutes: int) -> str:
    """``570`` becomes ``9:30``."""
    return f"{minutes // 60}:{minutes % 60:02d}"


def minutes(time: str) -> int:
    """``9:30`` becomes ``570``."""
    hour, minute = time.split(":")
    return int(hour) * 60 + int(minute)


@dataclass(frozen=True)
class Slot:
    """A possible meeting time. ``str(slot)`` is the benchmark's answer format."""

    day: str
    start: int
    end: int

    def __str__(self) -> str:
        return f"{self.day}, {clock(self.start)} - {clock(self.end)}"


@dataclass(frozen=True)
class Problem:
    id: str
    split: str                          # "main", or "pilot" for problems used to test the setup
    people: tuple[str, ...]
    days: tuple[str, ...]
    duration: int                       # length of the meeting in minutes
    busy: Mapping[str, Mapping[str, tuple[tuple[int, int], ...]]]  # person -> day -> meetings
    preferences: tuple[tuple[str, str, int, int], ...]  # person, day, and the hours to avoid
    prompt: str
    solutions: tuple[Slot, ...] = ()

    def candidates(self, days: Sequence[str] | None = None) -> tuple[Slot, ...]:
        """All times of the right length within working hours, feasible or not."""
        starts = range(WORK_START, WORK_END - self.duration + 1, HALF_HOUR)
        return tuple(Slot(day, start, start + self.duration) for day in days or self.days for start in starts)

    def blocked(self) -> Iterator[tuple[str, int, int]]:
        """Every stretch of time in which somebody is busy or prefers not to meet."""
        for calendar in self.busy.values():
            for day, meetings in calendar.items():
                yield from ((day, start, end) for start, end in meetings)
        yield from ((day, start, end) for _, day, start, end in self.preferences)


def solve(problem: Problem) -> tuple[Slot, ...]:
    """All feasible times: candidates that overlap no blocked stretch of time."""
    blocked = tuple(problem.blocked())
    return tuple(
        slot
        for slot in problem.candidates()
        if not any(slot.day == day and slot.start < end and slot.end > start for day, start, end in blocked)
    )


def solve_by_half_hours(problem: Problem) -> tuple[Slot, ...]:
    """A second solver, used as a check: strike out half-hours, then look for long enough gaps."""
    free = {(day, time) for day in problem.days for time in range(WORK_START, WORK_END, HALF_HOUR)}
    for day, start, end in problem.blocked():
        free -= {(day, time) for time in range(start, end, HALF_HOUR)}
    gaps = [
        (day, start)
        for day, start in free
        if all((day, time) in free for time in range(start, start + problem.duration, HALF_HOUR))
    ]
    gaps.sort(key=lambda gap: (WEEKDAYS.index(gap[0]), gap[1]))
    return tuple(Slot(day, start, start + problem.duration) for day, start in gaps)


# Rebuilding the problem file from the benchmark.

_DAY = "|".join(WEEKDAYS)
_TASK = re.compile(r"^TASK: .* a meeting for (.+?) for (one hour|half an hour) between .* on (.+?)\. *$", re.M)
_MEETINGS = re.compile(rf"({_DAY}) during ((?:\d+:\d+ to \d+:\d+(?:, )?)+)")
_INTERVAL = re.compile(r"(\d+:\d+) to (\d+:\d+)")
# "Ann would rather not meet on Monday after 14:00." A sentence such as
# "Tuesday before 11:00." continues the preference of the person named last.
_PREFERENCE = re.compile(
    rf"(?:(\w+) (?:would rather not|would like to avoid|do not want to|can not) [a-z ]*on )?"
    rf"({_DAY})(?: (before|after) (\d+:\d+))?\."
)
_EARLIEST = re.compile(r"(?:The group|You) would like to [a-z ]* at their earlist availability\.")  # sic


def derive_prompt(prompt: str) -> str:
    """The benchmark's prompt without the wish for the earliest time, with our final instruction."""
    text = prompt.split("SOLUTION:", 1)[0].rstrip()
    if _EARLIEST.search(text):
        text = re.sub(r"\n{3,}", "\n\n", _EARLIEST.sub("", text)).rstrip()
    return (
        f"{text}\n\nSeveral times may satisfy all constraints; give one.\n"
        "FINAL ANSWER: Here is the proposed time: DAY, HH:MM - HH:MM"
    )


def parse(name: str, prompt: str) -> Problem:
    """Rebuild a problem from the benchmark's zero-shot prompt."""
    names, length, when = _TASK.search(prompt).groups()
    people = tuple(re.split(r", | and ", names))
    days = tuple(day for day in WEEKDAYS if day in when)
    busy: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {p: {day: () for day in days} for p in people}
    preferences = []
    person = ""
    for line in prompt.split("Here are the existing schedules", 1)[1].splitlines()[1:]:
        if " during " in line:
            for day, times in _MEETINGS.findall(line):
                busy[line.split()[0]][day] = tuple((minutes(a), minutes(b)) for a, b in _INTERVAL.findall(times))
        for named, day, relation, time in _PREFERENCE.findall(line):
            person = named or person
            start = minutes(time) if relation == "after" else WORK_START
            end = minutes(time) if relation == "before" else WORK_END
            preferences.append((person, day, start, end))
    return Problem(
        id=name,
        split="",
        people=people,
        days=days,
        duration=60 if length == "one hour" else 30,
        busy=busy,
        preferences=tuple(preferences),
        prompt=derive_prompt(prompt),
    )


def _draw(problems: Sequence[Problem], seed: int, size: int) -> list[Problem]:
    """Draw equally often from B = 2, B = 3-4 and B = 5-6, mixing one-day and longer problems."""
    rng = random.Random(seed)
    strata: dict[tuple[int, bool], list[Problem]] = defaultdict(list)
    for problem in problems:
        band = (len(problem.solutions) - 1) // 2  # 0 for B = 2, 1 for B = 3-4, 2 for B = 5-6
        strata[band, len(problem.days) == 1].append(problem)
    for members in strata.values():
        rng.shuffle(members)
    drawn: list[Problem] = []
    for band in range(3):
        wanted = size // 3 + (band < size % 3)
        one_day, longer = strata[band, True], strata[band, False]
        n_one_day = min(wanted - min(wanted // 2, len(longer)), len(one_day))
        drawn += one_day[:n_one_day] + longer[: wanted - n_one_day]
    return [problem for problem in problems if problem in drawn]


def rebuild(source: str | Path, destination: str | Path = DATA) -> dict[str, int]:
    """Write the problem file again from the benchmark's ``calendar_scheduling.json``.

    Returns how many problems pass each step.
    """
    benchmark = json.loads(Path(source).read_text(encoding="utf-8"))
    confirmed = []
    for name, row in benchmark.items():
        problem = parse(name, row["prompt_0shot"])
        problem = replace(problem, solutions=solve(problem))
        if problem.solutions != solve_by_half_hours(problem):
            raise ValueError(f"the two solvers disagree on {name}")
        published = row["golden_plan"].removeprefix("Here is the proposed time: ").strip()
        if problem.solutions and str(problem.solutions[0]) == published:
            confirmed.append(problem)
    eligible = [problem for problem in confirmed if 2 <= len(problem.solutions) <= 6]
    pilot = _draw(eligible, PILOT_SEED, 16)
    main = _draw([problem for problem in eligible if problem not in pilot], MAIN_SEED, 72)
    write_jsonl(destination, [_to_json(replace(p, split="main")) for p in main]
                + [_to_json(replace(p, split="pilot")) for p in pilot])
    return {"benchmark": len(benchmark), "confirmed": len(confirmed), "eligible": len(eligible),
            "pilot": len(pilot), "main": len(main)}


def _to_json(problem: Problem) -> dict[str, Any]:
    def span(start: int, end: int) -> str:
        return f"{clock(start)}-{clock(end)}"

    return {
        "id": problem.id,
        "split": problem.split,
        "people": problem.people,
        "days": problem.days,
        "duration": problem.duration,
        "busy": {p: {day: [span(*m) for m in ms] for day, ms in c.items()} for p, c in problem.busy.items()},
        "preferences": [{"person": p, "day": day, "avoid": span(a, b)} for p, day, a, b in problem.preferences],
        "solutions": [str(slot) for slot in problem.solutions],
        "prompt": problem.prompt,
    }


def _from_json(row: Mapping[str, Any]) -> Problem:
    def span(text: str) -> tuple[int, int]:
        start, end = text.split("-")
        return minutes(start), minutes(end)

    def slot(text: str) -> Slot:
        day, times = text.split(", ")
        return Slot(day, *span(times.replace(" ", "")))

    return Problem(
        id=row["id"],
        split=row["split"],
        people=tuple(row["people"]),
        days=tuple(row["days"]),
        duration=row["duration"],
        busy={p: {day: tuple(map(span, ms)) for day, ms in c.items()} for p, c in row["busy"].items()},
        preferences=tuple((p["person"], p["day"], *span(p["avoid"])) for p in row["preferences"]),
        prompt=row["prompt"],
        solutions=tuple(map(slot, row["solutions"])),
    )


def load_problems(split: str = "main") -> tuple[Problem, ...]:
    """The 72 problems of the study, or the 16 of the pilot."""
    return tuple(_from_json(row) for row in read_jsonl(DATA) if row["split"] == split)
