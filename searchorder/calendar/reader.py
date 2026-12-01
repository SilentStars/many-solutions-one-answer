"""Reads the proposed meeting time from a response."""

from __future__ import annotations

import re

from ..core import Reading, Request
from .problems import WEEKDAYS, Slot

# For these models, the reader of the study was given the whole output, and for the others the visible answer.
READS_WHOLE_OUTPUT = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b", "gpt-oss-120b")

_TIME = re.compile(
    rf"({'|'.join(WEEKDAYS)})\s*,\s*(\d{{1,2}}):(\d{{2}})\s*(?:-|–|—|to)\s*(\d{{1,2}}):(\d{{2}})", re.IGNORECASE
)
_LABEL = re.compile(r"(?:final\s+answer|proposed\s+(?:meeting\s+)?time|answer)\s*[:：]", re.IGNORECASE)
_TEMPLATE = re.compile(r"\bDAY\s*,?\s*$", re.IGNORECASE)  # the unfilled answer format, "DAY, HH:MM - HH:MM"


def _slot(match: re.Match[str]) -> Slot | None:
    """The matched time, or ``None`` if it does not lie on the half-hour grid."""
    day = next(day for day in WEEKDAYS if day.casefold() == match[1].casefold())
    from_hour, from_minute, to_hour, to_minute = map(int, match.groups()[1:])
    start, end = from_hour * 60 + from_minute, to_hour * 60 + to_minute
    on_grid = max(from_hour, to_hour) < 24 and {from_minute, to_minute} <= {0, 30}
    return Slot(day, start, end) if on_grid and start < end else None


def stated_time(text: str) -> Slot | None:
    """The first time after the last answer label, or else the last time in the text."""
    text = text.rsplit("</think>", 1)[-1]
    for label in reversed(list(_LABEL.finditer(text))):
        tail = text[label.end() :]
        for match in _TIME.finditer(tail):
            if _TEMPLATE.search(tail[: match.start()]):
                break
            if slot := _slot(match):
                return slot
    for line in reversed(text.splitlines()):
        line = line.strip().strip("`*_ ")
        for match in reversed(list(_TIME.finditer(line))):
            if not _TEMPLATE.search(line[: match.start()]) and (slot := _slot(match)):
                return slot
    return None


def read(text: str | None, request: Request) -> Reading:
    """Look the stated time up among the feasible times of the problem.

    ``text`` is the visible answer, or ``None`` if there is none. For the models
    in ``READS_WHOLE_OUTPUT`` it also has the reasoning.
    """
    slot = stated_time(text) if text else None
    if slot is None:
        return Reading("unparsed")
    solutions = request.key["solutions"]
    if str(slot) not in solutions:
        return Reading("invalid", detail=str(slot))
    return Reading("valid", solutions.index(str(slot)), detail=str(slot))
