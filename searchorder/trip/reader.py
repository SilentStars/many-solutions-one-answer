"""Reads the final itinerary of a response.

Two readers were written independently of each other. For each model, the one
that was stricter on the pilot responses counts, or the first one if both read
all of them alike. Both read the lines after the last ``FINAL:`` or, without that
label, the last block of lines that states one stay in every city. They pass over
flights and remarks. A line that states a stay unclearly makes the whole response
unreadable.

An itinerary is valid if its stays, with all their dates, are those of a valid
itinerary of the problem.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence

from ..core import Reading, Request
from .problems import Span, describe

# These models use the second reader, all others the first.
SECOND_READER = ("qwen3-30b-a3b", "qwen3-1.7b", "olmo-3.1-32b")

_END_TOKENS = re.compile(r"(?:(?:<\|\w+\|?>|<\w+\|>|<eos>)\s*)+$")  # may still be attached to the answer
_HYPHEN = "[-\u2011\u2013]"  # hyphen, non-breaking hyphen, en dash


def read(text: str | None, request: Request) -> Reading:
    """Look the stated itinerary up among the valid ones of the problem.

    ``text`` is the visible answer, or ``None`` if there is none.
    """
    reader = second_reader if request.model in SECOND_READER else first_reader
    stays = reader(_END_TOKENS.sub("", text or ""), request.key["cities"])
    if not stays:
        return Reading("unparsed")
    itinerary, solutions = describe(stays), request.key["solutions"]
    if itinerary not in solutions:
        return Reading("invalid", detail=itinerary)
    return Reading("valid", solutions.index(itinerary), itinerary)


def _after_label(text: str) -> str | None:
    """The text after the last ``FINAL:``, or ``None`` if there is no such label."""
    _, *after = re.split(r"\bfinal\s*:", text, flags=re.I)
    return after[-1] if after else None


def _mentions(line: str, cities: Iterable[str]) -> list[tuple[int, str]]:
    """Where a line names which city. A frequent misspelling of Dubrovnik is accepted."""
    names = {city: city.replace("Dubrovnik", "Dubrovn?ik") for city in cities}
    return sorted((m.start(), city) for city, name in names.items() for m in re.finditer(rf"\b{name}\b", line, re.I))


# The first reader sorts every line into one of four kinds: a stay, a flight,
# something else, or a stay that it cannot read. A stay has a single date.

_DAYS = re.compile(rf"\bdays?\s+(\d+)\s*{_HYPHEN}\s*(\d+)\b", re.I)
_CELL = re.compile(rf"(?<=\|)\s*(\d+)\s*{_HYPHEN}\s*(\d+)\s*(?=\|)")  # a table cell such as "| 3-5 |"
_VISIT_ON = re.compile(r"\s*[-*|]?\s*day\s+(\d+)\s*:\s*(?:visit\b|stay\s+in\b)", re.I)
_CITY_ON = re.compile(r"\s*[-*|]?\s*day\s+(\d+)\s*:\s*(.+?)\s*[.|]?\s*", re.I)
_FLIGHT = re.compile(r"\b(?:fly|flight|flying|flew)\s+from\b", re.I)
_REMARK = re.compile(
    r"[\s*(]*(?:notes?(?:\s+that\b|\s*:)|explanation\s*:|remarks?\s*:"
    r"|this (?:itinerary|schedule|plan)\b|all (?:stays|length requirements)\b)", re.I
)
_SUMMARY = re.compile(r"[\s*(]*(?:all constraints are satisfied|this itinerary)\s*:", re.I)
_DATED = re.compile(rf"\s*(?:\|?\s*days?\s+\d|\|\s*\d+\s*{_HYPHEN})", re.I)
_EVENT = re.compile(r"\b(?:wedding|conference|workshop|show|relatives?|friends?|meeting|would require)\b", re.I)
_CHANGE = re.compile(r"\b(?:adjust(?:ed)?\s+to|instead|change(?:d)?\s+to)\b", re.I)


def first_reader(text: str, cities: Sequence[str]) -> list[Span]:
    """The stated stays, or an empty list if there is no readable itinerary."""
    text = "".join(" " if unicodedata.category(char) == "Zs" else char for char in text)
    final = _after_label(text)
    lines = (text if final is None else final).replace("**", "").replace("__", "").splitlines()
    if final is not None:
        kinds = [_sort(line, cities) for line in _without_summary(lines)]
        return [] if "unreadable" in kinds else [kind for kind in kinds if isinstance(kind, Span)]
    itinerary: list[Span] = []
    block: list[Span] = []
    for line in [*lines, ""]:
        kind = _sort(line, cities)
        if isinstance(kind, Span):
            block.append(kind)
        elif kind != "flight":
            if sorted(stay.city for stay in block) == sorted(cities):
                itinerary = block
            block = []
    return itinerary


def _without_summary(lines: Iterable[str]) -> Iterator[str]:
    """Leave out a closing summary, up to the next line that starts with a date."""
    summary = False
    for line in lines:
        summary = bool(_SUMMARY.match(line)) or summary and not _DATED.match(line)
        if not summary:
            yield line


def _without_event(note: re.Match[str]) -> str:
    """Drop a note such as ``(wedding on days 3-5)``. Its dates are not those of the stay."""
    return "" if _EVENT.search(note[0]) and not _CHANGE.search(note[0]) else note[0]


def _sort(line: str, cities: Sequence[str]) -> Span | str:
    if _REMARK.match(line):
        return "other"
    if flight := _FLIGHT.search(line):
        before = line[: flight.start()].strip(" \t-*|")
        return "flight" if re.fullmatch(r"(?:day\s+\d+\s*[:–-]?)?", before, re.I) else "other"
    line = re.split(r"\s*//\s*(?:workshop|show|conference|wedding)\b", line, maxsplit=1, flags=re.I)[0]
    line = re.sub(r"\([^()]*\)", _without_event, line)
    dates = set(_DAYS.findall(line) or _CELL.findall(line))
    if one_day := _VISIT_ON.match(line):
        if dates:
            return "unreadable"
        dates = {(one_day[1], one_day[1])}
    if not dates:
        one_day = _CITY_ON.fullmatch(line)
        if one_day and one_day[2].isalpha() and (named := _mentions(one_day[2], cities)):
            return Span(named[0][1], int(one_day[1]), int(one_day[1]))
        return "other"
    named = _mentions(line, cities)
    stated = {city for _, city in named}
    if len(stated) > 1:
        stated = {city for start, city in named if re.search(r"\bvisit\s+$", line[:start], re.I)}
    if len(dates) != 1 or len(stated) != 1:
        return "unreadable"
    ((first, last),) = dates
    return Span(stated.pop(), int(first), int(last))


# The second reader collects all dates in a line. If there are several, the
# words before each date tell whether it belongs to a stay or to an event.

Date = tuple[int, int, int, int]  # start and end within the line, first and last day

_NUMBER = r"[*_`]*\s*(\d+)\s*[*_`]*"
_LEAD = r"\s*(?:>\s*)?"                                  # quotation
_MARKS = r"(?:[-*+•]\s*)?(?:#{1,6}\s*)?(?:[*_`~]+\s*)*"  # bullet, heading and emphasis
_RANGE = re.compile(rf"\bdays?\s*{_NUMBER}\s*{_HYPHEN}\s*{_NUMBER}\b", re.I)
_BARE_RANGE = re.compile(rf"(?<!\d){_NUMBER}\s*{_HYPHEN}\s*{_NUMBER}(?!\d)")
_DAY = re.compile(rf"\bday\s*[*_`]*\s*(\d+)(?!\d)\s*[*_`]*(?!\s*{_HYPHEN})", re.I)
_DAY_VISIT = re.compile(r"\bday\s*[*_`]*\s*(\d+)\s*[*_`]*\s*:\s*[*_`]*\s*visit\b", re.I)
_DAY_LINE = re.compile(rf"\s*{_MARKS}day\s*[*_`]*\s*(\d+)(?!\d)\s*[*_`]*\s*:\s*(.*?)\s*", re.I)
_FLIGHT_WORD = re.compile(r"\b(?:flights?|fly|flies|flying|flew)\b", re.I)
_REMARKS = re.compile(
    rf"{_LEAD}(?:(?:\(\s*)?{_MARKS}(?:notes?|explanation|remarks)\b\s*:?(?:\s|$)"
    rf"|{_MARKS}(?:this\s+(?:itinerary|schedule)|all\s+stays|all\s+length\s+requirements)\b)", re.I
)
_CLOSING = re.compile(rf"{_LEAD}{_MARKS}all\s+constraints\s+are\s+satisfied\s*:", re.I)
_EVENT_WORD = re.compile(
    r"\b(?:event|workshop|show|wedding|meeting|conference|ceremony|festival|appointment|party|concert|birthday"
    r"|anniversary|friends?|relatives?|family)\b", re.I
)
_CONDITION_WORD = re.compile(
    r"\b(?:window|condition(?:al)?|constraint|required?|requires|need(?:ed|s)?|necessary|invalid|trip\s+ends?"
    r"|ends?\s+on)\b", re.I
)
_CHANGE_WORD = re.compile(
    r"\b(?:adjust(?:ed|ment)?|instead|rather|correct(?:ed|ion)?|replac(?:e|ed|ement)|chang(?:e|ed|es)"
    r"|reschedul(?:e|ed)|shift(?:ed)?|moved?|should\s+be|use\s+days?)\b", re.I
)


def second_reader(text: str, cities: Sequence[str]) -> list[Span]:
    """The stated stays, or an empty list if there is no readable itinerary."""
    final = _after_label(text)
    lines = _last_block(text.splitlines(), cities) if final is None else final.splitlines()
    stays: list[Span] = []
    for line in _without_remarks(lines):
        if _is_dated(line) and not _FLIGHT_WORD.search(line):
            stay = _stay(line, cities)
            if stay is None:
                return []
            stays.append(stay)
    return stays


def _without_remarks(lines: Iterable[str]) -> Iterator[str]:
    """Leave out remarks up to the next blank line, and everything from a closing summary on."""
    remark = False
    for line in lines:
        if _CLOSING.match(line):
            return
        if remark:
            remark = bool(line.strip())
        elif _REMARKS.match(line):
            remark = True
        else:
            yield line


def _last_block(lines: Iterable[str], cities: Sequence[str]) -> list[str]:
    """The last run of lines that states one stay in every city. A blank line ends a run outside of code fences."""
    best: list[str] = []
    block: list[str] = []
    named: list[str] = []
    fenced = remark = False

    def close() -> None:
        nonlocal best, block, named
        if sorted(named) == sorted(cities):
            best = block
        block, named = [], []

    for line in lines:
        if _CLOSING.match(line):
            break
        if line.lstrip().startswith("```"):
            fenced = not fenced
            if block:
                block.append(line)
        elif remark:
            remark = bool(line.strip())
        elif _REMARKS.match(line):
            close()
            remark = True
        elif not line.strip():
            if not fenced:
                close()
        elif _FLIGHT_WORD.search(line):
            continue
        elif stay := _stay(line, cities):
            block.append(line)
            named.append(stay.city)
        elif not fenced or _is_dated(line):
            close()
    close()
    return best


def _ranges(line: str) -> list[Date]:
    """All ranges of days. A row of a table may leave out the word "day"."""
    ranges = [(*m.span(), int(m[1]), int(m[2])) for m in _RANGE.finditer(line)]
    if "|" in line:
        for m in _BARE_RANGE.finditer(line):
            if not any(m.start() < end and start < m.end() for start, end, *_ in ranges):
                ranges.append((*m.span(), int(m[1]), int(m[2])))
    return sorted(ranges)


def _is_dated(line: str) -> bool:
    return bool(_ranges(line) or _DAY_VISIT.search(line) or _DAY_LINE.fullmatch(line))


def _is_event(line: str, date: Date) -> bool:
    """Whether the words between the previous date and this one mark it as the date of an event."""
    if _CHANGE_WORD.search(line):
        return False
    previous = max((end for _, end, *_ in _ranges(line) if end <= date[0]), default=0)
    words = line[max(previous, date[0] - 80) : date[0]]
    return bool(_EVENT_WORD.search(words) or _CONDITION_WORD.search(words))


def _stay(line: str, cities: Sequence[str]) -> Span | None:
    ranges = _ranges(line)
    single = [
        (*m.span(), int(m[1]), int(m[1])) for m in _DAY.finditer(line)
        if not any(start <= m.start() and m.end() <= end for start, end, *_ in ranges)
    ]
    # If a date is repeated, only its first occurrence matters.
    distinct = {date[2:]: date for date in reversed(ranges)}
    if visit := _DAY_VISIT.search(line):
        first = last = int(visit[1])
        others = [date for date in (*distinct.values(), *single) if date[2:] != (first, last)]
        if not all(_is_event(line, date) for date in others):
            return None
    elif stay := _city_on_day(line, cities):
        others = [date for days, date in distinct.items() if days != stay[1:]]
        return stay if all(_is_event(line, date) for date in others) else None
    elif ranges:
        dates = [*({date[2:]: date for date in reversed(single)} | distinct).values()]
        if len(dates) > 1:
            dates = [date for date in dates if not _is_event(line, date)]
        if len(dates) != 1:
            return None
        first, last = dates[0][2:]
    else:
        return None
    named = _mentions(line, cities)
    verb = re.search(r"\bvisit\b", line, re.I)
    visited = [city for start, city in named if verb and start >= verb.end()]
    stated = set(visited[:1]) or {city for _, city in named}
    return Span(stated.pop(), first, last) if len(stated) == 1 and first <= last else None


def _city_on_day(line: str, cities: Sequence[str]) -> Span | None:
    """A line such as ``Day 5: Rome``, which may end in a comment about an event."""
    match = _DAY_LINE.fullmatch(line)
    if match is None:
        return None
    name, comment = match[2], None
    if "//" in name:
        name, comment = name.split("//", 1)
    elif note := re.search(r"\s+\(([^()]*)\)$", name):
        name, comment = name[: note.start()], note[1]
    if comment is not None and not _EVENT_WORD.search(comment):
        return None
    name = re.sub(r"^[*_`~]+\s*|\s*[*_`~]+$", "", name.strip())
    named = _mentions(name, cities) if name.isalpha() else []
    return Span(named[0][1], int(match[1]), int(match[1])) if named else None
