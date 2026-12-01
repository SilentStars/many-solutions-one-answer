"""Reads complete assignments that do not have the requested format.

Answers also come as tables, as lists of houses, or as values without labels.
``other_layouts`` reads them in two steps. The first step goes through the text
after the word "final". It finds tables and headings such as "House 1", and it
accepts several assignments. The second step applies if the first finds no
complete assignment. It takes each part of the text as one assignment and has
stricter rules, but it does not need the word "final".
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache

from .problems import Grid
from .vocabulary import Item, Vocabulary, any_of, fold

Cells = dict[str, str]                 # the value of each attribute in one house
Houses = Mapping[int, Cells | None]    # ``None`` marks a house with contradictory or unclear cells

# The words that announce a final answer, with bullets, heading marks and bold type around them.
_BEFORE, _AFTER = r"^[ \t]*(?:[#>*✅•-]\s*)*", r"(?:\*[\s*]*|\s*):?[ \t]*"
_ANNOUNCED = re.compile(
    rf"{_BEFORE}(?:final\b(?:\s+(?:answer|grid)\b)?|complete\s+assignment\b){_AFTER}", re.I | re.M
)
_FINAL = re.compile(rf"{_BEFORE}final(?:\s+(?:answer|grid)\b)?{_AFTER}", re.I | re.M)
# A line that ends the final answer.
_EXPLANATION = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:draft|alternative|explanation|reasoning|analysis)(?:[ \t]+answer)?[ \t]*:?[ \t]*$",
    re.I | re.M,
)
# A message of gpt-oss that is not its final answer, such as a call of a tool.
_NOT_FINAL = re.compile(
    r"<\|channel\|>(?:commentary|analysis)|<\|(?:recipient|constrain)\|>"
    r"|\bto=(?:container\.exec|python|python_user_visible|functions?\.)\b", re.I
)


def other_layouts(text: str, words: Vocabulary, shows_reasoning: bool) -> list[Grid]:
    """The complete assignments in an answer, in any layout.

    If the visible text of a model also has its reasoning (``shows_reasoning``),
    a text without the word "final" counts only if it looks like a bare answer.
    """
    if _NOT_FINAL.search(text):
        return []
    parts = [part for part in _ANNOUNCED.split(text)[1:] if part.strip()]
    if parts or not shows_reasoning:
        found: list[Houses] = []
        for part in _FINAL.split(text)[1:]:
            part = _EXPLANATION.split(part, maxsplit=1)[0]
            found += [*_tables(part, words), *_lists(part, words)]
        if grids := [grid for houses in found if (grid := complete(houses, words))]:
            return grids
    if not parts and (not shows_reasoning or _is_bare_answer(text)):
        parts = [text]
    return [grid for part in parts if (grid := complete(_single(part.strip(), words), words))]


def complete(houses: Houses, words: Vocabulary) -> Grid | None:
    """The houses in order, if each has a value of every attribute."""
    rows = [houses.get(number) or {} for number in range(1, words.houses + 1)]
    if any(len(row) < len(words.attributes) for row in rows):
        return None
    return [{attribute: row[attribute] for attribute in words.attributes} for row in rows]


# First step: tables and lists after the word "final". The vocabulary gives the
# attribute of a value, whatever its label or column says.

_HOUSE_CELL = re.compile(r"(?:(?:house|home|row)\s*#?\s*)?(\d+)", re.I)
_HOUSE = re.compile(r"(?<!\w)(?:house|home|row)\s*#?\s*(\d+)\s*[:\-–—]?", re.I)
_CELL = re.compile(
    r"([^,;|\n:=()]+?)\s*(?:=|:|\bis\s+)\s*([^,;|\n()]+?)"
    r"(?=\s*(?:[,;|\n)]|$|\b[^,;|\n:=()]+?\s*(?:=|:|\bis\s+)))", re.I
)


def _unless_repeated(items: Iterable[Item | None]) -> Cells | None:
    """The items of one house by attribute, or ``None`` if an attribute comes twice."""
    items = [item for item in items if item]
    cells = dict(items)
    return cells if len(cells) == len(items) else None


def _tables(part: str, words: Vocabulary) -> Iterator[Houses]:
    """The assignments in the table rows of a text. A house that comes again starts a new one."""
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in part.splitlines() if "|" in line]
    if not rows:
        return
    header = next((number for number, row in enumerate(rows) if any(map(words.attribute, row))), None)
    if header is None and not _HOUSE_CELL.fullmatch(rows[0][0]):
        header = 0
    names, rows = ([], rows) if header is None else (rows[header], rows[header + 1 :])
    columns = [column for column, name in enumerate(names) if words.attribute(name)]
    if rows and not columns:  # no column has a known name, so we take all but that of the houses
        of_houses = [column for column, name in enumerate(names) if fold(name) in ("house", "home", "row")] or [0]
        columns = [column for column in range(len(rows[0])) if column != of_houses[-1]][: len(words.attributes)]
    houses: dict[int, Cells | None] = {}
    for row in rows:
        house = next((int(match[1]) for cell in row if (match := _HOUSE_CELL.fullmatch(cell))), 0)
        if not 1 <= house <= words.houses:
            continue
        if house in houses:
            yield houses
            houses = {}
        houses[house] = _unless_repeated(words.item(row[i]) for i in columns if i < len(row))
    yield houses


def _lists(part: str, words: Vocabulary) -> Iterator[Houses]:
    """The assignments in a text with a heading for each house. A house that comes again starts a new one."""
    houses: dict[int, Cells | None] = {}
    for number, text in _sections(part, (heading for heading in _HOUSE.finditer(part) if not _in_table(part, heading))):
        if int(number) in houses:
            yield houses
            houses = {}
        labelled = list(_CELL.finditer(text))
        cells = _unless_repeated(words.item(cell[2].strip(" \t*_`[]{}")) for cell in labelled)
        if cells is not None:
            for *_, (attribute, value) in words.mentions(text, skip=[cell.span() for cell in labelled]):
                cells.setdefault(attribute, value)
        houses[int(number)] = cells
    yield houses


def _sections(part: str, headings: Iterable[re.Match[str]]) -> list[tuple[str, str]]:
    """The number in each heading, and the text up to the next heading."""
    headings = list(headings)
    ends = [heading.start() for heading in headings[1:]] + [len(part)]
    return [(heading[1], part[heading.end() : end]) for heading, end in zip(headings, ends)]


def _in_table(part: str, heading: re.Match[str]) -> bool:
    line = part[: heading.start()].rpartition("\n")[2] + heading[0] + part[heading.end() :].partition("\n")[0]
    line = re.sub(r"<\|[^>\n]*\|>", "", line)  # special tokens of a model are not columns
    return line.strip().startswith("|") or line.count("|") > 1


# Second step: each part is one assignment. Values have to be spelled as in the
# vocabulary, and a repeated house or an unclear cell makes the part unreadable.

_HEADING = re.compile(r"(?:^|;)[\s*•-]*house\s*(\d+)\s*\*{0,3}\s*(?:[:\-–—|]\s*|(?=\s*(?:$|;)))", re.I | re.M)
_NUMBERED_ROW = re.compile(r"^\s*\|?\s*(?:house\s*)?(\d+)\s*\|([^\n]+)", re.I | re.M)
_ANY_CELL = re.compile(r"([A-Za-z][^:=,;|\n]{0,60})\s*[=:]\s*([^,;|\n]+)")
_REASONING = re.compile(
    r"\b(?:let['’]?s|step\s+\d+|clue\s+\d+|explanation|reasoning|because|therefore|consider|case\s+\d+"
    r"|option\s+[a-z]|analysis)\b", re.I
)


def _is_bare_answer(text: str) -> bool:
    """Whether a text names a house, is not too long and has no words that are typical of reasoning."""
    answer = re.sub(r"^\s*(?:answer|solution)\s*:\s*", "", text, flags=re.I | re.M).strip()
    return bool(re.search(r"\bhouse\s*\d+\b", answer, re.I)) and len(answer) <= 12_000 and not _REASONING.search(text)


def _single(part: str, words: Vocabulary) -> Houses:
    """The one assignment of a text. It has no houses if one of them comes twice."""
    houses: dict[int, Cells | None] = {}
    for number, text in _sections(part, _HEADING.finditer(part)) or _NUMBERED_ROW.findall(part):
        if number not in map(str, range(1, words.houses + 1)):
            continue
        if int(number) in houses:
            return {}
        houses[int(number)] = _clear_cells(text, words)
    return houses


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[*`_]", "", text).split()).casefold()


@lru_cache(maxsize=None)
def _plain_spellings(words: Vocabulary) -> dict[str, list[Item]]:
    """The values by plain spelling. A value comes twice for "blue_master" and "bluemaster", which look alike then."""
    spelled: dict[str, list[Item]] = defaultdict(list)
    for spelling, item in {(spelling.casefold(), item) for spelling, item in words.spellings}:
        spelled[_plain(spelling)].append(item)
    return dict(spelled)


def _clear_cells(text: str, words: Vocabulary) -> Cells | None:
    """The values of one house, or ``None`` if a value is missing, unclear or contradicted.

    Cells with an attribute as label come first, and those with an unlisted
    value are ignored. Any other cell, or any value in a text without cells,
    must have exactly one spelling in the list. Two spellings of one
    value count as a contradiction.
    """
    spelled = _plain_spellings(words)
    label = rf"({any_of(words.attributes)})\s*(?:=|:|\bis\s+)\s*"
    labelled = list(re.finditer(rf"{label}([^,;|\n]+?)(?=\s*(?:[,;|\n]|$|\bHouse\s*\d+))", text, re.I))
    stated: set[Item] = set()  # attributes with the plain spelling of their value
    for cell in labelled:
        attribute, value = words.attribute(cell[1]), _plain(cell[2].strip(" \t*`_()[]{}"))
        if any(name == attribute for name, _ in spelled.get(value, ())):
            stated.add((attribute, value))
    cells = list(_ANY_CELL.finditer(text))
    unlabelled = [cell[2].strip(" \t*`_()[]{}") for cell in cells if not (
        any(known.start() <= cell.start() < known.end() for known in labelled)
        or _plain(cell[1]) in map(str.casefold, words.attributes) or _plain(cell[1]).startswith("house ")
    )]
    if not cells:
        spellings = any_of({spelling.casefold() for spelling, _ in words.spellings})
        unlabelled = re.findall(rf"(?<!\w)(?:{spellings})(?!\w)", text, re.I)
    for value in map(_plain, unlabelled):
        if len(spelled.get(value, ())) != 1:
            return None
        stated.add((spelled[value][0][0], value))
    if not len(stated) == len(dict(stated)) == len(words.attributes):
        return None
    return {name: value for name, plain in stated for attribute, value in spelled[plain] if attribute == name}
