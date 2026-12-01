"""Reads the assignment that a response states.

The prompts ask for a last line such as ``FINAL: House 1: Name=Eric, Pet=cat; House 2: ...``.
``final_lines`` reads this format. Only if it finds no complete assignment,
``layouts.py`` looks for tables, lists and other layouts. An assignment is
complete if every house has a value of every attribute.

A response may repeat its assignment, but it is ambiguous if it states two
different ones. A single assignment is valid if it is a solution of the puzzle.
"""

from __future__ import annotations

import re

from ..core import Reading, Request
from ..models import model as settings
from .layouts import complete, other_layouts
from .problems import Grid, describe
from .vocabulary import Attributes, Vocabulary, any_of, vocabulary

# The houses of an assignment, each with its cells (label and value) as they are written.
Written = tuple[tuple[str, tuple[tuple[str, str], ...]], ...]

_FINAL = re.compile(r"^[\s#>*✅-]*FINAL(?:\s+ANSWER)?\*{0,3}\s*:\s*", re.I | re.M)

# The tokens at which a model stops. One of them can still be attached to its answer.
END_TOKENS = {
    "qwen3-1.7b": r"<\|im_end\|>",
    "olmo-3.1-32b": r"<\|endoftext\|>",
    "gpt-oss-20b": r"<\|return\|>",
    "gpt-oss-120b": r"<\|return\|>",
    "qwen3-30b-a3b": r"<\|(?:im_end|endoftext)\|>|</s>",
    "gemma-4-26b-a4b": r"<eos>|<turn\|>|<\|tool_response>",
}

# In these conditions, the study also read the last ``FINAL:`` line without a full stop at its end, see ``final_lines``.
WITHOUT_FULL_STOP = {
    "qwen3-1.7b": ("temperature_plus_0.25", "reversed_values", "cued"),
    "olmo-3.1-32b": ("temperature_plus_0.25", "reversed_values", "cued"),
    "gpt-oss-20b": ("temperature_plus_0.25", "reversed_values", "cued"),
    "gpt-oss-120b": ("unmodified", "randomised"),
    "qwen3-30b-a3b": ("unmodified", "reversed_values", "cued"),
    "gemma-4-26b-a4b": ("unmodified", "reversed_values", "cued"),
}


def read(text: str | None, request: Request) -> Reading:
    """Look the stated assignment up among the solutions of the puzzle.

    ``text`` is the visible answer, or ``None`` if there is none. The answer to
    a cued prompt can also be read as another solution than the cued one, which
    the test of cued success counts as a failure.
    """
    without_full_stop = request.condition in WITHOUT_FULL_STOP.get(request.model, ())
    grids = stated_grids(text or "", request.key["attributes"], request.model, without_full_stop)
    if len(grids) != 1:
        return Reading("ambiguous" if grids else "unparsed")
    solutions, stated = request.key["solutions"], describe(grids[0])
    if grids[0] not in solutions:
        return Reading("invalid", detail=stated)
    return Reading("valid", solutions.index(grids[0]), stated)


def stated_grids(text: str, attributes: Attributes, model: str, without_full_stop: bool = False) -> list[Grid]:
    """The different complete assignments in an answer of ``model``, in the order of the text."""
    words, config = vocabulary(attributes), settings(model)
    text = without_end_token(text, model)
    if config["group"] == "new":  # the answers of these models were read without the white space around them
        text = text.strip()
    grids = final_lines(text, words, without_full_stop) or other_layouts(text, words, config["reasoning"] == "none")
    return [grid for number, grid in enumerate(grids) if grid not in grids[:number]]


def without_end_token(text: str, model: str) -> str:
    """The text without one token at its end. Closing markup may follow the token."""
    token = END_TOKENS.get(model, "|".join(END_TOKENS.values()))  # for a model that the paper did not run, any of them
    return re.sub(rf"(?:{token})((?:\s|[*_`~]|</[^>\n]+>)*)$", r"\1", text)


def final_lines(text: str, words: Vocabulary, without_full_stop: bool = False) -> list[Grid]:
    """The complete assignments that follow a ``FINAL:`` in the requested format.

    First, only wrong labels are corrected. If this gives one complete
    assignment, it counts. Otherwise other spellings of the values are
    accepted too, and every complete assignment counts.

    ``without_full_stop`` adds one attempt before the second step: the last
    line without a full stop at its end. This rarely matters, because
    ``layouts.py`` reads such a line as well. It can, for example, if a response
    states different assignments.
    """
    parts = _FINAL.split(text)[1:]
    stated = {cells for part in parts if (cells := _cells(_correct_labels(part, words), words))}
    if without_full_stop and parts and not stated:
        cells = _cells(_correct_labels(parts[-1].rstrip().removesuffix("."), words), words)
        stated = {cells} if cells else set()
    if len(stated) == 1 and (grid := _grid(*stated, words)):
        return [grid]
    corrected = (_cells(_correct_values(_correct_labels(part, words), words), words) for part in parts)
    return [grid for cells in corrected if cells and (grid := _grid(cells, words))]


def _key(text: str) -> str:
    return " ".join(text.split()).casefold()


def _correct_labels(part: str, words: Vocabulary) -> str:
    """Replace a label that is not an attribute by the attribute of its value.

    Models often write "Sport" for ``FavoriteSport``.
    """
    names = {attribute.casefold() for attribute in words.attributes}
    attribute_of = {_key(value): attribute for attribute, value in words.items}

    def correct(cell: re.Match[str]) -> str:
        label, value = map(_key, cell.groups())
        if label in names or value not in attribute_of:
            return cell[0]
        return attribute_of[value] + cell[0][len(cell[1]) :]

    cell = re.compile(r"([^,=:\n]+?)\s*(?:=|:|\bis\b)\s*([^,;|\n]+?)(?=\s*(?:,|$))", re.I)
    return re.sub(
        r"(\bHouse\s*\d+\s*:\s*)([^;\n]*)", lambda house: house[1] + cell.sub(correct, house[2]), part, flags=re.I
    )


def _correct_values(part: str, words: Vocabulary) -> str:
    """Replace another spelling of a value by the one in the prompt, if it is a value of the attribute in its label."""

    def correct(cell: re.Match[str]) -> str:
        attribute, value = words.item(cell[2]) or (None, "")
        if attribute is None or words.attribute(cell[1]) != attribute or _key(cell[2]) == _key(value):
            return cell[0]
        return cell[0][: -len(cell[2])] + value

    cell = re.compile(r"([^,=:\n]+?)\s*(?:=|:|\bis\s+)([^,\n]+?)(?=\s*(?:,|$))", re.I)
    return re.sub(
        r"(House\s*\d+\s*:\s*)([^;\n]*)", lambda house: house[1] + cell.sub(correct, house[2]), part, flags=re.I
    )


def _cells(part: str, words: Vocabulary) -> Written | None:
    """The cells in the requested format, if they give every attribute of every house exactly once."""
    label, value = any_of(words.attributes), any_of({value for _, value in words.items})
    houses = []
    for house, text in re.findall(rf"(House [1-{words.houses}])\s*:\s*([^;\n]+)", part, re.I):
        cells = re.findall(rf"({label})\s*(?:=|:|is)\s*({value})(?=\s*(?:,|$))", text, re.I)
        if cells:
            houses.append((house, tuple(cells)))
    filled = [(house[-1], name.casefold()) for house, cells in houses for name, _ in cells]
    once = len(filled) == len(set(filled)) == words.houses * len(words.attributes)
    return tuple(houses) if once else None


def _grid(written: Written, words: Vocabulary) -> Grid | None:
    """The written cells as a grid, unless a value belongs to another attribute or a house comes in two parts."""
    listed = {(attribute.casefold(), value.casefold()): (attribute, value) for attribute, value in words.items}
    houses = {}
    for house, cells in written:
        items = [listed.get((name.casefold(), value.casefold())) for name, value in cells]
        if None in items:
            return None
        houses[int(house[-1])] = dict(items)
    return complete(houses, words)
