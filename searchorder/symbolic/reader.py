"""Reads the final assignment from a response.

A response usually ends with the requested line ("FINAL: E1=V3, ..."), but the
reader also accepts sentences ("E1 is in V3"), Markdown and tables. It looks for
complete assignments, in which the five entities take five different values:
first after every FINAL marker, and otherwise in the last part of the response.
A response that states two different assignments is ambiguous, unless it says
that it corrects the earlier one.

Responses with words as value labels or with renamed entities are read by a
second, simpler reader, because the experiments that introduced them did so.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from ..core import Reading, Request
from ..models import model as settings
from ..models import visible_answer
from .problems import ENTITIES, N, VALUES

_LINE_START = r"(?:^|\n)\s*(?:[#>*✅\-]\s*)*"
_FINAL = re.compile(_LINE_START + r"(?:\*{1,3}\s*)?FINAL(?:\s+ANSWER)?(?:\*{1,3}\s*)?\s*:\s*", re.I | re.M)
_HEADING = re.compile(
    _LINE_START + r"(?:the\s+)?(?:final\s+assignment|final\s+answer|complete\s+assignment)\s*:?[ \t]*", re.I | re.M
)
_ENTITY_FIRST = re.compile(r"(?P<entity>E\d+)\s*(?:=|is\s+in|is\s+assigned\s+to|occupies|in)\s*(?P<value>V\d+)", re.I)
_VALUE_FIRST = re.compile(r"(?P<value>V\d+)\s*(?:=|contains|has|is)\s*(?P<entity>E\d+)", re.I)
_CONSEQUENCE = (
    r"(?:^|[;,\n|])\s*(?:consequence|result|answer)(?:\s+to\s+the\s+(?:question|query))?\s*(?:is\s+|[:=])\s*(V\d+)"
)
_QUERY_ANSWER = r"\b{question}\s+(?:has\s+(?:the\s+)?value\s+|is\s+assigned\s+to\s+|equals?\s+)(V\d+)"
_HYPOTHETICAL = re.compile(
    r"\b(?:could|possibly|suppose|assuming|maybe|alternative|hypothetical|candidate)\b", re.I
)
_CORRECTION = re.compile(
    r"(?:earlier|previous|prior)\s+(?:answer|assignment|candidate)\s+(?:was|is)\s+"
    r"(?:wrong|incorrect|rejected|discarded)|(?:corrected|revised|updated)\s+answer", re.I,
)
# The reader was given the whole output of these models and cuts off the reasoning itself.
READS_WHOLE_OUTPUT = ("olmo-3.1-32b", "olmo-3-7b-think-sft", "olmo-3-7b-think-dpo", "olmo-3-7b-think-rlvr")
# In most experiments, the token that ends a response stayed attached to its text. It was
# removed for the two newer models, and for the main models under these conditions.
_WITHOUT_END_TOKEN = ("randomised_renamed", "word_labels", "word_labels_reversed")
_END_TOKEN = {
    "qwen3-1.7b": r"<\|im_end\|>", "olmo-3.1-32b": r"<\|endoftext\|>", "gpt-oss-20b": r"<\|return\|>",
    "qwen3-30b-a3b": r"<\|im_end\|>|<\|endoftext\|>", "gemma-4-26b-a4b": r"<turn\|>|<eos>",
}
_ANY_END_TOKEN = "|".join(_END_TOKEN.values())  # for conditions that the paper did not run on a model


class Pair(NamedTuple):
    """A statement that an entity has a value, and where it stands in the text."""

    start: int
    end: int
    entity: str
    value: str


class Answer(NamedTuple):
    """A complete assignment: the values of E1 to E5."""

    values: tuple[str, ...]
    consequence: str | None = None
    start: int = 0
    end: int = 0


def _without_markdown(text: str) -> tuple[str, list[int]]:
    """The text without emphasis and code marks, and the old position of each character."""
    kept = [position for position, character in enumerate(text) if character not in "*_`"]
    return "".join(text[position] for position in kept), kept


def _pairs(text: str) -> list[Pair]:
    clean, where = _without_markdown(text)
    found = [
        (match.start(), match.end(), match["entity"].upper(), match["value"].upper())
        for pattern in (_ENTITY_FIRST, _VALUE_FIRST) for match in pattern.finditer(clean)
    ]
    end = 0
    for line in clean.splitlines(keepends=True):  # rows of a table
        start, end = end, end + len(line)
        cells = [cell.strip(" *`_").upper() for cell in line.strip().strip("|").split("|")]
        entities, values = ([cell for cell in cells if cell in names] for names in (ENTITIES, VALUES))
        if "|" in line and len(entities) == len(values) == 1:
            found.append((start, end, entities[0], values[0]))
    return sorted(
        (Pair(where[start], where[end - 1] + 1, e, v) for start, end, e, v in found if e in ENTITIES and v in VALUES),
        key=lambda pair: (pair.start, pair.end),
    )


def _consequences(text: str, question: str) -> list[tuple[int, str]]:
    """Stated answers to the question, with their positions."""
    clean, where = _without_markdown(text)
    patterns = _CONSEQUENCE, _QUERY_ANSWER.format(question=question)
    matches = [match for pattern in patterns for match in re.finditer(pattern, clean, re.I)]
    return [(where[match.start()], match[1].upper()) for match in matches if match[1].upper() in VALUES]


def _answers(text: str, start: int, stop: int, question: str) -> list[Answer]:
    """The complete assignments in one part of the text.

    Successive lines with assignments form a block. A block ends after more than
    one character of other text, or once it covers all entities. If it states
    several values for an entity, the last one counts.
    """
    part = text[start:stop]
    pairs = _pairs(part)
    blocks: list[tuple[int, int, dict[str, Pair]]] = []
    line_end = 0
    for line in part.splitlines(keepends=True):
        line_start, line_end = line_end, line_end + len(line)
        stated = {pair.entity: pair for pair in pairs if line_start <= pair.start < line_end}
        if not stated:
            continue
        if blocks and line_start - blocks[-1][1] <= 1 and len(blocks[-1][2]) < N:
            block_start, _, earlier = blocks.pop()
            blocks.append((block_start, line_end, earlier | stated))
        else:
            blocks.append((line_start, line_end, stated))
    answers = []
    for block_start, block_end, stated in blocks:
        distinct = len({pair.value for pair in stated.values()})
        if len(stated) < N or distinct < N or _HYPOTHETICAL.search(part[block_start:block_end]):
            continue
        first, last = min(pair.start for pair in stated.values()), max(pair.end for pair in stated.values())
        nearby = [value for at, value in _consequences(part, question) if first - 120 <= at <= block_end + 160]
        answers.append(Answer(
            values=tuple(stated[entity].value for entity in ENTITIES),
            consequence=nearby[-1] if nearby else None,
            start=start + first,
            end=start + last,
        ))
    return answers


def _numbered_answers(text: str, question: str) -> list[Answer]:
    """The final answers in the original notation, E1 to E5 and V1 to V5."""
    markers = list(_FINAL.finditer(text)) or list(_HEADING.finditer(text))
    stops = [marker.start() for marker in markers[1:]] + [len(text)]
    answers = [
        answer for marker, stop in zip(markers, stops) for answer in _answers(text, marker.end(), stop, question)
    ] or _answers(text, max(0, len(text) - 2400), len(text), question)
    if len({answer.values for answer in answers}) > 1:
        last = max(answers, key=lambda answer: answer.end)
        corrected = _CORRECTION.search(text[max(0, last.start - 600) : last.start])
        return [last] if corrected else answers
    return [answer for answer in answers if answer.consequence] or answers


def _labelled_answers(text: str, values: Sequence[str]) -> list[Answer]:
    """The final answers with any value labels."""
    pair = re.compile(
        rf"(E[1-5])\s*(?:=|:|\bis\s+(?:in|assigned\s+to|equal\s+to)?)\s*({'|'.join(map(re.escape, values))})"
        r"(?=\s*(?:[,;|\n]|$))", re.I,
    )
    spelling = {value.casefold(): value for value in values}
    answers = []
    for part in _FINAL.split(text)[1:] or [text]:
        stated = {(match[1].upper(), spelling[match[2].casefold()]) for match in pair.finditer(part)}
        if len(stated) == len(dict(stated)) == len({value for _, value in stated}) == N:
            answers.append(Answer(tuple(value for _, value in sorted(stated))))
    return answers


def read(text: str | None, request: Request) -> Reading:
    """Look the stated assignment up among the solutions as the prompt shows them.

    ``text`` is the visible answer, or ``None`` if there is none. For the models
    in ``READS_WHOLE_OUTPUT`` it also has the reasoning. A cued response must
    also agree with itself: its consequence, if stated, is the value of the
    queried entity.
    """
    key, text = request.key, text or ""
    if settings(request.model)["group"] == "new" or request.condition in _WITHOUT_END_TOKEN:
        text = re.sub(rf"(?:{_END_TOKEN.get(request.model, _ANY_END_TOKEN)})\s*$", "", text).rstrip()
    if key["entities_renamed"] or tuple(key["values"]) != VALUES:
        answers = _labelled_answers(text, key["values"])
    else:  # no answer counts if the text ends in an open reasoning section
        answers = _numbered_answers(visible_answer(text) or "", key["question"])
    if not answers:
        return Reading("unparsed")
    if len({answer.values for answer in answers}) > 1:
        return Reading("ambiguous")
    answer = answers[-1]
    detail = ", ".join(map("=".join, zip(ENTITIES, answer.values)))
    solutions = [tuple(solution) for solution in key["solutions"]]
    if "target" in key and answer.consequence:
        if answer.consequence != answer.values[ENTITIES.index(key["question"])]:
            return Reading("invalid", detail=f"{detail}; consequence={answer.consequence}")
    if answer.values not in solutions:
        return Reading("invalid", detail=detail)
    return Reading("valid", solutions.index(answer.values), detail)
