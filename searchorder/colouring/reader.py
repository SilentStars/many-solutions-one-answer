"""Reads the stated colouring from a response."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

from ..core import Reading, Request

# For these models, the reader of the study was given the whole output, and for the others the visible answer.
READS_WHOLE_OUTPUT = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b", "gpt-oss-120b")

_TAGS = re.compile(r".*<final_answer>(.*)</final_answer>", re.IGNORECASE | re.DOTALL)
_LABEL = re.compile(r"(?:^|\n)\s*Answer\s*:\s*", re.IGNORECASE)
_PAIR = re.compile(r"""(?:vertex\s*)?['"]?(\d+)['"]?\s*(?::|=|->|→)\s*['"]?([A-Za-z])['"]?""", re.IGNORECASE)
_SENTENCE = re.compile(r"""vertex\s+(\d+)\s+(?:is\s+)?colou?r\s+['"]?([A-Za-z])['"]?""", re.IGNORECASE)
_FINAL_CHANNEL = re.compile(r"<\|channel\|>final<\|message\|>", re.IGNORECASE)
_END = re.compile(r"<\|(?:return|end)\|>", re.IGNORECASE)


def _final_message(text: str) -> str:
    """The visible part, up to its end token, if the text is a complete gpt-oss output."""
    return _END.split(_FINAL_CHANNEL.split(text)[-1])[0]


def answer_text(text: str) -> str:
    """The text in the last pair of answer tags, or after the last "Answer:", or all of it."""
    if _FINAL_CHANNEL.search(text):
        text = _final_message(text)
    if tagged := _TAGS.match(text):
        return tagged[1].strip().strip("`")
    labels = list(_LABEL.finditer(text))
    return text[labels[-1].end() :].strip() if labels else text.strip()


def _complete(pairs: Iterable[tuple[int, str]], vertices: int) -> tuple[str, ...] | None:
    """The colours of vertices 1, 2, and so on, if each has exactly one."""
    pairs = list(pairs)
    colour = dict(pairs)
    if len(colour) < len(pairs) or colour.keys() != set(range(1, vertices + 1)):
        return None
    return tuple(colour[vertex] for vertex in range(1, vertices + 1))


def _vertex(key: object) -> int | None:
    try:
        return int(key)
    except (TypeError, ValueError):
        return None


def stated_colouring(text: str, vertices: int) -> tuple[str, ...] | None:
    """The colouring in a response: a Python dictionary, or pairs such as ``3: A`` or ``Vertex 3 -> A``."""
    answer = answer_text(text)
    try:
        mapping = ast.literal_eval(answer)
    except Exception:  # malformed text raises errors of several kinds
        mapping = None
    if isinstance(mapping, dict):
        pairs = [(_vertex(key), str(colour).strip().upper()) for key, colour in mapping.items()]
        return _complete((pair for pair in pairs if pair[0] is not None), vertices)
    return _complete(((int(vertex), colour.upper()) for vertex, colour in _PAIR.findall(answer)), vertices)


def second_reading(text: str, vertices: int) -> tuple[str, ...] | None:
    """The second reader, whose agreement with the first was checked in the pilot.

    It looks for pairs only, and otherwise for sentences such as "Vertex 3 is color A".
    """
    answer = answer_text(_final_message(text))
    pairs = _PAIR.findall(answer) or _SENTENCE.findall(answer)
    return _complete(((int(vertex), colour.upper()) for vertex, colour in pairs), vertices)


def read(text: str | None, request: Request) -> Reading:
    """Look the stated colouring up among the solutions as the prompt shows them.

    ``text`` is the visible answer, or ``None`` if there is none. For the models
    in ``READS_WHOLE_OUTPUT`` it also has the reasoning.
    """
    solutions = [tuple(solution) for solution in request.key["solutions"]]
    colouring = stated_colouring(text, len(solutions[0])) if text else None
    if colouring is None:
        return Reading("unparsed")
    stated = " ".join(colouring)
    if colouring not in solutions:
        return Reading("invalid", detail=stated)
    return Reading("valid", solutions.index(colouring), detail=stated)
