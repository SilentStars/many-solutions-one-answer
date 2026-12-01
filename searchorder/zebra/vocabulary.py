"""How the attributes and values of the ZebraLogic puzzles are written.

``data/zebra/vocabulary.jsonl`` lists the values of all attributes. Each value
has the noun phrase that a cue uses for the person who has it, and the
spellings that count as this value in a clue or in an answer, such as "danish"
for ``dane``. The spellings include singular and plural forms that were built
by rule, so a few of them are not words. None of the 48 problems has a spelling
with two meanings, but some other puzzles of the benchmark do.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core import read_jsonl

DATA = Path(__file__).resolve().parents[2] / "data" / "zebra" / "vocabulary.jsonl"

Item = tuple[str, str]                    # an attribute and one of its values, such as ("Nationality", "dane")
Attributes = Mapping[str, Sequence[str]]  # the values of every attribute, in the order in which they are listed

# The words that introduce the values of an attribute in the text of a puzzle.
DESCRIPTIONS = {
    "Animal": "The people keep unique animals",
    "Birthday": "Each person has a unique birthday month",
    "BookGenre": "People have unique favorite book genres",
    "CarModel": "People own unique car models",
    "Children": "Each mother is accompanied by their child",
    "Cigar": "Everyone has a unique favorite cigar",
    "Color": "Each person has a favorite color",
    "Drink": "Each person has a unique favorite drink",
    "Education": "Each person has a unique level of education",
    "FavoriteSport": "People have unique favorite sports",
    "Flower": "They all have a unique favorite flower",
    "Food": "Everyone has something unique for lunch",
    "HairColor": "People have unique hair colors",
    "Height": "People have unique heights",
    "Hobby": "Each person has a unique hobby",
    "HouseStyle": "Each person lives in a unique style of house",
    "Mother": "The mothers' names in different houses are unique",
    "MusicGenre": "People have unique favorite music genres",
    "Name": "Each person has a unique name",
    "Nationality": "The people are of nationalities",
    "Occupation": "Each person has an occupation",
    "Pet": "Each person has a unique type of pet",
    "PhoneModel": "People use unique phone models",
    "Smoothie": "Everyone has a favorite smoothie",
    "Vacation": "Each person prefers a unique type of vacation",
}


def fold(text: str) -> str:
    """A spelling without markup, surrounding punctuation, case, hyphens and underscores."""
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"^(?:[*_~`]|<[^>]+>)+", "", text)
    text = re.sub(r"(?<![*_~`])(?:[*_~`]|</?[^>]+>)+$", "", text)
    text = text.strip(" \t\r\n`'\".,;:!?()[]{}<>*_~").casefold()
    return " ".join(re.sub(r"[-_\u2010-\u2015\u2212]+", "", text).split())


def any_of(words: Iterable[str]) -> str:
    """A regular expression for any of the words. It prefers longer words over their beginnings."""
    return "|".join(re.escape(word) for word in sorted(words, key=lambda word: (-len(word), word)))


@lru_cache(maxsize=None)
def table() -> dict[Item, dict[str, Any]]:
    return {(row["attribute"], row["value"]): row for row in read_jsonl(DATA)}


class Vocabulary:
    """The accepted spellings of the attributes and values of one puzzle."""

    def __init__(self, attributes: Attributes) -> None:
        self.attributes = tuple(attributes)
        self.houses = len(next(iter(attributes.values())))  # every attribute has one value per house
        self.items = tuple((attribute, value) for attribute, values in attributes.items() for value in values)
        self.spellings = tuple((spelling, item) for item in self.items for spelling in table()[item]["spellings"])
        self._attribute = {fold(attribute): attribute for attribute in attributes}
        self._items: dict[str, set[Item]] = defaultdict(set)
        for spelling, item in self.spellings:
            self._items[fold(spelling)].add(item)
        literals = {spelling for spelling, _ in self.spellings} | set(self._items)
        self._patterns = [
            re.compile(rf"(?<!\w){re.escape(literal)}(?!\w)", re.IGNORECASE)
            for literal in sorted(literals, key=lambda literal: (-len(literal), literal))
        ]

    def attribute(self, label: str) -> str | None:
        return self._attribute.get(fold(label))

    def item(self, text: str) -> Item | None:
        """The item that a text stands for, if there is exactly one. "red" can be a colour or a hair colour."""
        items = self._items.get(fold(text), set())
        return next(iter(items)) if len(items) == 1 else None

    def mentions(self, text: str, skip: Sequence[tuple[int, int]] = ()) -> list[tuple[int, int, Item]]:
        """The values in a text with their positions, except in the stretches to ``skip``.

        A longer spelling takes precedence over shorter ones that overlap with it.
        """
        found: list[tuple[int, int, Item]] = []
        for pattern in self._patterns:
            for match in pattern.finditer(text):
                (start, end), item = match.span(), self.item(match[0])
                if item and not any(start < e and s < end for s, e, *_ in (*skip, *found)):
                    found.append((start, end, item))
        return sorted(found)


@lru_cache(maxsize=None)
def _vocabulary(attributes: tuple[tuple[str, tuple[str, ...]], ...]) -> Vocabulary:
    return Vocabulary(dict(attributes))


def vocabulary(attributes: Attributes) -> Vocabulary:
    """The vocabulary of a puzzle, built once per set of attributes and values."""
    return _vocabulary(tuple((attribute, tuple(values)) for attribute, values in attributes.items()))
