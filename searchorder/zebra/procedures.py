"""Ordered searches on ZebraLogic, and the solutions that they reach first.

An *order* maps every attribute to its values. A search considers the attributes
in the order of the mapping, and the values of an attribute in the order in which
they are listed. The lists in a prompt are such an order. An instruction to
search in a certain order states another one.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from functools import lru_cache
from itertools import permutations, product

from ..hashing import stable_digest, stable_seed
from .problems import Problem, grid
from .vocabulary import Attributes, Item

Placement = tuple[Item, int]  # a value and the number of its house

# These texts are hashed to draw presentations and orders. They keep the exact wording of the original runs.
PRESENTATION_KEY = "v0.5.1|M3Z|{problem}|Z-PR|{draw}"
ORDER_NAMESPACE = "v060-ZSO"
RANDOM_ORDER_KEY = "v060-ZSOR"


def _first(problem: Problem, order: Attributes, cells: Iterable[tuple[int, str]]) -> int:
    """The solution that is reached first if the cells (house, attribute) are filled in a fixed sequence.

    A search that tries the values of every cell in the given order, and goes
    back from dead ends, finds the solution whose values come first in it.
    """
    cells = list(cells)
    return min(
        range(len(problem.solutions)),
        key=lambda i: [order[attribute].index(problem.solutions[i][house][attribute]) for house, attribute in cells],
    )


def house_by_house(problem: Problem, order: Attributes) -> int:
    """Fill the houses from left to right, and all attributes of a house before the next house."""
    return _first(problem, order, product(range(problem.houses), order))


def attribute_by_attribute(problem: Problem, order: Attributes) -> int:
    """Fill one attribute in all houses, from left to right, before the next attribute."""
    return _first(problem, order, ((house, attribute) for attribute, house in product(order, range(problem.houses))))


@lru_cache(maxsize=None)
def _excluded(problem: Problem) -> dict[Placement, set[Placement]]:
    """For every placement of a value, the placements that cannot be combined with it.

    These are the other values in the same cell, the same value in the other
    houses, and all placements that violate a clue together with this one. A
    placement that violates a clue on its own excludes itself.
    """
    items = ((attribute, value) for attribute, values in problem.attributes.items() for value in values)
    placements = list(product(items, range(1, problem.houses + 1)))
    excluded: dict[Placement, set[Placement]] = {placement: set() for placement in placements}
    for (item, house), (other, place) in product(placements, repeat=2):
        same_value, same_cell = item == other, item[0] == other[0] and house == place
        clues = (clue for clue in problem.clues if set(clue.items) == {item, other})
        if same_value != same_cell or not all(clue.holds({item: house, other: place}) for clue in clues):
            excluded[item, house].add((other, place))
    return excluded


def dynamic_mrv(problem: Problem, order: Attributes) -> int:
    """Fill the cell with the fewest candidates next (minimum remaining values).

    The candidates of a cell are the values that violate no clue together with
    the values placed so far. Ties go to the leftmost house, and within a house
    to the first attribute in the order.
    """
    excluded = _excluded(problem)

    def fill(placed: dict[Item, int], ruled_out: set[Placement]) -> Iterator[dict[Item, int]]:
        filled = {(house, attribute) for (attribute, _), house in placed.items()}
        cells = [cell for cell in product(range(1, problem.houses + 1), order) if cell not in filled]
        if not cells:
            yield placed
            return
        candidates = [
            [((attribute, value), house) for value in order[attribute] if ((attribute, value), house) not in ruled_out]
            for house, attribute in cells
        ]
        for item, house in min(candidates, key=len):
            yield from fill(placed | {item: house}, ruled_out | excluded[item, house])

    impossible = {placement for placement, others in excluded.items() if placement in others}
    return problem.solutions.index(grid(next(fill({}, impossible))))


PROCEDURES = {
    "house_by_house": house_by_house,
    "attribute_by_attribute": attribute_by_attribute,
    "dynamic_mrv": dynamic_mrv,
}


def predictions(problem: Problem, order: Attributes) -> dict[str, int]:
    """The solution that each search reaches first if a prompt lists the attributes and values in this order."""
    return {name: search(problem, order) for name, search in PROCEDURES.items()}


def shuffle(problem: Problem, rng: random.Random) -> tuple[Attributes, list[str]]:
    """The attributes, the values of each attribute, and the clues, all in random order."""
    values = {name: rng.sample(listed, len(listed)) for name, listed in problem.attributes.items()}
    names = rng.sample(list(values), len(values))
    clues = rng.sample([clue.text for clue in problem.clues], len(problem.clues))
    return {name: values[name] for name in names}, clues


def randomised_presentation(problem: Problem, draw: int) -> tuple[Attributes, list[str]]:
    """The random order in which one request shows the attributes, values and clues."""
    return shuffle(problem, random.Random(stable_seed(PRESENTATION_KEY.format(problem=problem.id, draw=draw))))


def specified_order(problem: Problem) -> Attributes:
    """The order that the prompts of a problem specify, the same in all requests.

    A house-by-house search in this order reaches another solution than one in
    the order of the unmodified prompt. Hashes determine the sequence in which
    orders are tried. For every order of the attributes, these are a basic order
    of all values and the orders that differ from it in the values of one attribute.
    """

    def ranked(candidates: Iterable, *key: object) -> list:
        return sorted(candidates, key=lambda candidate: stable_digest((*key, candidate), ORDER_NAMESPACE))

    names = list(problem.attributes)
    usual = house_by_house(problem, problem.attributes)
    values = {name: ranked(permutations(problem.attributes[name]), (problem.id, "values", name)) for name in names}
    basic = (0,) * len(names)
    changed = [
        basic[:i] + (rank,) + basic[i + 1 :] for i, name in enumerate(names) for rank in range(1, len(values[name]))
    ]
    for attributes in ranked(permutations(names), problem.id, "attributes"):
        for ranks in ranked([basic, *changed], problem.id, attributes):
            order = {name: values[name][ranks[names.index(name)]] for name in attributes}
            if house_by_house(problem, order) != usual:
                return order
    raise ValueError(f"all orders lead to the same solution of {problem.id}")


def random_order(problem: Problem, draw: int) -> Attributes:
    """The order that one request instructs, with the attributes and the values of each attribute shuffled."""
    rng = random.Random(int(stable_digest((problem.id, RANDOM_ORDER_KEY, draw), ORDER_NAMESPACE), 16))
    names = list(problem.attributes)
    rng.shuffle(names)
    values = {name: list(listed) for name, listed in problem.attributes.items()}
    for listed in values.values():
        rng.shuffle(listed)
    return {name: values[name] for name in names}
