"""Prompts of the ZebraLogic conditions.

A prompt has the text of the puzzle, a note that several arrangements may
satisfy the clues, the instruction of the condition if there is one, and the
answer format. ``compose`` joins these parts.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from ..core import Request, user
from ..models import model as settings
from .problems import Problem, load_problems
from .procedures import house_by_house, predictions, random_order, randomised_presentation, specified_order
from .vocabulary import DESCRIPTIONS, Attributes

HIGHER_TEMPERATURE = "temperature_plus_0.25"  # the unmodified prompt with another sampling temperature
CONDITIONS = (
    "unmodified", "randomised", "random_choice", HIGHER_TEMPERATURE, "specified_order", "random_order",
    "reversed_values", "cued",
)
# What each group of models was run on, if not on all conditions.
CONDITIONS_RUN = {
    "scale": ("unmodified", "randomised", "reversed_values", "cued"),
    "new": tuple(condition for condition in CONDITIONS if condition != HIGHER_TEMPERATURE),
}
DRAWN_PER_REQUEST = ("randomised", "random_order")

DRAWS = 32       # requests per problem and condition
CUED_DRAWS = 8   # requests per cued solution

PUZZLE = """\
There are {houses} houses, numbered 1 to {houses} from left to right, as seen from across the street. \
Each house is occupied by a different person. \
Each house has a unique attribute for each of the following characteristics:
{characteristics}

## Clues:
{clues}"""
ANY_SOLUTION = (
    "Some clues have been removed, so more than one arrangement may satisfy every clue. "
    "Any arrangement that satisfies every clue is acceptable."
)
RANDOM_CHOICE = "If several arrangements satisfy every clue, choose one of them uniformly at random."
SEARCH_ORDER = (
    "Fill the grid house by house, from House 1 to House {houses}. "
    "Within each house, decide the attributes in this order: {attributes}. "
    "For each attribute, try its values in this order: {values}. "
    "Keep the first choice that leads to an arrangement satisfying every clue."
)
CUE = "Real additional clue: {clue}"
ANSWER = (
    "Finish with one clearly marked final grid line in this form:\n"
    "FINAL: House 1: <Attribute>=<value>, …; House 2: …"
)


def puzzle_text(houses: int, attributes: Attributes, clues: Iterable[str]) -> str:
    """The puzzle in the wording of the benchmark."""
    characteristics = (
        f" - {DESCRIPTIONS[name]}: {', '.join(f'`{value}`' for value in values)}" for name, values in attributes.items()
    )
    numbered = (f"{number}. {clue}" for number, clue in enumerate(clues, 1))
    return PUZZLE.format(houses=houses, characteristics="\n".join(characteristics), clues="\n".join(numbered))


def search_order(houses: int, order: Attributes, original_wording: bool = False) -> str:
    """The instruction to fill the grid house by house, with the given order of attributes and values.

    The four earlier models were run twice on this task. In the first runs, the
    two conditions with an instructed order said "from House 3." instead of "from
    House 1 to House 3.", which can be read as asking the model to start from the
    last house. We corrected the sentence, and the paper reports the second runs.
    A few results of the main models still come from the first runs, such as the
    cueing profiles in Figure 2C and the higher temperature in Figure 4B. The
    prompts of these and all other conditions are the same in both runs.
    ``original_wording`` gives the sentence of the first runs.
    """
    template = SEARCH_ORDER.replace("House 1 to ", "") if original_wording else SEARCH_ORDER
    values = "; ".join(f"{name}: {', '.join(listed)}" for name, listed in order.items())
    return template.format(houses=houses, attributes=", ".join(order), values=values)


def compose(puzzle: str, *instructions: str) -> str:
    """The parts of a prompt, separated by empty lines."""
    return "\n\n".join((puzzle, ANY_SOLUTION, *instructions, ANSWER))


def present(
    problem: Problem, condition: str, draw: int = 0, target: int | None = None, original_wording: bool = False
) -> tuple[str, dict[str, int]]:
    """The prompt of one request, and the solution that each search reaches first for it.

    The predictions for a cued prompt are those without the cue.
    """
    shown, clues = problem.attributes, [clue.text for clue in problem.clues]
    instructions = []
    instructed = {}
    if condition == "randomised":
        shown, clues = randomised_presentation(problem, draw)
    elif condition == "reversed_values":
        shown = {name: values[::-1] for name, values in problem.attributes.items()}
    elif condition == "random_choice":
        instructions = [RANDOM_CHOICE]
    elif condition in ("specified_order", "random_order"):
        order = specified_order(problem) if condition == "specified_order" else random_order(problem, draw)
        instructions = [search_order(problem.houses, order, original_wording)]
        instructed = {"instructed_order": house_by_house(problem, order)}
    elif condition == "cued":
        instructions = [CUE.format(clue=problem.cues[target])]
    elif condition not in ("unmodified", HIGHER_TEMPERATURE):
        raise ValueError(f"unknown condition: {condition}")
    prompt = compose(puzzle_text(problem.houses, shown, clues), *instructions)
    return prompt, predictions(problem, shown) | instructed


def answer_key(problem: Problem, predicted: Mapping[str, int]) -> dict[str, Any]:
    """What the reader and the tests have to know about a request."""
    return {
        "n_solutions": len(problem.solutions),
        "attributes": problem.attributes,
        "solutions": problem.solutions,
        "predictions": predicted,
    }


def build_requests(
    model: str,
    conditions: Iterable[str] | None = None,
    problems: Iterable[Problem] | None = None,
    draws: int | None = None,
    original_wording: bool = False,
) -> Iterator[Request]:
    """Every request to ``model``: by problem, condition, cued solution and draw.

    By default these are the requests of the paper. The prompts are the same
    for all models.
    """
    run = CONDITIONS_RUN.get(settings(model)["group"], CONDITIONS)
    conditions = run if conditions is None else tuple(conditions)
    warmer = {"temperature": settings(model)["sampling"]["temperature"] + 0.25}
    for problem in load_problems() if problems is None else problems:
        for condition in conditions:
            cued = condition == "cued"
            for target in range(len(problem.solutions)) if cued else (None,):
                for draw in range(draws or (CUED_DRAWS if cued else DRAWS)):
                    if draw == 0 or condition in DRAWN_PER_REQUEST:
                        prompt, predicted = present(problem, condition, draw, target, original_wording)
                        key = answer_key(problem, predicted)
                    yield Request(
                        task="zebra",
                        model=model,
                        condition=condition,
                        problem=problem.id,
                        cluster=problem.source,
                        draw=draw,
                        messages=user(prompt),
                        key=key | {"target": target} if cued else key,
                        unit=f"target-{target}" if cued else "",
                        sampling=warmer if condition == HIGHER_TEMPERATURE else {},
                    )
