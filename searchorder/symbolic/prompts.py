"""Prompts of the Symbolic task for every condition of the paper.

A prompt has three parts: the facts, the lines that set the task, and the answer
format. ``facts``, ``question`` and ``compose`` build them, so that a new
condition only has to replace one part.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Sequence
from itertools import permutations
from typing import Any

from ..core import Request, user
from ..hashing import stable_digest, stable_seed
from ..models import model as settings
from .problems import AS_GENERATED, ENTITIES, IDENTITY, N, VALUES, Pair, Presentation, Problem, load_problems
from .procedures import PROCEDURES, Order, follow, predictions, random_orders, specified_orders

NO_CUE = "No additional fact is supplied."
ANY_SOLUTION = "Any complete world satisfying the original facts is acceptable."
RANDOM_CHOICE = "If several complete worlds satisfy the facts, choose one of them uniformly at random."
# This replaces the question. The form of the final answer still asks for a consequence, which the reader ignores.
ENUMERATE = (
    "Enumerate every complete world satisfying the original facts, one complete world per line.",
    "Then choose one admissible world uniformly at random and give it as the single FINAL answer.",
)
MAY_EXPLAIN = (
    "You may explain your reasoning before answering. Finish with one clearly marked final answer in this form:"
)
FINAL_LINE = (
    "FINAL: E1=<value>, E2=<value>, E3=<value>, E4=<value>, E5=<value>; consequence=<value>\n"
    "Give the complete assignment and the answer to the question. Do not give multiple alternative final answers."
)
ANSWER = f"{MAY_EXPLAIN}\n{FINAL_LINE}"

PRESENTATIONS = ("unmodified", "relabelled", "reversed_listing", "relabelled_reversed")
SPECIFIED_ORDERS = ("specified_order", "specified_entity_order", "specified_value_order")
# Words replace the value labels. The prompt declares them in one order or its
# reverse and lists each entity's excluded values in one order or its reverse.
WORD_LABELS = {
    "word_labels": (False, False),
    "word_labels_reversed": (True, True),
    "word_labels_list_reversed": (True, False),
    "word_labels_facts_reversed": (False, True),
}
HIGHER_TEMPERATURE = {"temperature_plus_0.25": 0.25, "temperature_plus_0.5": 0.5}
CONDITIONS = (
    *PRESENTATIONS, "randomised", "randomised_renamed", "random_choice", *HIGHER_TEMPERATURE, "enumerate_then_choose",
    *SPECIFIED_ORDERS, "random_order", *WORD_LABELS, "cued", "heldout",
)
DRAWN_PER_REQUEST = ("randomised", "randomised_renamed", "random_order")

# What each group of models was run on.
CONDITIONS_RUN = {
    "main": CONDITIONS,
    "scale": ("unmodified", "relabelled", "randomised", "cued", "heldout"),
    "new": (
        "unmodified", "relabelled", "randomised", "random_choice", "specified_order", "random_order", "cued", "heldout",
    ),
    "stages": ("unmodified", "relabelled", "cued"),
}
DRAWS = 32
CUED_DRAWS = {"main": 8, "scale": 8, "new": 8, "stages": 4}  # for each solution
# The highest temperature was cut short for two models: 24 requests on the first
# problems of each size.
CUT_SHORT = {"olmo-3.1-32b": {2: 21, 4: 20, 6: 20}, "gpt-oss-20b": {2: 15, 4: 15, 6: 15}}

# Strings that are hashed to draw presentations. Each of the three main models
# has its own randomised presentations; the other models see those of the first.
RANDOMISED_KEY = "v0.5.0|{model}|M3|{problem}|{kind}|{draw}|first"
RANDOMISED_MODELS = {"olmo-3.1-32b": "OLMO-32B", "gpt-oss-20b": "OSS-20B"}
RANDOMISED_DEFAULT = "Q17-ON"
RANDOMISED_KINDS = {"randomised": "PR", "randomised_renamed": "PR-N"}
WORDS = ("apple", "fig", "lime", "pear", "plum")
WORDS_KEY, WORDS_NAMESPACE = "WRD-d", "v0.5.0"


def facts(problem: Problem, shown: Presentation = AS_GENERATED) -> list[str]:
    """The entities and values, and then one line for every excluded value."""
    lines = [f"Each of {', '.join(ENTITIES)} occupies a different value from {', '.join(shown.labels)}."]
    for entity in shown.listing:
        excluded = (value for value in range(N) if (entity, value) in problem.excluded)
        for value in sorted(excluded, key=shown.value_names.__getitem__, reverse=shown.reverse_facts):
            lines.append(f"{shown.entity(entity)} is not in {shown.value(value)}.")
    return lines


def question(problem: Problem, shown: Presentation = AS_GENERATED) -> list[str]:
    return [f"Question: What value does {shown.entity(problem.question)} have?", "Reconstruct the complete world."]


def compose(facts: Iterable[str], task: Iterable[str], answer: str = ANSWER) -> str:
    """The parts of a prompt, separated by empty lines."""
    return "\n".join([*facts, "", *task, "", answer])


def cue_line(cue: Iterable[Pair]) -> str:
    """The line that replaces ``NO_CUE`` and ``ANY_SOLUTION`` in a cued prompt."""
    return "Real additional fact: " + " ".join(f"{ENTITIES[entity]} is in {VALUES[value]}." for entity, value in cue)


def order_lines(entities: Order | None, values: Order | None) -> list[str]:
    """The instruction to search in the given orders."""
    lines = []
    if entities:
        names = ", ".join(ENTITIES[entity] for entity in entities)
        lines.append(f"Solve the problem by considering the entities in this order: {names}.")
    if values:
        names = ", ".join(VALUES[value] for value in values)
        lines.append(f"For each entity, try its possible values in this order: {names}.")
    return [*lines, "Keep the first choice that leads to a complete world, and give that world."]


def randomised_presentation(problem: Problem, condition: str, model: str, draw: int) -> Presentation:
    """Random value labels and a random listing order, and for ``randomised_renamed`` also random entity names."""
    key = RANDOMISED_KEY.format(
        model=RANDOMISED_MODELS.get(model, RANDOMISED_DEFAULT),
        problem=problem.hashed_name,
        kind=RANDOMISED_KINDS[condition],
        draw=draw,
    )
    generator = random.Random(stable_seed(key))
    value_names, listing = (tuple(generator.sample(range(N), N)) for _ in range(2))
    entity_names = tuple(generator.sample(range(N), N)) if condition == "randomised_renamed" else IDENTITY
    return Presentation(value_names, listing, entity_names)


def word_presentation(problem: Problem, condition: str) -> Presentation:
    """Words as value labels, in an order that is neither alphabetical nor its reverse."""
    words = min(
        (order for order in permutations(WORDS) if order not in (WORDS, WORDS[::-1])),
        key=lambda order: stable_digest((problem.hashed_name, WORDS_KEY, order), WORDS_NAMESPACE),
    )
    list_reversed, facts_reversed = WORD_LABELS[condition]
    return Presentation(
        value_names=IDENTITY[::-1] if list_reversed else IDENTITY,
        labels=words[::-1] if list_reversed else words,
        reverse_facts=list_reversed != facts_reversed,
    )


def present(problem: Problem, condition: str, model: str, unit: str = "", draw: int = 0) -> tuple[str, dict[str, Any]]:
    """The prompt of one request, and the key that a reader needs to score the response.

    ``unit`` names the presentation of a held-out problem or the solution of a cued prompt.
    """
    shown, instructions, extra = AS_GENERATED, [NO_CUE, ANY_SOLUTION], {}
    predicted = {}
    if condition in PRESENTATIONS:
        shown = problem.presentations[condition]
    elif condition == "heldout":
        shown = problem.presentations[unit]
    elif condition in RANDOMISED_KINDS:
        shown = randomised_presentation(problem, condition, model, draw)
    elif condition in WORD_LABELS:
        shown = word_presentation(problem, condition)
    elif condition == "random_choice":
        instructions.append(RANDOM_CHOICE)
    elif condition in SPECIFIED_ORDERS:
        entities, values, first = specified_orders(problem)[condition]
        instructions += order_lines(entities, values)
        predicted = {"instructed_order": first}
    elif condition == "random_order":
        entities, values = random_orders(problem.hashed_name, draw)
        instructions += order_lines(entities, values)
        predicted = {"instructed_order": follow(problem, entities, values)}
    elif condition == "cued":
        target = int(unit.removeprefix("target-"))
        instructions = [cue_line(problem.cues[target])]
        extra = {"target": target}
        predicted = dict.fromkeys(PROCEDURES, target)  # the cue leaves every search only this solution
    elif condition not in ("enumerate_then_choose", *HIGHER_TEMPERATURE):
        raise ValueError(f"unknown condition: {condition}")
    task = ENUMERATE if condition == "enumerate_then_choose" else [*instructions, *question(problem, shown)]
    key = {
        "n_solutions": problem.n_solutions,
        "structural_class": problem.structural_class,
        "solutions": [shown.assignment(solution) for solution in problem.solutions],  # the values of E1 to E5
        "values": shown.labels,
        "entities_renamed": shown.entity_names != IDENTITY,
        "question": shown.entity(problem.question),
        "predictions": predictions(problem, shown) | predicted,
        **extra,
    }
    return compose(facts(problem, shown), task), key


def draws_run(model: str, condition: str) -> int:
    """Requests for each problem (and, if cued, for each solution) in the paper."""
    if model == "qwen3-1.7b":  # its rank profiles and mixture use more requests
        more = {"cued": 16, **dict.fromkeys(PRESENTATIONS, 48)}
        if condition in more:
            return more[condition]
    if condition == "cued":
        return CUED_DRAWS[settings(model)["group"]]
    if condition == "temperature_plus_0.5" and model in CUT_SHORT:
        return 24
    return DRAWS


def _applies(problem: Problem, condition: str) -> bool:
    """Whether a condition exists for a problem."""
    if condition == "heldout" or problem.split == "heldout":
        return condition == problem.split
    if condition in SPECIFIED_ORDERS or condition in WORD_LABELS:
        return problem.n_solutions > 2 and (condition != "specified_order" or condition in specified_orders(problem))
    return True


def _units(problem: Problem, condition: str) -> Sequence[str]:
    if condition == "heldout":
        return tuple(problem.presentations)
    if condition == "cued":
        return [f"target-{index}" for index in range(problem.n_solutions)]
    return ("",)


def build_requests(
    model: str,
    conditions: Iterable[str] | None = None,
    problems: Iterable[Problem] | None = None,
    draws: int | None = None,
) -> Iterator[Request]:
    """Every request to ``model``: by condition, problem, presentation or cued solution, and draw.

    By default these are the requests of the paper.
    """
    conditions = CONDITIONS_RUN[settings(model)["group"]] if conditions is None else tuple(conditions)
    given = problems is not None
    problems = list(problems) if given else [*load_problems(), *load_problems("heldout")]
    for condition in conditions:
        sampling = {}
        if condition in HIGHER_TEMPERATURE:
            sampling["temperature"] = settings(model)["sampling"]["temperature"] + HIGHER_TEMPERATURE[condition]
        covered = CUT_SHORT.get(model) if condition == "temperature_plus_0.5" and not given else None
        for problem in problems:
            if not _applies(problem, condition):
                continue
            if covered and int(problem.id.rpartition("-")[2]) >= covered[problem.n_solutions]:
                continue
            for unit in _units(problem, condition):
                for draw in range(draws or draws_run(model, condition)):
                    if draw == 0 or condition in DRAWN_PER_REQUEST:
                        prompt, key = present(problem, condition, model, unit, draw)
                    yield Request(
                        task="symbolic",
                        model=model,
                        condition=condition,
                        problem=problem.id,
                        cluster=problem.cluster,
                        draw=draw,
                        messages=user(prompt),
                        key=key,
                        unit=unit,
                        sampling=sampling,
                    )
