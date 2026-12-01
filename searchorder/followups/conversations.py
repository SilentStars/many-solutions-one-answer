"""Designs in which the model sees its own earlier answers.

* ``another_solution``: after its answer to the unmodified prompt, the model is asked for a different solution, up to
  three times. There are eight conversations for each problem of both tasks.
* ``history_default`` and ``history_other`` (OLMo on Symbolic): after an earlier answer, the model gets a second
  question about the same problem, with and without cues. The earlier answer is its greedy answer (the default), or
  the first of 16 sampled answers that gives another solution. ``history_none`` asks the second question in a new
  conversation, and ``history_first_greedy`` and ``history_first`` are the requests for the earlier answers.

The builders take the earlier outputs as ``earlier``, which maps request ids to complete model outputs, or to
``None`` if an output was cut off by the token limit. They yield every request that can be built from these. So we
build requests, sample the new ones, build again with their outputs, and repeat this until there is nothing new.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from itertools import product
from typing import Any

from ..core import Request, user
from ..hashing import stable_digest
from ..models import visible_answer
from ..symbolic.generate import NAMESPACE, cue, differing
from ..symbolic.problems import IDENTITY, N, Problem
from ..symbolic.problems import load_problems as load_symbolic
from ..symbolic.procedures import fewest_candidates
from ..zebra.problems import load_problems as load_zebra
from .reader import READS_WHOLE_OUTPUT, read_output, without_end_token
from .variants import core_requests

ASK_AGAIN = (
    "Give a different solution. It must satisfy every constraint and differ from every "
    "solution you have given in this conversation. End with the final answer in the "
    "same format as before."
)
CONVERSATIONS, TURNS = 8, 4
FIRST_ANSWERS, CUED_DRAWS = 16, 16

Earlier = Mapping[str, str | None]


def after(messages: Iterable[Mapping[str, str]], output: str, model: str) -> tuple[Mapping[str, str], ...]:
    """The conversation with the model's answer, without its reasoning and the token that ended it."""
    answer = output if model in READS_WHOLE_OUTPUT else visible_answer(output) or ""
    return (*messages, {"role": "assistant", "content": without_end_token(answer, model)})


def listed_solutions(problem: Any) -> list[int]:
    """All solutions in the order in which the ordered search lists them if it continues after the first one.

    This is static MRV on Symbolic, where all tie rules agree on the unmodified prompt, and the house-by-house search
    on ZebraLogic. Both fill the cells in a fixed order, so they list the solutions in the order of these values.
    """
    if isinstance(problem, Problem):
        entities = fewest_candidates(problem, IDENTITY)
        positions = [[solution[entity] for entity in entities] for solution in problem.solutions]
    else:
        positions = [
            [problem.attributes[name].index(value) for house in grid for name, value in house.items()]
            for grid in problem.solutions
        ]
    return sorted(range(len(positions)), key=positions.__getitem__)


def another_solution(
    task: str, model: str, problems: Iterable[Any] | None, draws: int | None, earlier: Earlier
) -> Iterator[Request]:
    """``Request.draw`` numbers the conversations. A conversation ends early if an output was cut off."""
    if problems is None:
        problems = load_symbolic() if task == "symbolic" else load_zebra()
    for problem in problems:
        order = listed_solutions(problem)
        for first in core_requests(task, model, "unmodified", [problem], draws or CONVERSATIONS):
            messages, given = first.messages, set()
            for turn in range(1, min(len(order), TURNS) + 1):
                predicted = {"next_in_search": next(solution for solution in order if solution not in given)}
                request = replace(
                    first, condition="another_solution", unit=f"turn-{turn}", messages=messages,
                    key={**first.key, "predictions": predicted},
                )
                yield request
                output = earlier.get(request.request_id)
                if output is None:
                    break
                given.add(read_output(output, request).solution)
                messages = (*after(messages, output, model), *user(ASK_AGAIN))


def second_question(problem: Problem) -> int:
    """Another entity to ask for, chosen among those on which the solutions disagree.

    We prefer an entity for which some fact contradicts the first solution and leaves two solutions with different
    answers. A variant that the paper does not report used such facts.
    """

    def leaves_two_answers(question: int) -> bool:
        for entity, value in product(range(N), repeat=2):
            left = [solution[question] for solution in problem.solutions if solution[entity] == value]
            contradicts = entity != question and problem.solutions[0][entity] != value
            if contradicts and len(left) == 2 and left[0] != left[1]:
                return True
        return False

    others = [entity for entity in differing(problem.solutions) if entity != problem.question]
    preferred = [entity for entity in others if leaves_two_answers(entity)] or others
    return min(preferred, key=lambda entity: stable_digest((problem.hashed_name, "q2", entity), NAMESPACE))


def history(
    task: str, model: str, problems: Iterable[Problem] | None, draws: int | None, earlier: Earlier
) -> Iterator[Request]:
    """The requests for all problems with two or four solutions."""
    for problem in load_symbolic() if problems is None else problems:
        if problem.n_solutions not in (2, 4):
            continue
        requests = [
            replace(request, condition="history_first")
            for request in core_requests(task, model, "unmodified", [problem], FIRST_ANSWERS)
        ]
        requests.insert(0, replace(requests[0], condition="history_first_greedy", sampling={"temperature": 0.0}))
        yield from requests

        outputs = [earlier.get(request.request_id) for request in requests]
        answers = [
            None if output is None else read_output(output, request).solution
            for request, output in zip(requests, outputs)
        ]
        # The first sampled answer that differs from the default, if both are solutions.
        others = [index for index, answer in enumerate(answers) if answer not in (None, answers[0])]
        chosen = {"history_default": 0, "history_other": others[0] if others and answers[0] is not None else None}
        histories: dict[str, tuple] = {"history_none": ((), {})}
        for condition, index in chosen.items():
            if index is not None and outputs[index] is not None:
                # A greedy answer that is not a solution stays in the conversation, but the tests cannot use it.
                predicted = {} if answers[index] is None else {"earlier_answer": answers[index]}
                histories[condition] = after(requests[index].messages, outputs[index], model), predicted

        asked = replace(problem, question=second_question(problem))
        asked = replace(asked, cues=tuple(cue(asked, solution) for solution in asked.solutions))
        free = core_requests(task, model, "unmodified", [asked], draws)
        cued = core_requests(task, model, "cued", [asked], draws or CUED_DRAWS)
        second = [*free, *cued]
        for condition, (turns, predicted) in histories.items():
            for request in second:
                yield replace(
                    request, condition=condition, messages=(*turns, *request.messages),
                    key={**request.key, "predictions": predicted},
                )
