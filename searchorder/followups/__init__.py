"""The follow-up experiments of the paper's appendix, on Symbolic and ZebraLogic.

Most designs change one thing about the requests of a core condition: the sampling settings, the system prompt, the
way in which the facts are written, or what the model has written before. ``DESIGNS`` lists them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, NamedTuple

from ..core import Request
from . import commitment, components, conversations, mentions, variants
from .reader import READS_WHOLE_OUTPUT, read, read_output
from .tests import TESTS, test_values

__all__ = [
    "CONDITIONS", "DESIGNS", "READS_WHOLE_OUTPUT", "TESTS", "Design", "build_requests", "read", "read_output",
    "test_values",
]

EARLIER_MODELS = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b", "gpt-oss-120b")
BOTH, SYMBOLIC = ("symbolic", "zebra"), ("symbolic",)


class Design(NamedTuple):
    description: str
    models: tuple[str, ...]      # the models of the paper
    tasks: tuple[str, ...]
    conditions: tuple[str, ...]
    build: Callable[..., Iterator[Request]]
    continues: bool = False      # whether some requests contain earlier outputs of the model


DESIGNS = {
    "baselines": Design(
        "Verbalized Sampling, and higher temperatures with a limit on unlikely tokens",
        EARLIER_MODELS, BOTH, ("verbalized_sampling", *variants.HIGHER_TEMPERATURES), variants.baselines,
    ),
    "components": Design(
        "randomised presentation with one part at a time: value names, order of the facts, or entity names",
        EARLIER_MODELS[:3], SYMBOLIC, tuple(components.PARTS), components.components,
    ),
    "mentions": Design(
        "problems in which the entity with the fewest candidates is not the one that the facts mention most",
        EARLIER_MODELS, SYMBOLIC, mentions.CONDITIONS, mentions.mentions,
    ),
    "another_solution": Design(
        "conversations that ask for a different solution, up to three times",
        EARLIER_MODELS, BOTH, ("another_solution",), conversations.another_solution, continues=True,
    ),
    "history": Design(
        "a second question about a problem that the model has already answered",
        ("olmo-3.1-32b",), SYMBOLIC,
        ("history_first_greedy", "history_first", "history_none", "history_default", "history_other"),
        conversations.history, continues=True,
    ),
    "answer_only": Design(
        "the final line at once, without reasoning", EARLIER_MODELS, SYMBOLIC, ("answer_only",), variants.answer_only,
    ),
    "reduced_reasoning": Design(
        "the shortest form of reasoning that a model offers",
        tuple(variants.REDUCED_REASONING), SYMBOLIC, ("reduced_reasoning", "reduced_reasoning_heldout"),
        variants.reduced_reasoning,
    ),
    "recommended_decoding": Design(
        "the sampling settings that the developers of OLMo recommend",
        ("olmo-3.1-32b",), BOTH,
        ("recommended_decoding", "recommended_decoding_randomised", "recommended_decoding_heldout"),
        variants.recommended_decoding,
    ),
    "same_prompt": Design(
        "a training stage with the default system prompt of another stage",
        tuple(variants.OTHER_STAGE), SYMBOLIC, ("same_prompt",), variants.same_prompt,
    ),
    "commitment": Design(
        "responses that are cut within their reasoning and continued 16 times",
        EARLIER_MODELS[:3], SYMBOLIC, ("continued",), commitment.commitment, continues=True,
    ),
}
CONDITIONS = tuple(condition for design in DESIGNS.values() for condition in design.conditions)


def build_requests(
    design: str,
    model: str,
    task: str | None = None,
    problems: Iterable[Any] | None = None,
    draws: int | None = None,
    earlier: Mapping[str, str | None] | None = None,
) -> Iterator[Request]:
    """The requests of one design to ``model``, by default for all its tasks and problems and with all draws.

    ``another_solution``, ``history`` and ``commitment`` need ``earlier``, the model's own complete outputs by
    request id, with ``None`` for an output that was cut off by the token limit. The first call, without any, gives
    the first requests. Each later call also gives those that the outputs so far make possible, see
    ``conversations.py`` and ``commitment.py``.
    """
    chosen = DESIGNS[design]
    problems = None if problems is None else list(problems)
    for name in chosen.tasks if task is None else (task,):
        yield from chosen.build(name, model, problems, draws, *((earlier or {},) if chosen.continues else ()))
