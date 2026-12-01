"""Comparisons of two models: from the published answer counts, and worked by hand."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from itertools import product

import pytest

from searchorder import symbolic
from searchorder.analysis import analyse, outcomes_from_counts, published_tests
from searchorder.comparisons import PAPER, STAGES, pair
from searchorder.core import Reading, Request
from searchorder.models import load_models
from searchorder.models import model as settings_of
from searchorder.scoring import outcome

DPO, SFT = STAGES["dpo-minus-sft"]
LARGE, SMALL = "gpt-oss-120b", "gpt-oss-20b"
FIXED = ("unmodified", "relabelled")
NAMES = "name_order"


def answers(model: str, conditions: tuple[str, ...], answer: Callable[[Request], int | None]) -> Iterator[dict]:
    """Outcomes of a model whose answers follow a rule. ``None`` stands for a response without an answer."""
    for request in symbolic.build_requests(model, conditions):
        solution = answer(request)
        yield outcome(request, Reading("unparsed") if solution is None else Reading("valid", solution))


def estimates(*outcomes: Iterable[dict]) -> dict[str, float]:
    return {row["test"]: row["estimate"] for row in analyse(row for rows in outcomes for row in rows)}


@pytest.mark.parametrize(("task", "first", "second"), [
    ("symbolic", "qwen3-1.7b", "olmo-3.1-32b"), ("symbolic", "gpt-oss-20b", "gemma-4-26b-a4b"),
    ("zebra", "qwen3-30b-a3b", "gemma-4-26b-a4b"),
])
def test_shared_defaults_follow_from_the_answer_counts(task: str, first: str, second: str):
    """The other models have no answers here, and a pair must not depend on them."""
    outcomes = [row for model in (first, second) for row in outcomes_from_counts(task, model)]
    (row,) = analyse(outcomes, tests=[f"{task}.shared_defaults"])
    paper = next(row for row in published_tests() if (row["test"], row["model"]) == (f"{task}.shared_defaults", f"{first}|{second}"))
    for name in ("estimate", "low", "high", "p", "holm_p"):
        assert row[name] == pytest.approx(float(paper[name]), abs=1e-9), name


def test_every_published_comparison_has_two_models():
    compared = [row for row in published_tests() if pair(row)]
    assert {model for row in compared for model in pair(row)} == set(load_models())
    for task in ("symbolic", "zebra"):  # each of the 15 pairs once
        found = [frozenset(pair(row)) for row in compared if row["test"] == f"{task}.shared_defaults"]
        assert len(found) == 15 and set(found) == {frozenset(two) for two in product(PAPER, repeat=2) if len(set(two)) == 2}


def test_shared_defaults():
    def first(request: Request) -> int:
        return 0

    def last(request: Request) -> int:
        return request.key["n_solutions"] - 1

    def tied(request: Request) -> int:
        return (request.draw % 2) * last(request)

    # A third of the problems have two solutions, a third four and a third six, so models with the same default agree
    # by chance on (1/2 + 1/4 + 1/6) / 3 of them. The relabellings are random, so this holds only approximately.
    chance = (1 / 2 + 1 / 4 + 1 / 6) / 3
    for one, other, agreement in ((first, first, 1), (first, last, 0), (tied, tied, 1 / 2)):
        found = estimates(answers("qwen3-1.7b", FIXED[:1], one), answers("olmo-3.1-32b", FIXED[:1], other))
        assert found["symbolic.shared_defaults"] == pytest.approx(agreement - chance, abs=0.005)


def test_the_two_sizes_of_gpt_oss():
    def predicted(request: Request) -> int:
        return request.key["predictions"][settings_of(request.model)["primary_procedure"]]

    def another(request: Request) -> int:
        return (predicted(request) + 1) % request.key["n_solutions"]

    large = list(answers(LARGE, FIXED, predicted))
    found = estimates(large, answers(SMALL, FIXED, predicted))
    assert (found["symbolic.own_procedure_at_scale"], found["symbolic.shared_defaults_at_scale"]) == (0, 1)
    found = estimates(large, answers(SMALL, FIXED, another))
    assert (found["symbolic.own_procedure_at_scale"], found["symbolic.shared_defaults_at_scale"]) == (1, 0)


def test_training_stages():
    unmodified = {request.problem: request.key["predictions"] for request in symbolic.build_requests(SFT, FIXED[:1], draws=1)}

    def by_name(request: Request) -> int:
        return request.key["predictions"][NAMES]

    def by_name_before(request: Request) -> int:
        """What the names of the unmodified prompt predict, whatever the values are called now."""
        return unmodified[request.problem][NAMES]

    found = estimates(answers(DPO, FIXED, by_name_before), answers(SFT, FIXED, by_name))
    # Both always give one solution. The answers of SFT move with the names completely, and those of DPO not at all.
    assert (found["stages.modal_share"], found["stages.label_following"]) == (0, -1)
    # The prediction of name order for the unmodified prompt is the first solution. SFT gives the second one as often.
    assert set(names[NAMES] for names in unmodified.values()) == {0}
    found = estimates(answers(DPO, FIXED[:1], by_name), answers(SFT, FIXED[:1], lambda request: request.draw % 2))
    assert found["stages.modal_share"] == 0.5

    # Answers that cannot be read do not count here: SFT is right in half of its other answers.
    def target(request: Request) -> int:
        return request.key["target"]

    def half_right(request: Request) -> int | None:
        return None if request.draw < 2 else (target(request) + request.draw % 2) % request.key["n_solutions"]

    assert estimates(answers(DPO, ("cued",), target), answers(SFT, ("cued",), half_right))["stages.cued_validity"] == 0.5
