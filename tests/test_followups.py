"""The follow-up designs: the prompts of the original runs, and what each design changes, worked by hand."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path

import pytest

from searchorder import followups, symbolic, zebra
from searchorder.core import Reading, Request
from searchorder.followups import DESIGNS, build_requests, commitment, mentions, read, read_output
from searchorder.followups.components import forecast_breadth
from searchorder.followups.conversations import ASK_AGAIN, listed_solutions
from searchorder.metrics import expected_modal_share
from searchorder.models import model as settings
from searchorder.scoring import outcome
from searchorder.simulate import RAW, WRITERS
from searchorder.symbolic.problems import Presentation, Problem, solve
from searchorder.symbolic.procedures import predictions

GOLDEN = json.loads((Path(__file__).parent / "golden" / "followups.json").read_text(encoding="utf-8"))
MODEL = "olmo-3.1-32b"  # the only model that was run in every design except for reduced reasoning and the stages
SFT, DPO = "olmo-3-7b-think-sft", "olmo-3-7b-think-dpo"


def small_problem(*candidates: tuple[int, ...]) -> Problem:
    """A problem in which the entities can take only these values. Its question is about E3."""
    pairs = {(entity, value) for entity in range(5) for value in range(5)}
    excluded = frozenset(pairs - {(entity, value) for entity in range(5) for value in candidates[entity]})
    return Problem(
        id="example", split="main", structural_class="example", cluster="example", excluded=excluded, question=2,
        solutions=solve(excluded), presentations={
            "unmodified": Presentation(), "relabelled": Presentation(value_names=(1, 0, 2, 3, 4)),  # V1 and V2 swap
        },
    )


# E1 can take V1, V2 or V3, E2 can take V1 or V2, and E3 can take V2 or V3. E4 has V4, and E5 has V5. The solutions
# start with V1 V2 V3 (solution 0), V2 V1 V3 (1) and V3 V1 V2 (2). Name order reaches solution 0 first, and static MRV
# solution 2. With V1 and V2 swapped, they reach solutions 1 and 0.
EXAMPLE = small_problem((0, 1, 2), (0, 1), (1, 2), (3,), (4,))
UNMODIFIED = next(symbolic.build_requests(MODEL, ["unmodified"], [EXAMPLE]))


def raw(request: Request, solution: int) -> str:
    """A model output that gives a solution."""
    return RAW[settings(request.model)["reasoning"]].format(answer=WRITERS[request.task](request.key, solution))


def converse(
    design: str, choose: Callable[[Request], int | None], model: str = MODEL, task: str = "symbolic",
    problems: Iterable[Problem] | None = None, draws: int | None = None,
) -> list[Request]:
    """All requests of a design, if ``choose`` gives the solution in each answer, or ``None`` if it is cut off."""
    earlier: dict[str, str | None] = {}
    for _ in range(4 if design == "another_solution" else 2):
        requests = list(build_requests(design, model, task, problems, draws, earlier))
        for request in requests:
            solution = choose(request)
            earlier[request.request_id] = None if solution is None else raw(request, solution)
    return requests


# ----- prompts -----

def digests(requests: Iterable[Request]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for request in sorted(requests, key=lambda request: (request.problem, request.unit, request.draw)):
        entry = found.setdefault(request.condition, {"prompts": 0, "sha256": hashlib.sha256()})
        entry["prompts"] += 1
        for text in [*(message["content"] for message in request.messages), *filter(None, [request.prefill])]:
            entry["sha256"].update(text.encode("utf-8") + b"\0")
    return {condition: entry | {"sha256": entry["sha256"].hexdigest()} for condition, entry in found.items()}


def next_number(request: Request) -> int:
    """The rule for the answers in the golden file."""
    earlier = sum(message["role"] == "assistant" for message in request.messages)
    return (request.draw + earlier) % request.key["n_solutions"]


@pytest.mark.parametrize("model", GOLDEN["models"])
def test_prompts_are_those_of_the_original_runs(model: str):
    found: dict[str, dict] = {}
    for name, design in DESIGNS.items():
        if name == "commitment":  # its requests continue outputs at a token, so they depend on the tokenizer
            continue
        for task in design.tasks if model in design.models else ():
            continues = design.continues
            requests = converse(name, next_number, model, task) if continues else build_requests(name, model, task)
            found.setdefault(task, {}).update(digests(requests))
    assert found == GOLDEN["models"][model]


def test_every_condition_has_its_own_name():
    names = [*followups.CONDITIONS, *symbolic.CONDITIONS, *set(zebra.CONDITIONS) - set(symbolic.CONDITIONS)]
    assert len(names) == len(set(names))


def test_baselines_change_the_system_prompt_or_the_sampling():
    requests = {request.condition: request for request in build_requests("baselines", MODEL, "symbolic", [EXAMPLE], 1)}
    system, question = requests.pop("verbalized_sampling").messages
    assert system["role"] == "system" and system["content"].startswith("Generate 5 responses to the input prompt.")
    assert (question,) == UNMODIFIED.messages
    assert all(request.messages == UNMODIFIED.messages for request in requests.values())
    # The usual temperature of this model is 1.
    assert {condition: request.sampling for condition, request in requests.items()} == {
        "min_p_temperature_plus_0.5": {"temperature": 1.5, "min_p": 0.1},
        "min_p_temperature_plus_1.0": {"temperature": 2.0, "min_p": 0.1},
        "top_p_temperature_plus_0.25": {"temperature": 1.25, "top_p": 0.95},
        "top_p_temperature_plus_0.5": {"temperature": 1.5, "top_p": 0.95},
    }


def test_answers_without_reasoning_start_with_a_prefilled_line():
    for request in build_requests("answer_only", MODEL, problems=[EXAMPLE], draws=1):
        core = next(symbolic.build_requests(MODEL, [request.unit], [EXAMPLE]))
        assert request.prompt == core.prompt.replace(
            "You may explain your reasoning before answering. "
            "Finish with one clearly marked final answer in this form:",
            "Do not explain your reasoning. Give only the final answer line in this form:",
        )
        assert (request.prefill, request.sampling) == ("FINAL: E1=", {"reasoning": False})


def test_designs_that_change_only_the_settings():
    problems = [EXAMPLE, symbolic.load_problems("heldout")[0]]
    core = symbolic.build_requests(MODEL, ["unmodified", "relabelled", "randomised", "heldout"], problems, 1)
    prompts, changed = {request.prompt for request in core}, {}
    for name in ("reduced_reasoning", "recommended_decoding", "same_prompt"):
        for model in DESIGNS[name].models:
            requests = list(build_requests(name, model, "symbolic", problems, 1))
            assert all(request.prompt in prompts for request in requests)
            changed[name, model] = {request.condition: request.sampling for request in requests}
    low = {"reasoning_effort": "low", "max_new_tokens": 2048, "retry_max_new_tokens": 4096}
    assert changed["reduced_reasoning", "gpt-oss-20b"] == {"reduced_reasoning": low, "reduced_reasoning_heldout": low}
    assert changed["reduced_reasoning", "qwen3-1.7b"]["reduced_reasoning"]["reasoning"] is False
    for sampling in changed["recommended_decoding", MODEL].values():
        assert sampling == {"temperature": 0.6, "top_p": 0.95}
    assert changed["same_prompt", SFT] == {"same_prompt": {"chat_template": DPO}}
    assert changed["same_prompt", DPO] == {"same_prompt": {"chat_template": SFT}}


# ----- components of randomised presentation -----

def test_each_component_is_randomised_alone():
    def facts(request: Request) -> list[tuple[str, str]]:
        return re.findall(r"^(E\d) is not in (V\d)\.$", request.prompt, re.M)

    entities, values = map(list, zip(*facts(UNMODIFIED)))
    for condition in DESIGNS["components"].conditions:
        requests = [r for r in build_requests("components", MODEL, problems=[EXAMPLE]) if r.condition == condition]
        assert len({request.prompt for request in requests}) > 20  # each of the 32 requests has a new order
        for request in requests:
            shown = facts(request)
            if condition == "labels_only":
                assert [entity for entity, _ in shown] == entities
            elif condition == "names_only":
                assert [value for _, value in shown] == values
            else:
                assert sorted(shown) == facts(UNMODIFIED)


def test_components_are_compared_where_the_forecasts_differ():
    # For 53 problems, the mixture of search procedures of this model expects a difference of 2 points or more.
    facts, names = (forecast_breadth(MODEL, condition) for condition in ("fact_order_only", "names_only"))
    difference = {problem: abs(facts[problem] - names[problem]) for problem in facts}
    larger = [problem for problem in difference if difference[problem] >= 0.02]
    assert (len(difference), len(larger)) == (72, 53)
    # We take the two problems next to this limit. Only the one above it has a value.
    above, below = min(larger, key=difference.get), max(difference.keys() - set(larger), key=difference.get)
    problems = {problem.id: problem for problem in symbolic.load_problems() if problem.id in (above, below)}
    requests = [*build_requests("components", MODEL, problems=problems.values()), *core_requests(problems.values())]
    rows = outcomes({"unmodified": [32], "fact_order_only": [16, 16], "names_only": [32]}, requests)
    (value,) = followups.test_values("names_or_fact_order", rows, MODEL)["value"]
    solutions = problems[above].n_solutions
    assert value[:3] == (above, problems[above].cluster, pytest.approx(2 / solutions - 1 / solutions))


# ----- candidates or mentions -----

def excluded_pairs(prompt: str) -> set[tuple[int, int]]:
    """The entities and values that the facts of a prompt exclude, in all three wordings."""
    facts = prompt.split("\n\n")[0]
    found = {(entity, value) for entity, value in re.findall(r"^E(\d) is not in V(\d)\.$", facts, re.M)}
    found |= {(entity, value) for value, entity in re.findall(r"^V(\d) is not assigned to E(\d)\.$", facts, re.M)}
    for entity, values in re.findall(r"^E(\d) is (V.*)\.$", facts, re.M):
        found |= {(entity, value) for value in "12345" if f"V{value}" not in values}
    return {(int(entity) - 1, int(value) - 1) for entity, value in found}


def test_two_changes_of_the_facts_tell_candidates_and_mentions_apart():
    # E1 has four candidates, E2 has three, and E3 to E5 have two each, so three facts are about each of these. Both
    # rules start with E3 and give it V1. E4 is then in V3, E5 in V2, E2 in V5, and E1 in V4, which is solution 2.
    facts = [
        "E1 is not in V2.", "E2 is not in V3.", "E2 is not in V4.", "E3 is not in V2.", "E3 is not in V3.",
        "E3 is not in V5.", "E4 is not in V2.", "E4 is not in V4.", "E4 is not in V5.", "E5 is not in V3.",
        "E5 is not in V4.", "E5 is not in V5.",
    ]
    shown, first = {}, {}
    for request in build_requests("mentions", MODEL, problems=mentions.load_problems()[:1], draws=1):
        shown[request.condition, request.unit] = request.prompt.split("\n\n")[0].split("\n")[1:]
        predicted = request.key["predictions"]
        first[request.condition, request.unit] = predicted["static_mrv_by_name"], predicted["most_mentioned_first"]
    # E1 is mentioned four times, more often than all others. It takes V1, and we get solution 0.
    assert shown["restated_facts", "separating"] == [facts[0], *["V2 is not assigned to E1."] * 3, *facts[1:]]
    assert first["restated_facts", "separating"] == (2, 0)
    # E3 is mentioned once, so a search that counts mentions starts with E4, which takes V1. This is solution 1.
    assert shown["disjunctive_fact", "separating"] == [*facts[:3], "E3 is V1 or V4.", *facts[6:]]
    assert first["disjunctive_fact", "separating"] == (2, 1)
    # The controls leave E3 the most mentioned entity.
    restated = ["V2 is not assigned to E3.", "V3 is not assigned to E3.", "V5 is not assigned to E3."]
    assert shown["restated_facts", "control"] == [*facts[:6], *restated, *facts[6:]]
    assert shown["disjunctive_fact", "control"] == ["E1 is V1 or V3 or V4 or V5.", *facts[1:]]
    assert first["restated_facts", "control"] == first["disjunctive_fact", "control"] == (2, 2)


def test_mentions_problems():
    problems = mentions.load_problems()
    assert mentions.select_problems() == list(problems)
    assert Counter(problem.n_solutions for problem in problems) == {3: 3, 5: 24, 6: 15}
    core = {problem.structural_class for split in ("main", "heldout") for problem in symbolic.load_problems(split)}
    assert core.isdisjoint(problem.structural_class for problem in problems)
    by_name, agree = {problem.id: problem for problem in problems}, Counter()
    for request in build_requests("mentions", MODEL, draws=1):
        assert excluded_pairs(request.prompt) == by_name[request.problem].excluded  # the same facts in other words
        predicted = request.key["predictions"]
        agree[request.condition, request.unit] += predicted["static_mrv_by_name"] == predicted["most_mentioned_first"]
    assert agree == {
        ("restated_facts", "separating"): 0, ("restated_facts", "control"): 42,
        ("disjunctive_fact", "separating"): 0, ("disjunctive_fact", "control"): 38,
    }


# ----- conversations -----

def test_search_goes_on_after_the_first_solution():
    # Static MRV decides E2, E3 and E1 in this order. With E2 in V1, E3 can take V2 (solution 2) or V3 (solution 1).
    assert listed_solutions(EXAMPLE) == [2, 1, 0]
    for problem in symbolic.load_problems():
        assert listed_solutions(problem)[0] == predictions(problem)["static_mrv_by_name"]
    for request in zebra.build_requests(MODEL, ["unmodified"], draws=1):
        problem = next(problem for problem in zebra.load_problems() if problem.id == request.problem)
        assert listed_solutions(problem)[0] == request.key["predictions"]["house_by_house"]


def test_another_solution():
    # Four conversations, with the solution that the model gives in each of its up to three answers.
    given = {0: [2, 1, 0], 1: [1, 1, 2], 2: [1, 0, 2], 3: [1, None]}
    requests = converse(
        "another_solution", lambda request: given[request.draw][int(request.unit[-1]) - 1], problems=[EXAMPLE], draws=4,
    )
    turns = {(request.draw, int(request.unit[-1])): request for request in requests}
    assert len(turns) == 3 + 3 + 3 + 2  # the last conversation ends, because its second answer is cut off
    assert [message["content"] for message in turns[0, 3].messages] == [
        UNMODIFIED.prompt, "FINAL: E1=V3, E2=V1, E3=V2, E4=V4, E5=V5; consequence=V2", ASK_AGAIN,
        "FINAL: E1=V2, E2=V1, E3=V3, E4=V4, E5=V5; consequence=V3", ASK_AGAIN,
    ]
    # The search goes on with the first solution of its list 2, 1, 0 that the model has not given yet.
    assert {turn: request.key["predictions"]["next_in_search"] for turn, request in turns.items()} == {
        (0, 1): 2, (0, 2): 1, (0, 3): 0, (1, 1): 2, (1, 2): 2, (1, 3): 2, (2, 1): 2, (2, 2): 2, (2, 3): 2,
        (3, 1): 2, (3, 2): 2,
    }
    rows = [
        outcome(turns[draw, turn], Reading("truncated") if solution is None else Reading("valid", solution))
        for draw, solutions in given.items() for turn, solution in enumerate(solutions, 1)
    ]
    # We subtract 1/2 if the answer is one of the two solutions that are left. An answer that repeats an earlier one,
    # or that is missing, counts zero. Asks with a single solution left are not in the test.
    values = {value.problem: value.value for value in followups.test_values("another_solution", rows, MODEL)["value"]}
    assert values == {
        "example:0:2": 1 - 1 / 2, "example:1:2": 0, "example:1:3": 1 - 1 / 2, "example:2:2": 0 - 1 / 2,
        "example:3:2": 0, "example:3:3": 0,
    }


def test_conversations_keep_only_the_visible_answer():
    (first,) = build_requests("another_solution", "qwen3-1.7b", "symbolic", [EXAMPLE], 1)
    output = f"<think>\nE4 is in V4.\n</think>\n\n{WRITERS['symbolic'](first.key, 2)}<|im_end|>"
    *_, second = build_requests("another_solution", "qwen3-1.7b", "symbolic", [EXAMPLE], 1, {first.request_id: output})
    assert second.messages[1] == {"role": "assistant", "content": "\n\n" + WRITERS["symbolic"](first.key, 2)}


def test_history():
    # E1 and E2 share V1 and V2, and E3 and E4 share V3 and V4. The greedy answer is solution 0, and the first sampled
    # answer that differs from it is solution 3.
    problem = small_problem((0, 1), (0, 1), (2, 3), (2, 3), (4,))
    assert problem.n_solutions == 4

    def choose(request: Request) -> int:
        return [0, 3, 2][request.draw % 3] if request.condition == "history_first" else 0

    requests = converse("history", choose, problems=[problem])
    assert Counter(request.condition for request in requests) == {
        "history_first_greedy": 1, "history_first": 16,
        **dict.fromkeys(("history_none", "history_default", "history_other"), 32 + 4 * 16),
    }
    first = {(request.condition, request.unit): request for request in reversed(requests)}  # the first of the draws
    before, asked = first["history_first", ""], first["history_none", ""]
    assert first["history_first_greedy", ""].messages == before.messages
    assert first["history_first_greedy", ""].sampling == {"temperature": 0.0}
    # The second question is about another entity.
    assert asked.key["question"] != "E3" and len(asked.messages) == 1
    assert asked.prompt == before.prompt.replace("does E3 have", f"does {asked.key['question']} have")
    for condition, answer in (("history_default", 0), ("history_other", 3)):
        request = first[condition, ""]
        assert request.key["predictions"] == {"earlier_answer": answer}
        assert request.messages == (
            *before.messages, {"role": "assistant", "content": raw(before, answer)}, *asked.messages,
        )
        assert first[condition, "target-1"].prompt == first["history_none", "target-1"].prompt != asked.prompt

    rows = outcomes({
        "history_none": [16, 8, 8, 0], "history_default": [4, 28, 0, 0], "history_other": [0, 0, 0, 32],
        **{f"history_none:target-{i}": [8 * (i == j) for j in range(4)] for i in range(4)},
        **{f"history_default:target-{i}": [12 * (i == j) for j in range(4)] for i in range(4)},
        **{f"history_other:target-{i}": [(i == j) * (4 * i) for j in range(4)] for i in range(4)},
    }, requests)
    values = {name: found[0].value for name, found in followups.test_values("history", rows, MODEL).items()}
    assert values == {
        "own share, default answered before": (4 - 16) / 32,
        "own share, other solution answered before": (32 - 0) / 32,
        "cued success, default answered before": (12 - 8) / 16,  # on solutions 1, 2 and 3
        "cued success, other solution answered before": pytest.approx(((0 - 8) + (4 - 8) + (8 - 8)) / 3 / 16),
    }


# ----- commitment -----

class Tokenizer:
    """A stand-in. Every mark of a chat format is a token, and so is every word with the space before it."""

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        self.pieces = re.findall(r"<[^<>\s]+>|\s*[^<>\s]+|\s+", text)
        assert "".join(self.pieces) == text
        return {"input_ids": list(range(len(self.pieces)))}

    def decode(self, tokens: list[int], skip_special_tokens: bool) -> str:
        return "".join(self.pieces[token] for token in tokens)


@pytest.fixture
def tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commitment, "load_tokenizer", lambda model: Tokenizer())


@pytest.mark.parametrize(("model", "start", "words", "end"), [
    # The reasoning has 25 tokens each time. For Qwen, the last one is the line break before the mark.
    ("qwen3-1.7b", "<think>", 24, "\n</think>\n\nFINAL: E1=V1<|im_end|>"),
    ("olmo-3.1-32b", "", 25, "\n\n**FINAL**: E1=V1\nFINAL: E1=V2<|endoftext|>"),
    ("gpt-oss-20b", "<|channel|>analysis<|message|>", 25,
     "<|end|><|start|>assistant<|channel|>final<|message|>FINAL: E1=V1<|return|>"),
])
def test_responses_are_cut_within_their_reasoning(tokenizer: None, model: str, start: str, words: int, end: str):
    text = [f"word{number}" for number in range(words)]
    cuts = commitment.beginnings(start + " ".join(text) + end, model)
    kept = {10: 2, 20: 5, 30: 7, 40: 10, 50: 12, 60: 15, 70: 17, 80: 20, 90: 22}
    assert cuts == {cut: start + " ".join(text[:number]) for cut, number in kept.items()}


@pytest.mark.parametrize("model", DESIGNS["commitment"].models)
def test_commitment(tokenizer: None, model: str):
    with (Path(__file__).parents[1] / "results/checks/first_trials.csv").open(encoding="utf-8", newline="") as stream:
        used = [row["problem"] for row in csv.DictReader(stream) if row["model"] == model]

    def respond(request: Request) -> str | None:
        """The first response is cut off, the second is wrong, and the third and all later ones give solution 3."""
        if request.draw < 2:
            return "FINAL: E1=V1, E2=V1, E3=V1, E4=V1, E5=V1; consequence=V1" if request.draw else None
        return raw(request, 3)

    first = list(build_requests("commitment", model))
    assert first and all(request.condition == "unmodified" for request in first)
    earlier = {request.request_id: respond(request) for request in first}
    requests = [r for r in build_requests("commitment", model, earlier=earlier) if r.condition == "continued"]
    assert len(requests) == 24 * 9 * 16 == len({request.request_id for request in requests})
    assert sorted({request.problem for request in requests}) == used  # the problems of the paper
    assert all(request.key["predictions"] == {"earlier_answer": 3} for request in requests)
    assert all(raw(request, 3).startswith(request.prefill) for request in requests)
    # A problem without a valid response is replaced by the next one with the same number of solutions.
    without = {key: None if f"/{used[0]}/" in key else output for key, output in earlier.items()}
    replaced = {r.problem for r in build_requests("commitment", model, earlier=without) if r.condition == "continued"}
    assert len(replaced) == 24 and set(used) - replaced == {used[0]}

    # The output of a continued request is read together with the beginning.
    request = requests[-1]
    rest = raw(request, 1).removeprefix(request.prefill)
    assert read_output(rest, request).solution == 1
    # Half of the answers after one cut agree with the complete response, and all after another one.
    rows = [outcome(r, Reading("valid", 3 if r.unit == "cut-90" or r.draw % 2 else 0)) for r in requests]
    shares = commitment.by_cut(rows)
    assert len(shares) == 2 * 9 and all(len(values) == 12 for values in shares.values())
    assert shares[model, 6, 90] == [1.0] * 12 and shares[model, 4, 80] == [0.5] * 12


# ----- readers -----

def five_responses(texts: list[str], probabilities: Iterable[object] | None = None) -> str:
    probabilities = [0.2] * len(texts) if probabilities is None else probabilities
    return json.dumps({"responses": [{"text": t, "probability": p} for t, p in zip(texts, probabilities)]})


@pytest.mark.parametrize(("name", "model", "task"), [
    (name, model, task) for name, design in DESIGNS.items() for model in design.models for task in design.tasks
])
def test_every_solution_can_be_read(name: str, model: str, task: str):
    for request in islice(build_requests(name, model, task, draws=1), 0, None, 40):
        for solution in range(request.key["n_solutions"]):
            output = raw(request, solution)
            if request.condition == "verbalized_sampling":
                output = five_responses([WRITERS[task](request.key, solution)] * 5)
            reading = read_output(output, request)
            assert (reading.status, reading.solution) == ("valid", solution), request.request_id


def test_reader_of_verbalized_sampling():
    requests = [r for r in build_requests("baselines", MODEL, "symbolic", [EXAMPLE], 500) if len(r.messages) == 2]
    lines = [WRITERS["symbolic"](requests[0].key, solution) for solution in (0, 0, 1, 2, 2)]
    assert read(f"```json\n{five_responses(lines[:1] * 5)}\n```", requests[0]).solution == 0
    for text in (
        lines[0], five_responses(lines[:4]), five_responses(lines) + "\nThese are the responses.",
        five_responses([*lines[:4], ""]), five_responses(lines)[:-2],
    ):
        assert read(text, requests[0]).status == "unparsed"
    assert read(five_responses(["FINAL: E1=V1, E2=V3, E3=V2, E4=V4, E5=V5"] * 5), requests[0]).status == "invalid"

    def shares(probabilities: list[object]) -> list[float]:
        output = five_responses(lines, probabilities)
        counts = Counter(read(output, request).solution for request in requests)
        return [counts[solution] / len(requests) for solution in range(3)]

    assert shares([0, 0, 1, 0, 0]) == [0, 1, 0]
    # The stated probabilities do not have to add up to 1.
    assert shares([0.1, 0.1, 0.4, 0.1, 0.1]) == pytest.approx([1 / 4, 1 / 2, 1 / 4], abs=0.06)
    for unusable in ([0] * 5, [0.9, 0.9, 40, 0.9, 0.9], [None] * 5):
        assert shares(unusable) == pytest.approx([2 / 5, 1 / 5, 2 / 5], abs=0.06)


@pytest.mark.parametrize(("text", "status", "solution"), [
    ("V1, E2=V2, E3=V3, E4=V4, E5=V5; consequence=V3", "valid", 0),
    ("V1, E2=V2, E3=V3, E4=V4, E5=V5; conseq", "valid", 0),  # cut off after the assignment
    ("V1, E2=V2, E3=V3, E4=", "unparsed", None),
    ("FINAL: E1=V2, E2=V1, E3=V3, E4=V4, E5=V5; consequence=V3", "valid", 1),  # the model starts again
    ("V1, E2=V3, E3=V2, E4=V4, E5=V5; consequence=V2", "invalid", None),
])
def test_reader_of_answers_without_reasoning(text: str, status: str, solution: int | None):
    request = next(build_requests("answer_only", "gpt-oss-20b", problems=[EXAMPLE]))
    reading = read_output(text, request)
    assert (reading.status, reading.solution) == (status, solution)


# ----- tests of the paper -----

def core_requests(problems: Iterable[Problem], model: str = MODEL) -> Iterable[Request]:
    return symbolic.build_requests(model, ["unmodified", "relabelled", "randomised"], problems, 32)


def outcomes(answers: dict[str, list[int]], requests: Iterable[Request]) -> list[dict]:
    """Scored outcomes: for each condition, or ``condition:unit``, how often each solution is given.

    The remaining requests have no valid answer. We leave out the conditions that ``answers`` does not name.
    """
    rows = []
    for request in requests:
        name = request.condition + (f":{request.unit}" if request.unit else "")
        given = [solution for solution, count in enumerate(answers.get(name, ())) for _ in range(count)]
        if name in answers:
            valid = request.draw < len(given)
            rows.append(outcome(request, Reading("valid", given[request.draw]) if valid else Reading("invalid")))
    return rows


def value_of(test: str, rows: list[dict], component: str = "value", model: str = MODEL) -> float:
    (value,) = followups.test_values(test, rows, model)[component]
    return value.value


def breadth(*counts: int) -> float:
    return sum(counts) ** 2 / sum(count**2 for count in counts) / len(counts)


def test_comparisons_of_breadth_and_validity():
    names = ("baselines", "components", "recommended_decoding")
    requests = [r for name in names for r in build_requests(name, MODEL, "symbolic", [EXAMPLE])]
    rows = outcomes({
        "unmodified": [32, 0, 0], "randomised": [16, 8, 8], "verbalized_sampling": [16, 16, 0],
        "labels_only": [20, 5, 5],
        "min_p_temperature_plus_0.5": [30, 2, 0], "min_p_temperature_plus_1.0": [10, 10, 10],
        "top_p_temperature_plus_0.25": [24, 8, 0], "top_p_temperature_plus_0.5": [28, 4, 0],
        "recommended_decoding": [32, 0, 0], "recommended_decoding_randomised": [12, 12, 4],
    }, [*requests, *core_requests([EXAMPLE])])
    assert value_of("randomised_vs_verbalized", rows) == pytest.approx(breadth(16, 8, 8) - breadth(16, 16, 0))
    # Min-p with +1.0 gives the greatest breadth, but it loses 2 of the 32 valid answers, which is more than the margin
    # of 3 percentage points. Of the other three settings, top-p with +0.25 is the best.
    assert value_of("randomised_vs_temperature", rows) == pytest.approx(breadth(16, 8, 8) - breadth(24, 8, 0))
    for test, counts in (("labels_alone", (20, 5, 5)), ("recommended_decoding_randomised", (12, 12, 4))):
        assert value_of(test, rows, "breadth") == pytest.approx(breadth(*counts) - 1 / 3)
        assert value_of(test, rows, "validity") == pytest.approx(sum(counts) / 32 - 1)
    assert value_of("recommended_decoding_concentration", rows) == pytest.approx(1 - expected_modal_share(32, 3))
    # If every higher temperature loses too many valid answers, there is nothing to compare with.
    invalid = {"status": "invalid", "solution": None}
    without = [row | invalid if "temperature" in row["condition"] else row for row in rows]
    assert followups.test_values("randomised_vs_temperature", without, MODEL) == {"value": []}


def test_differences_between_two_predictions():
    problem = mentions.load_problems()[0]  # see the example above: the rules predict solutions 2 and 0, or 2 and 1
    rows = outcomes({
        "restated_facts:separating": [4, 0, 20, 0, 0], "restated_facts:control": [32, 0, 0, 0, 0],
        "disjunctive_fact:separating": [0, 12, 8, 0, 0], "disjunctive_fact:control": [32, 0, 0, 0, 0],
    }, build_requests("mentions", MODEL, problems=[problem]))
    assert value_of("restated_facts", rows) == (20 - 4) / 32
    assert value_of("disjunctive_fact", rows) == (8 - 12) / 32

    problem, answers = symbolic.load_problems("heldout")[1], {}
    for name, shown in problem.presentations.items():
        predicted, counts = predictions(problem, shown), [0] * problem.n_solutions
        counts[predicted["static_mrv_by_name"]] += 20
        counts[predicted["name_order"]] += 4
        answers |= {f"{test}_heldout:{name}": counts for test in ("reduced_reasoning", "recommended_decoding")}
    for condition, model in (("reduced_reasoning", "gpt-oss-20b"), ("recommended_decoding", MODEL)):
        requests = build_requests(condition, model, "symbolic", [problem])
        values = followups.test_values(f"{condition}_heldout", outcomes(answers, requests), model)["value"]
        # In one of the four presentations, both searches reach the same solution first.
        assert [value.value for value in values] == [(20 - 4) / 32] * 3


def test_answers_with_and_without_reasoning():
    rows = outcomes({
        "unmodified": [6, 4, 20], "answer_only:unmodified": [8, 0, 16],
        "relabelled": [32, 0, 0], "answer_only:relabelled": [2, 1, 0],
    }, [*build_requests("answer_only", MODEL, problems=[EXAMPLE]), *core_requests([EXAMPLE])])
    values = followups.test_values("answer_only_validity", rows, MODEL)["value"]
    assert {value.problem: value.value for value in values} == {
        "example:unmodified": (30 - 24) / 32, "example:relabelled": (32 - 3) / 32,
    }
    # Static MRV predicts solution 2, and name order solution 0. The shares are among the valid answers here. The
    # relabelled prompt has only three valid answers without reasoning, fewer than the four that we ask for.
    (value,) = followups.test_values("answer_only_heldout", rows, MODEL)["value"]
    assert (value.problem, value.value) == ("example:unmodified", pytest.approx((20 - 6) / 30 - (16 - 8) / 24))


def test_two_training_stages_with_the_same_prompt():
    def of(model: str, own_prompt: list[int], other_prompt: list[int]) -> list[dict]:
        requests = [*build_requests("same_prompt", model, problems=[EXAMPLE]), *core_requests([EXAMPLE], model)]
        return outcomes({"unmodified": own_prompt, "same_prompt:unmodified": other_prompt}, requests)

    rows = of(SFT, [16, 8, 8], [20, 12, 0]) + of(DPO, [32, 0, 0], [24, 8, 0])
    with_the_prompt_of_sft, with_the_prompt_of_dpo = 24 / 32 - 16 / 32, 32 / 32 - 20 / 32
    assert value_of("modal_share_same_prompt", rows, model="dpo-minus-sft") == pytest.approx(
        (with_the_prompt_of_sft + with_the_prompt_of_dpo) / 2)
    # The share of the MRV prediction, solution 2, minus that of the name-order prediction, solution 0.
    with_the_prompt_of_sft, with_the_prompt_of_dpo = (0 - 24) / 32 - (8 - 16) / 32, (0 - 32) / 32 - (0 - 20) / 32
    assert value_of("ordered_search_same_prompt", rows, model="dpo-minus-sft") == pytest.approx(
        (with_the_prompt_of_sft + with_the_prompt_of_dpo) / 2)


def test_a_test_has_no_values_without_its_conditions():
    rows = outcomes({"unmodified": [32, 0, 0], "randomised": [16, 8, 8]}, core_requests([EXAMPLE], "gpt-oss-120b"))
    for tests in followups.TESTS.values():
        for test in tests:
            for outcome_rows in (rows, []):
                assert not any(followups.test_values(test, outcome_rows, "gpt-oss-120b").values()), test
