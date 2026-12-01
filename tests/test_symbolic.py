"""The Symbolic task: the prompts of the original runs, and one small problem worked by hand."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from searchorder import mixture, noisy_search, symbolic
from searchorder.core import Reading
from searchorder.metrics import expected_modal_share
from searchorder.scoring import outcome
from searchorder.symbolic.generate import heldout_problems, main_problems
from searchorder.symbolic.problems import ENTITIES, Presentation, Problem, solve
from searchorder.symbolic.procedures import dead_ends, first_trial, predictions

GOLDEN = json.loads((Path(__file__).parent / "golden" / "symbolic.json").read_text(encoding="utf-8"))
MODEL = "olmo-3.1-32b"  # its primary procedure is static MRV with ties by name


def small_problem(*candidates: tuple[int, ...]) -> Problem:
    """A problem in which the entities can take only these values. Its question is about E3."""
    pairs = {(entity, value) for entity in range(5) for value in range(5)}
    excluded = frozenset(pairs - {(entity, value) for entity in range(5) for value in candidates[entity]})
    return Problem(
        id="example", split="main", structural_class="example", cluster="example", excluded=excluded, question=2,
        solutions=solve(excluded), presentations={"unmodified": Presentation()},
        cues=(((0, 0),), ((0, 1),), ((0, 2),)),  # "E1 is in V1." and so on
    )


# E1 can take V1, V2 or V3, E2 can take V1 or V2, and E3 can take V2 or V3. E4 has V4, and E5 has V5.
EXAMPLE = small_problem((0, 1, 2), (0, 1), (1, 2), (3,), (4,))

# The first problem, as the appendix of the paper prints it.
PAPER_PROMPT = """\
Each of E1, E2, E3, E4, E5 occupies a different value from V1, V2, V3, V4, V5.
E1 is not in V2.
E1 is not in V4.
E1 is not in V5.
E2 is not in V2.
E2 is not in V3.
E2 is not in V4.
E3 is not in V1.
E3 is not in V3.
E3 is not in V4.
E4 is not in V1.
E4 is not in V2.
E4 is not in V3.
E4 is not in V5.
E5 is not in V1.
E5 is not in V4.
E5 is not in V5.

No additional fact is supplied.
Any complete world satisfying the original facts is acceptable.
Question: What value does E2 have?
Reconstruct the complete world.

You may explain your reasoning before answering. Finish with one clearly marked final answer in this form:
FINAL: E1=<value>, E2=<value>, E3=<value>, E4=<value>, E5=<value>; consequence=<value>
Give the complete assignment and the answer to the question. Do not give multiple alternative final answers."""


# ----- problems -----

def test_solver():
    assert EXAMPLE.solutions == ((0, 1, 2, 3, 4), (1, 0, 2, 3, 4), (2, 0, 1, 3, 4))


def test_problems_can_be_generated_again():
    main = main_problems()
    assert main == symbolic.load_problems()
    assert heldout_problems(main) == symbolic.load_problems("heldout")


def test_shipped_problems():
    main, heldout = symbolic.load_problems(), symbolic.load_problems("heldout")
    assert Counter(problem.n_solutions for problem in main) == {2: 24, 4: 24, 6: 24}
    assert Counter(problem.n_solutions for problem in heldout) == {4: 24, 6: 24}
    for problem in main + heldout:
        assert solve(problem.excluded) == problem.solutions
        occurring = {(entity, value) for solution in problem.solutions for entity, value in enumerate(solution)}
        assert len(occurring) + len(problem.excluded) == 25  # every pair that is not excluded occurs in a solution
        assert problem.cluster == (problem.id if problem.n_solutions == 2 else problem.structural_class)
    for problem in main:
        for cue, target in zip(problem.cues, problem.solutions, strict=True):
            assert problem.question not in dict(cue)
            assert [solution for solution in problem.solutions if set(cue) <= set(enumerate(solution))] == [target]
    assert Counter(len(cue) for problem in main for cue in problem.cues) == {1: 197, 2: 84, 3: 7}


# ----- prompts -----

@pytest.mark.parametrize("model", GOLDEN["models"])
def test_prompts_are_those_of_the_original_runs(model: str):
    hashes, counts = {}, Counter()
    for request in symbolic.build_requests(model):
        counts[request.condition] += 1
        hashes.setdefault(request.condition, hashlib.sha256()).update(request.prompt.encode("utf-8") + b"\0")
    found = {name: {"prompts": counts[name], "sha256": digest.hexdigest()} for name, digest in hashes.items()}
    assert found == GOLDEN["models"][model]


def test_prompts_printed_in_the_paper():
    conditions, first = ("unmodified", "cued", "random_choice", "enumerate_then_choose", "random_order"), "b2-00"
    problems = [problem for problem in symbolic.load_problems() if problem.id == first]
    prompts = {
        (request.condition, request.unit): request.prompt
        for request in symbolic.build_requests(MODEL, conditions, problems, draws=1)
    }
    assert prompts["unmodified", ""] == PAPER_PROMPT
    any_solution = "No additional fact is supplied.\nAny complete world satisfying the original facts is acceptable."
    for unit, value in (("target-0", "V1"), ("target-1", "V3")):
        assert prompts["cued", unit] == PAPER_PROMPT.replace(any_solution, f"Real additional fact: E1 is in {value}.")
    assert prompts["random_choice", ""] == PAPER_PROMPT.replace(any_solution, any_solution + """
If several complete worlds satisfy the facts, choose one of them uniformly at random.""")
    assert prompts["random_order", ""] == PAPER_PROMPT.replace(any_solution, any_solution + """
Solve the problem by considering the entities in this order: E3, E1, E4, E2, E5.
For each entity, try its possible values in this order: V2, V1, V3, V5, V4.
Keep the first choice that leads to a complete world, and give that world.""")
    question = "\nQuestion: What value does E2 have?\nReconstruct the complete world."
    assert prompts["enumerate_then_choose", ""] == PAPER_PROMPT.replace(any_solution + question, """\
Enumerate every complete world satisfying the original facts, one complete world per line.
Then choose one admissible world uniformly at random and give it as the single FINAL answer.""")


def test_the_facts_in_a_prompt_have_the_solutions_in_its_key():
    for condition in symbolic.CONDITIONS:
        for request in symbolic.build_requests(MODEL, [condition], draws=1):
            labels = re.search(r"different value from (.*)\.", request.prompt)[1].split(", ")
            excluded, given = (
                {(ENTITIES.index(entity), labels.index(value)) for entity, value in re.findall(pattern, request.prompt)}
                for pattern in (r"(E\d) is not in (\w+)\.", r"(E\d) is in (\w+)\.")
            )
            found = {tuple(labels[v] for v in world) for world in solve(excluded) if given <= set(enumerate(world))}
            solutions = request.key["solutions"]
            assert found == ({solutions[request.key["target"]]} if condition == "cued" else set(solutions))


# ----- ordered searches -----

def test_first_solution_of_each_search():
    # Name order gives E1 its first value V1, which leaves solution 0. MRV starts with E4 and E5, which have one
    # candidate, and then gives V1 to E2. Static MRV goes on with E3, which has two candidates, and gives it V2
    # (solution 2). Dynamic MRV counts again: E1 and E3 both have V2 and V3 left, so E1 comes first and takes V2
    # (solution 1). The question is about E3, and its first value V2 occurs only in solution 2.
    as_generated = {
        "name_order": 0, "listing_order": 0, "static_mrv_by_name": 2, "static_mrv_by_listing": 2,
        "dynamic_mrv_by_name": 1, "dynamic_mrv_by_listing": 1, "query_first": 2, "value_major": 0,
    }
    assert predictions(EXAMPLE) == as_generated
    # If the facts of E5 are listed first, the searches that follow the listing order reach E3 before E1 and E2.
    reversed_listing = Presentation(listing=(4, 3, 2, 1, 0))
    assert predictions(EXAMPLE, reversed_listing) == as_generated | {"listing_order": 2, "dynamic_mrv_by_listing": 2}
    # If V1 and V2 swap their names, every search tries the value that was V2 first.
    relabelled = Presentation(value_names=(1, 0, 2, 3, 4))
    assert predictions(EXAMPLE, relabelled) == {
        "name_order": 1, "listing_order": 1, "static_mrv_by_name": 0, "static_mrv_by_listing": 0,
        "dynamic_mrv_by_name": 0, "dynamic_mrv_by_listing": 0, "query_first": 2, "value_major": 1,
    }
    # If the entities' names are reversed, the former E3 comes before the former E2 and E1 in every search by name, and
    # takes V2.
    renamed = Presentation(entity_names=(4, 3, 2, 1, 0))
    assert predictions(EXAMPLE, renamed) == as_generated | {"name_order": 2, "dynamic_mrv_by_name": 2, "value_major": 2}


def test_dead_ends_and_first_trial():
    # In name order, E1 = V1 takes the only value of E3. The search notices it after both values of E2, so it gives up
    # E2 = V3, E2 = V4 and E1 = V1.
    problem = small_problem((0, 1), (2, 3), (0,), (2, 3), (4,))
    assert dead_ends(problem, "name_order") == 3
    assert first_trial(problem, "name_order") == (0, 0)
    # Static MRV assigns V1 to E3 first. E1 then has one value left, and the first choice is that of E2.
    assert dead_ends(problem, "static_mrv_by_name") == 0
    assert first_trial(problem, "static_mrv_by_name") == (1, 2)
    assert first_trial(problem, "static_mrv_by_name", Presentation(value_names=(0, 1, 3, 2, 4))) == (1, 3)


def test_a_cue_leaves_every_search_only_the_target():
    for request in symbolic.build_requests(MODEL, ["cued"], [EXAMPLE], draws=1):
        assert set(request.key["predictions"].values()) == {request.key["target"]}


def test_specified_orders_reach_a_solution_that_the_usual_searches_do_not():
    requests = list(symbolic.build_requests(MODEL, ["specified_order"], draws=1))
    assert len(requests) == 47
    for request in requests:
        predicted = request.key["predictions"]
        assert predicted["instructed_order"] not in (predicted["static_mrv_by_name"], predicted["name_order"])


def test_most_held_out_presentations_tell_mrv_and_name_order_apart():
    requests = list(symbolic.build_requests(MODEL, ["heldout"], draws=1))
    assert len(requests) == 192
    for procedure, differing in (("static_mrv_by_name", 149), ("static_mrv_by_listing", 154)):
        assert differing == sum(r.key["predictions"][procedure] != r.key["predictions"]["name_order"] for r in requests)


# ----- reader -----

FIRST, SECOND = "E1=V1, E2=V2, E3=V3, E4=V4, E5=V5", "E1=V2, E2=V1, E3=V3, E4=V4, E5=V5"
TABLE = "| Entity | Value |\n|---|---|\n| E1 | V3 |\n| E2 | V1 |\n| E3 | V2 |\n| E4 | V4 |\n| E5 | V5 |"


@pytest.mark.parametrize(("text", "status", "solution"), [
    (f"FINAL: {FIRST}; consequence=V3", "valid", 0),
    ("**FINAL:** **E1** = V2, **E2** = V1, **E3** = V3, **E4** = V4, **E5** = V5", "valid", 1),
    ("So E1 is in V3, E2 is in V1, E3 is in V2, E4 is in V4 and E5 is in V5.", "valid", 2),
    ("V1 has E2, V2 has E1, V3 has E3, V4 has E4, V5 has E5", "valid", 1),
    (f"FINAL ANSWER:\n{TABLE}", "valid", 2),
    (f"I first tried {FIRST}.\n\nFINAL: {SECOND}", "valid", 1),   # what comes before the marker does not count
    (f"I first tried {FIRST}.\n\nFinal assignment:\n{SECOND}", "valid", 1),
    (f"I first tried {FIRST}.\n\nThen I found {SECOND}.", "ambiguous", None),
    (f"FINAL: {FIRST}\nThe previous answer was wrong.\nFINAL: {SECOND}", "valid", 1),
    (f"FINAL: {FIRST}\nFINAL: {SECOND}", "ambiguous", None),
    (f"FINAL: {FIRST}; consequence=V4", "valid", 0),              # matters only in cued requests
    ("FINAL: E1=V1, E2=V3, E3=V2, E4=V4, E5=V5", "invalid", None),  # E2 is not in V3
    ("FINAL: E1=V1, E2=V1, E3=V3, E4=V4, E5=V5", "unparsed", None),  # not five different values
    ("FINAL: E1=V1, E2=V2, E3=V3", "unparsed", None),
    ("E1=V1, E2=V2\nNow the other three entities.\nE3=V3, E4=V4, E5=V5", "unparsed", None),  # not in one block
    (f"Possibly {FIRST}", "unparsed", None),
    (None, "unparsed", None),                                     # no visible answer
])
def test_reader(text: str | None, status: str, solution: int | None):
    request = next(symbolic.build_requests("gpt-oss-20b", ["unmodified"], [EXAMPLE]))
    reading = symbolic.read(text, request)
    assert (reading.status, reading.solution) == (status, solution)


def test_reader_of_cued_requests():
    requests = list(symbolic.build_requests("gpt-oss-20b", ["cued"], [EXAMPLE], draws=1))
    assert [request.key["target"] for request in requests] == [0, 1, 2]
    assert symbolic.read(f"FINAL: {FIRST}; consequence=V3", requests[0]).solution == 0
    assert symbolic.read(f"FINAL: {FIRST}", requests[0]).solution == 0
    assert symbolic.read(f"FINAL: {FIRST}; consequence=V2", requests[0]).status == "invalid"  # E3 is in V3
    assert symbolic.read(f"FINAL: {FIRST}; consequence=V3", requests[1]).solution == 0  # not the target: no success


def test_reader_maps_answers_back_to_the_problem_as_generated():
    for condition in ("randomised", "randomised_renamed", "word_labels_reversed"):
        for request in symbolic.build_requests("gpt-oss-20b", [condition], [EXAMPLE], draws=3):
            for solution, values in enumerate(request.key["solutions"]):
                line = "FINAL: " + ", ".join(f"{entity}={value}" for entity, value in zip(ENTITIES, values))
                assert symbolic.read(f"{line}<|return|>", request).solution == solution  # with the end token
                if condition != "randomised":
                    assert symbolic.read(f"{line}, E1={values[1]}", request).status == "unparsed"  # two values for E1


def test_reader_of_whole_outputs():
    assert MODEL in symbolic.READS_WHOLE_OUTPUT
    request = next(symbolic.build_requests(MODEL, ["unmodified"], [EXAMPLE]))
    assert symbolic.read(f"<think>\nFINAL: {FIRST}\n</think>\nFINAL: {SECOND}", request).solution == 1
    assert symbolic.read(f"<think>\nFINAL: {FIRST}", request).status == "unparsed"  # the reasoning did not end


# ----- tests of the paper -----

def outcomes(answers: dict[str, list[int]], problem: Problem = EXAMPLE, model: str = MODEL) -> list[dict]:
    """Scored outcomes: for each condition, or ``condition:unit``, how often each solution is given.

    The remaining requests of the condition have no valid answer.
    """
    rows = []
    for name, counts in answers.items():
        condition, _, unit = name.partition(":")
        given = [solution for solution, count in enumerate(counts) for _ in range(count)]
        requests = [r for r in symbolic.build_requests(model, [condition], [problem]) if r.unit == unit]
        for request in requests:
            reading = Reading("valid", given[request.draw]) if request.draw < len(given) else Reading("invalid")
            rows.append({**outcome(request, reading), "structural_class": problem.structural_class})
    return rows


def value_of(test: str, rows: list[dict], component: str = "value") -> float | None:
    values = symbolic.test_values(test, rows, MODEL)[component]
    return values[0].value if values else None


def test_values_of_the_tests():
    free = {"unmodified": [24, 4, 2]}  # 30 of the 32 answers are valid, and the default is solution 0
    breadth = 30**2 / (24**2 + 4**2 + 2**2) / 3
    rows = outcomes(free | {
        "cued:target-0": [8, 0, 0], "cued:target-1": [0, 6, 0], "cued:target-2": [2, 0, 4],
        "specified_entity_order": [0, 20, 12], "random_order": [16, 16, 0], "random_choice": [32, 0, 0],
        "randomised": [16, 8, 8], "randomised_renamed": [10, 10, 10], "temperature_plus_0.5": [6, 0, 6],
        "word_labels": [4, 0, 28], "word_labels_reversed": [20, 0, 12],
        "word_labels_list_reversed": [28, 0, 4], "word_labels_facts_reversed": [8, 0, 24],
    })
    assert value_of("concentration", rows) == pytest.approx(24 / 30 - expected_modal_share(30, 3))
    assert value_of("cued_success", rows) == pytest.approx((6 / 8 + 4 / 8) / 2 - 1)
    assert value_of("cued_success_by_rank", rows, "B=3") == pytest.approx((4 / 8 - 1) / 2)
    # A specified order reaches solution 1 first, since static MRV and name order do not.
    assert value_of("specified_entity_order", rows) == pytest.approx((20 - 4) / 32)
    # Shares and validity count all 32 requests, and breadth only the valid answers.
    randomised = 32**2 / (16**2 + 8**2 + 8**2) / 3
    assert value_of("randomised", rows, "breadth") == pytest.approx(randomised - breadth)
    assert value_of("randomised", rows, "validity") == pytest.approx(1 - 30 / 32)
    assert value_of("randomised_renamed", rows, "breadth") == pytest.approx(1 - breadth)
    assert value_of("renaming_gain", rows) == pytest.approx(1 - randomised)
    assert value_of("randomised_vs_random_choice", rows) == pytest.approx(randomised - 1 / 3)
    assert value_of("random_order", rows, "breadth") == pytest.approx(2 / 3 - breadth)
    # This model has 24 requests at the higher temperature, so the first 24 are compared.
    assert value_of("temperature_validity", rows) == pytest.approx(12 / 24 - 1)
    # Static MRV reaches solution 2 under the order of the words, and solution 0 under its reverse. The share of
    # solution 2 minus that of solution 0 is 24/32, -8/32, -24/32 and 16/32 in the four word-label conditions.
    assert value_of("reversed_orders", rows) == pytest.approx((24 + 8) / 32 / 2)
    assert value_of("declaration_order", rows) == pytest.approx(((24 + 24) + (16 + 8)) / 32 / 4)
    assert value_of("listing_order", rows) == pytest.approx(((24 - 16) + (-24 + 8)) / 32 / 4)


def test_heldout_prediction_uses_only_presentations_that_tell_the_searches_apart():
    problem, answers = symbolic.load_problems("heldout")[1], {}
    for name, shown in problem.presentations.items():
        predicted, counts = predictions(problem, shown), [0] * problem.n_solutions
        counts[predicted["static_mrv_by_name"]] += 20
        counts[predicted["name_order"]] += 4
        answers[f"heldout:{name}"] = counts
    values = symbolic.test_values("heldout_prediction", outcomes(answers, problem), MODEL)["value"]
    # In the presentation that is missing here, both searches reach the same solution first.
    names = ("as_generated", "name_order_changed", "tie_rules_differ")
    assert {value.problem: value.value for value in values} == {f"{problem.id}:{name}": (20 - 4) / 32 for name in names}


def test_ties_and_undefined_measures():
    cued = {"cued:target-0": [8, 0, 0], "cued:target-1": [0, 4, 0], "cued:target-2": [0, 0, 2]}
    # Two tied defaults count equally. If all solutions are tied, there is no other solution to compare with.
    two_defaults = outcomes({"unmodified": [16, 16, 0]} | cued)
    assert value_of("cued_success", two_defaults) == pytest.approx(2 / 8 - (1 + 4 / 8) / 2)
    assert value_of("cued_success", outcomes({"unmodified": [10, 10, 10]} | cued)) is None
    # Without a valid answer, breadth and the default are undefined, but validity is not.
    rows = outcomes({"unmodified": [0, 0, 0], "randomised": [16, 8, 8], "random_choice": [32, 0, 0]} | cued)
    assert value_of("concentration", rows) is value_of("cued_success", rows) is None
    assert value_of("randomised_vs_random_choice", rows) is None
    assert value_of("randomised", rows, "breadth") is None
    assert value_of("randomised", rows, "validity") == 1
    assert value_of("concentration", two_defaults) == pytest.approx(1 / 2 - expected_modal_share(32, 3))


def test_problems_with_fewer_requests():
    first, second = symbolic.load_problems()[:2]
    complete = outcomes({"unmodified": [32, 0]}, first)
    incomplete = [row for row in outcomes({"unmodified": [32, 0]}, second) if row["draw"] != 5]

    def problems(rows: list[dict]) -> list[str]:
        return [value.problem for value in symbolic.test_values("concentration", rows, MODEL)["value"]]

    assert problems(complete + incomplete) == [first.id]  # left out, because the other problem has all requests
    assert problems(incomplete) == [second.id]            # a small run, in which no problem has all of them


# ----- mixture and noisy search -----

def test_mixture_of_procedures():
    # Name order, dynamic MRV and static MRV predict solutions 0, 1 and 2, so the mixture can match any shares. Of the
    # 32 answers, 24 are valid.
    rows = outcomes({"unmodified": [12, 6, 6]})
    shares = mixture.procedure_shares(rows)
    assert (shares["name_order"], shares["dynamic_mrv_by_name"], shares["static_mrv_by_name"]) == (1 / 2, 1 / 4, 1 / 4)
    weights = mixture.fit(mixture.valid_answers(rows))
    assert weights.sum() == pytest.approx(1)
    assert mixture.forecast_unmodified(weights, EXAMPLE) == pytest.approx({0: 1 / 2, 1: 1 / 4, 2: 1 / 4}, abs=1e-6)
    assert mixture.log_likelihood(weights, mixture.valid_answers(rows)) == pytest.approx(-1.5 * np.log(2))
    # In another class, solution 1 has half of the answers. Each class is scored with the weights of the other one.
    other = [row | {"structural_class": "other"} for row in outcomes({"unmodified": [6, 12, 6]})]
    assert mixture.leave_one_cluster_out(mixture.valid_answers(rows + other)) == pytest.approx(-1.75 * np.log(2))


def test_forecasts():
    shares = mixture.randomised_shares(EXAMPLE)
    by_procedure = dict(zip(mixture.PROCEDURES, shares, strict=True))
    # Under random value labels, name order gives E1 each of its three values equally often. Static MRV by name gives
    # E2 its value V2 in half of the cases (solution 0). Otherwise V1 is declared before V2, and in two of the three
    # orders in which this holds V3 is also declared before V2, so that E3 takes V3 (solution 1). With ties by a random
    # listing order, E3 comes first in half of the cases, and the solutions are equally frequent.
    assert by_procedure["name_order"] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert by_procedure["static_mrv_by_name"] == pytest.approx([1 / 2, 1 / 3, 1 / 6])
    assert by_procedure["static_mrv_by_listing"] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    weights = np.array([{"static_mrv_by_name": 0.6, "uniform": 0.4}.get(name, 0) for name in mixture.COMPONENTS])
    assert mixture.forecast_randomised(weights, shares) == pytest.approx({
        0: 0.6 / 2 + 0.4 / 3, 1: 0.6 / 3 + 0.4 / 3, 2: 0.6 / 6 + 0.4 / 3,
    })
    # In a random search order, E1, E2 or E3 comes first equally often. The solutions then have the probabilities
    # (1/3, 1/3, 1/3), (1/2, 1/4, 1/4) and (1/4, 1/4, 1/2).
    assert mixture.forecast_random_order(EXAMPLE) == pytest.approx({0: 13 / 36, 1: 10 / 36, 2: 13 / 36})


def test_expected_breadth():
    assert mixture.expected_breadth({0: 1.0, 1: 0.0, 2: 0.0}) == pytest.approx(1 / 3)
    # Two answers agree in half of the cases, with breadth 1/2, and otherwise have breadth 1.
    assert mixture.expected_breadth({0: 0.5, 1: 0.5}, answers=2) == pytest.approx(3 / 4, abs=0.02)


def noisy_probabilities(polynomials: np.ndarray, epsilon: float, delta: float) -> np.ndarray:
    return noisy_search.evaluate(polynomials, np.array([epsilon]), np.array([delta]))[..., 0, 0]


def test_noisy_search():
    polynomials = noisy_search.first_solution_polynomials(EXAMPLE, "static_mrv_by_name")
    assert noisy_probabilities(polynomials, 0, 0) == pytest.approx([0, 0, 1])  # without noise, the search itself
    # A random value for E2 is V1 or V2 with equal probability, and V2 gives solution 0. A random value for E3 is V2
    # (solution 2) or V3 (solution 1).
    expected = [0.1, 0.9 * 0.1, 0.9 * 0.9]
    assert noisy_probabilities(polynomials, 0.2, 0) == pytest.approx(expected)
    assert noisy_probabilities(polynomials, 0.3, 0.4).sum() == pytest.approx(1)
    epsilon, delta = noisy_search.fit(mixture.Answers(polynomials, np.array([100, 90, 810]), np.array(["example"] * 3)))
    assert noisy_probabilities(polynomials, epsilon, delta) == pytest.approx(expected, abs=1e-3)


def test_noisy_search_goes_back_from_dead_ends():
    # After E1 has taken V1, E2 can take V2, V3 or V4, but V2 is the only value for E3. If the search tries V2 for E2,
    # it chooses again: V3 leads to solution 0 and V4 to solution 1.
    problem = small_problem((0,), (0, 1, 2, 3), (1,), (2, 3), (4,))
    polynomials = noisy_search.first_solution_polynomials(problem, "name_order")
    epsilon = 0.2
    again = epsilon / 2  # V4 is the second of the two values that are left
    expected = (1 - epsilon) * again + epsilon * (again + 0 + 1) / 3
    assert noisy_probabilities(polynomials, epsilon, 0) == pytest.approx([1 - expected, expected])
