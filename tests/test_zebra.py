"""ZebraLogic: the prompts of the original runs, and one small puzzle worked by hand."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import pytest

from searchorder import zebra
from searchorder.core import Reading
from searchorder.scoring import outcome
from searchorder.zebra.build import derive, parse, rebuild
from searchorder.zebra.forecast import expected_breadth, fit_weights, randomised_shares
from searchorder.zebra.problems import describe, from_row, parse_clue, solve
from searchorder.zebra.prompts import present
from searchorder.zebra.vocabulary import vocabulary

GOLDEN = json.loads((Path(__file__).parent / "golden" / "zebra.json").read_text(encoding="utf-8"))

CLUES = [
    "Eric is in the second house.",
    "The person who owns a cat is Peter.",
    "The tea drinker is directly left of the coffee drinker.",
    "The person who owns a dog is not in the third house.",
    "Arnold is somewhere to the right of Peter.",
    "The person who likes milk is in the first house.",
    "The person who likes milk is not in the second house.",
]
# The benchmark's wording. In the only solution, Peter, Eric and Arnold live in houses 1, 2 and 3. They have a cat, a
# dog and a bird, and drink milk, tea and coffee.
PUZZLE = "\n".join([
    "There are 3 houses, numbered 1 to 3 from left to right, as seen from across the street. Each house is occupied by "
    "a different person. Each house has a unique attribute for each of the following characteristics:",
    " - Each person has a unique name: `Eric`, `Peter`, `Arnold`",
    " - Each person has a unique type of pet: `cat`, `dog`, `bird`",
    " - Each person has a unique favorite drink: `tea`, `milk`, `coffee`",
    "",
    "## Clues:",
    *(f"{number}. {clue}" for number, clue in enumerate(CLUES, 1)),
])
# Without clue 6, the drinks can also be tea, coffee and milk.
FIRST = (
    "House 1: Name=Peter, Pet=cat, Drink=tea; House 2: Name=Eric, Pet=dog, Drink=coffee; "
    "House 3: Name=Arnold, Pet=bird, Drink=milk"
)
SECOND = (
    "House 1: Name=Peter, Pet=cat, Drink=milk; House 2: Name=Eric, Pet=dog, Drink=tea; "
    "House 3: Name=Arnold, Pet=bird, Drink=coffee"
)


@pytest.fixture(scope="module")
def problem():
    return from_row(derive(parse({"id": "sample", "puzzle": PUZZLE}), 2))


def digests(requests):
    found = {}
    for request in requests:
        entry = found.setdefault(request.condition, {"prompts": 0, "sha256": hashlib.sha256()})
        entry["prompts"] += 1
        entry["sha256"].update(request.prompt.encode("utf-8") + b"\0")
    return {condition: entry | {"sha256": entry["sha256"].hexdigest()} for condition, entry in found.items()}


def test_prompts_are_those_of_the_original_runs():
    assert digests(zebra.build_requests("qwen3-1.7b")) == GOLDEN["conditions"]
    orders = GOLDEN["original_wording"]
    assert digests(zebra.build_requests("qwen3-1.7b", orders, original_wording=True)) == orders


def test_one_condition_changes_only_the_temperature(problem):
    usual, warmer = zebra.build_requests("qwen3-1.7b", ["unmodified", "temperature_plus_0.25"], [problem], draws=1)
    assert warmer.messages == usual.messages and warmer.key == usual.key
    assert (usual.sampling, warmer.sampling) == ({}, {"temperature": 0.85})  # the usual temperature is 0.6


def test_clues_are_removed_until_two_solutions_remain(problem):
    puzzle = parse({"id": "sample", "puzzle": PUZZLE})
    assert [describe(grid) for grid in solve(puzzle.attributes, puzzle.clues)] == [SECOND]
    assert [describe(grid) for grid in problem.solutions] == [FIRST, SECOND]
    # The hash puts clue 5 first and clue 6 second. Clue 5 stays, because there are three solutions without it.
    assert len(solve(puzzle.attributes, [clue for clue in puzzle.clues if clue.text != CLUES[4]])) == 3
    assert (problem.removed, [clue.text for clue in problem.clues]) == ((6,), CLUES[:5] + CLUES[6:])
    assert problem.cues == ("The coffee drinker is in the second house.", "The tea drinker is in the second house.")


def test_rebuild_reads_the_benchmark(tmp_path, problem):
    unclear = PUZZLE.replace("type of pet: `cat`, `dog`, `bird`", "name: `Eric`")
    rows = [
        {"id": "sample", "size": "3*3", "puzzle": PUZZLE},
        {"id": "larger", "size": "5*5", "puzzle": ""},
        {"id": "unclear", "size": "3*3", "puzzle": unclear},  # nobody can own a cat
    ]
    source, target = tmp_path / "benchmark.json", tmp_path / "problems.jsonl"
    source.write_text(json.dumps(rows))
    assert rebuild(source, target) == {"benchmark": 3, "sizes": 2, "readable": 1, "main": 1}
    row = json.loads(target.read_text())
    assert (row["id"], row["source"], row["clues"]) == (problem.id, "sample", [clue.text for clue in problem.clues])
    assert not {"solutions", "solution"} & set(row)


def every_solution(problem):
    """The solutions by trying all arrangements of all attributes."""
    names = list(problem.attributes)
    for orders in product(*map(permutations, problem.attributes.values())):
        house_of = {(name, value): i for name, order in zip(names, orders) for i, value in enumerate(order, 1)}
        if all(clue.holds(house_of) for clue in problem.clues):
            yield [dict(zip(names, values)) for values in zip(*orders)]


def test_shipped_problems(problem):
    shipped = zebra.load_problems()
    assert Counter(len(p.solutions) for p in shipped) == {2: 24, 3: 8, 4: 16}
    assert Counter((p.houses, len(p.attributes)) for p in shipped) == {(3, 3): 12, (3, 4): 12, (4, 3): 12, (4, 4): 12}
    assert len({p.id for p in shipped}) == len({p.source for p in shipped}) == 48
    for p in (problem, *shipped):
        for target, cue in enumerate(p.cues):
            assert solve(p.attributes, (*p.clues, parse_clue(cue, p.attributes))) == [p.solutions[target]]
        words = vocabulary(p.attributes)
        assert all(words.item(spelling) == item for spelling, item in words.spellings)  # no spelling has two meanings
        if p.houses * len(p.attributes) < 16:
            assert list(every_solution(p)) == p.solutions


def test_conditions_add_one_instruction(problem):
    before, after = present(problem, "unmodified")[0].split("\n\nFinish with")
    added = {}
    for condition in ("random_choice", "specified_order", "random_order", "cued"):
        prompt = present(problem, condition, target=1)[0]
        assert prompt.startswith(before) and prompt.endswith("\n\nFinish with" + after)
        added[condition] = prompt.removeprefix(before).removesuffix("\n\nFinish with" + after).strip()
    assert added["random_choice"] == (
        "If several arrangements satisfy every clue, choose one of them uniformly at random.")
    assert added["cued"] == "Real additional clue: The tea drinker is in the second house."
    assert added["specified_order"] == (
        "Fill the grid house by house, from House 1 to House 3. Within each house, decide the attributes in this "
        "order: Pet, Name, Drink. For each attribute, try its values in this order: Pet: dog, bird, cat; "
        "Name: Arnold, Peter, Eric; Drink: milk, coffee, tea. "
        "Keep the first choice that leads to an arrangement satisfying every clue."
    )


def facts(puzzle):
    return sorted(clue.text for clue in puzzle.clues), {name: set(values) for name, values in puzzle.attributes.items()}


def test_every_presentation_states_the_same_facts(problem):
    for p in (problem, *zebra.load_problems()):
        for condition, draw in (("unmodified", 0), ("reversed_values", 0), ("randomised", 0), ("randomised", 1)):
            shown = parse({"id": p.id, "puzzle": present(p, condition, draw)[0]})
            assert facts(shown) == facts(p)


def test_predictions(problem):
    # The solutions differ only in the drinks. A house-by-house search decides that of house 1 first. It tries tea
    # before milk, or milk before tea if the lists are reversed. (Coffee would leave no house for tea.) The search that
    # starts with the fewest candidates decides the drink of house 2 first, because clue 7 rules milk out there. It
    # tries tea first, or coffee if the lists are reversed.
    predicted = {condition: present(problem, condition)[1] for condition in zebra.CONDITIONS if condition != "cued"}
    assert predicted["unmodified"] == {"house_by_house": 0, "attribute_by_attribute": 0, "dynamic_mrv": 1}
    assert predicted["reversed_values"] == {"house_by_house": 1, "attribute_by_attribute": 1, "dynamic_mrv": 0}
    assert predicted["random_choice"] == predicted["unmodified"]
    assert predicted["specified_order"] == predicted["unmodified"] | {"instructed_order": 1}  # it tries milk first


TABLE = """\
| House | Name | Pet | Drink |
|---|---|---|---|
| 1 | Peter | cat | milk |
| 2 | Eric | dog | tea |
| 3 | Arnold | bird | coffee |"""
SENTENCES = """\
House 1: Peter has a cat and drinks milk.
House 2: Eric has a dog and drinks tea.
House 3: Arnold has a bird and drinks coffee."""


@pytest.mark.parametrize(("text", "status", "solution"), [
    (f"The clues leave two arrangements.\nFINAL: {FIRST}", "valid", 0),
    (f"**FINAL:** {SECOND}<|im_end|>", "valid", 1),
    (f"FINAL: {FIRST}\n\nFINAL: {FIRST}", "valid", 0),
    (f"FINAL: {FIRST}\n\nFINAL: {SECOND}", "ambiguous", None),
    ("FINAL: " + FIRST.replace("Pet=", "Animal="), "valid", 0),     # the value tells the attribute
    ("FINAL: " + FIRST.replace("cat", "Cats"), "valid", 0),         # another spelling
    ("FINAL: " + FIRST.replace("cat", "fish"), "unparsed", None),   # not a value of this puzzle
    ("FINAL: " + FIRST.replace("Eric", "Peter"), "invalid", None),  # Peter comes twice
    ("FINAL: " + FIRST.split("; House 3")[0], "unparsed", None),    # not complete
    ("FINAL: House 1: <Attribute>=<value>, …; House 2: …", "unparsed", None),
    (f"## Final answer\n{TABLE}", "valid", 1),
    (f"Final grid:\n{SENTENCES}", "valid", 1),
    (SENTENCES, "valid", 1),
    (f"{SENTENCES}\nFinal answer:\n<|im_end|> ", "valid", 1),       # announced, but nothing follows
    (f"FINAL: {FIRST}\n\n{TABLE}", "valid", 0),                     # the requested format takes precedence
    ("There are several arrangements.", "unparsed", None),
    (None, "unparsed", None),                                       # no visible answer
])
def test_reader(problem, text, status, solution):
    request = next(zebra.build_requests("qwen3-1.7b", ["unmodified"], [problem]))
    reading = zebra.read(text, request)
    assert (reading.status, reading.solution) == (status, solution)


def test_reasoning_is_not_an_answer(problem):
    # The visible text of OLMo contains its reasoning. An arrangement without "final" counts if there is nothing else.
    request = next(zebra.build_requests("olmo-3.1-32b", ["unmodified"], [problem]))
    assert zebra.read(SENTENCES, request).solution == 1
    assert zebra.read(f"Let's try this arrangement.\n{SENTENCES}", request).status == "unparsed"
    assert zebra.read(f"Let's try this arrangement.\n{SENTENCES}\nFinal answer:\n{TABLE}", request).solution == 1


def test_full_stop_after_two_different_answers(problem):
    # A full stop hides the last value from the first step, except in the conditions that read the last line without it.
    text = f"FINAL: {FIRST}.\nFINAL: {SECOND}.\n"
    requests = {r.condition: r for r in zebra.build_requests("qwen3-1.7b", problems=[problem], draws=1)}
    assert zebra.read(text, requests["unmodified"]).status == "ambiguous"
    assert zebra.read(text, requests["reversed_values"]).solution == 1


def outcomes(problem, answers, model="qwen3-1.7b"):
    """Scored outcomes of four requests per condition. An answer is a solution, or ``None`` if invalid."""
    for request in zebra.build_requests(model, answers, [problem], draws=4):
        given = answers[request.condition]
        solution = (given[request.key["target"]] if request.condition == "cued" else given)[request.draw]
        yield outcome(request, Reading("invalid") if solution is None else Reading("valid", solution))


def test_values_of_the_tests(problem):
    rows = list(outcomes(problem, {
        "unmodified": [0, 0, 0, 1],
        "reversed_values": [1, 1, None, 1],
        "specified_order": [1, 1, 1, 1],
        "cued": [[0, 0, 0, 0], [1, 0, None, 1]],
        "randomised": [0, 1, 1, 0],
        "random_choice": [0, 0, 0, 0],
        "random_order": [0, 1, None, None],
    }))
    found = {(test, component): values[0].value for test in zebra.TESTS
             for component, values in zebra.test_values(test, rows, "qwen3-1.7b").items()}
    # Breadth is 16/20 for the counts (3, 1), 1 for (2, 2) and (1, 1), and 1/2 for (4, 0).
    assert found == pytest.approx({
        ("concentration", "value"): 3 / 4 - 11 / 16,     # 11/16 is expected for four uniform draws from two
        # The predicted solution is 0 with the original lists and 1 with the reversed ones.
        ("reversed_value_order", "value"): ((3 / 4 - 0) + (3 / 4 - 1 / 4)) / 2,
        ("specified_order", "value"): 1 - 1 / 4,         # share of solution 1, which this order reaches first
        ("cued_success", "value"): 2 / 4 - 1,            # solution 1 against the default, solution 0
        ("randomised", "breadth"): 1 - 16 / 20,
        ("randomised", "validity"): 0,
        ("randomised_vs_random_choice", "value"): 1 - 1 / 2,
        ("random_order", "breadth"): 1 - 16 / 20,
        ("random_order", "validity"): 1 / 2 - 1,
    })
    value = zebra.test_values("concentration", rows, "qwen3-1.7b")["value"][0]
    assert (value.cluster, value.valid, value.solutions) == ("sample", 4, 2)


def test_problems_with_undefined_measures_are_left_out(problem):
    tied = list(outcomes(problem, {"unmodified": [0, 1, 1, 0], "cued": [[0] * 4, [1] * 4]}))
    assert zebra.test_values("cued_success", tied, "qwen3-1.7b") == {"value": []}  # no solution but the defaults
    invalid = list(outcomes(problem, {"unmodified": [None] * 4, "randomised": [0] * 4}))
    assert zebra.test_values("concentration", invalid, "qwen3-1.7b") == {"value": []}
    changed = zebra.test_values("randomised", invalid, "qwen3-1.7b")
    assert changed["breadth"] == [] and changed["validity"][0].value == 1


def test_puzzles_with_a_value_for_the_reversed_lists():
    requests = list(zebra.build_requests("gpt-oss-20b", ["unmodified", "reversed_values"], draws=1))
    first = [request.key["predictions"] for request in requests if request.condition == "unmodified"]
    assert sum(p["house_by_house"] != p["dynamic_mrv"] for p in first) == 6
    for model, number in (("gpt-oss-20b", 48), ("gpt-oss-120b", 47)):  # see ORIGINAL_ORDER_SEARCH
        rows = [outcome(request, Reading("valid", 0)) | {"model": model} for request in requests]
        assert len(zebra.test_values("reversed_value_order", rows, model)["value"]) == number


def test_mixture_weights(problem):
    # The two searches with a fixed sequence of cells explain all answers equally well, so they share the weight.
    rows = outcomes(problem, {"unmodified": [0, 0, None, 0], "reversed_values": [1, 1, 1, 1]})
    assert fit_weights(rows) == pytest.approx([1 / 2, 1 / 2, 0, 0], abs=1e-6)


def test_forecast(problem):
    # Which of two drinks a random list has first decides the solution of each search, so each has a probability of 1/2.
    shares = randomised_shares(problem, presentations=400)
    assert shares.shape == (3, 2)
    assert shares == pytest.approx(0.5, abs=0.1) and shares.sum(axis=1) == pytest.approx(1)
    assert expected_breadth([1, 1], answers=2) == pytest.approx((1 + 1 / 2) / 2)  # two different or two equal answers
    assert expected_breadth([1, 0]) == pytest.approx(1 / 2)
