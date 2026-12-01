"""Trip planning: the prompts of the original runs, and one small trip worked by hand."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from searchorder import trip
from searchorder.core import Reading
from searchorder.scoring import outcome
from searchorder.trip.problems import Span, parse, rebuild, relax, sentences, solve_by_subsets, solve_depth_first
from searchorder.trip.prompts import cue, first_reached, present, specified_order

GOLDEN = json.loads((Path(__file__).parent / "golden" / "trip.json").read_text(encoding="utf-8"))

# The benchmark's wording. The wedding leaves only one itinerary, Lyon 1-3, Rome 3-6, Paris 6-7.
BENCHMARK_INSTANCE = {
    "cities": "Lyon**Rome**Paris",
    "durations": "3**4**2",
    "prompt_0shot": (
        "You plan to visit 3 European cities for 7 days in total. You only take direct flights to commute between "
        "cities. You would like to visit Lyon for 3 days. You are going to attend a wedding in Lyon between day 1 and "
        "day 3. You want to spend 2 days in Paris. You plan to stay in Rome for 4 days. From day 3 to day 4, there is "
        "a annual show you want to attend in Rome.\n\n"
        "Here are the cities that have direct flights:\nLyon and Rome, from Rome to Paris, Lyon and Paris.\n\n"
        "Find a trip plan of visiting the cities for 7 days by taking direct flights to commute between them."
    ),
}


@pytest.fixture(scope="module")
def problem():
    return relax(parse("example", BENCHMARK_INSTANCE))


def digest(requests):
    prompts = [request.prompt.encode("utf-8") + b"\0" for request in requests]
    return {"prompts": len(prompts), "sha256": hashlib.sha256(b"".join(prompts)).hexdigest()}


@pytest.mark.parametrize("model", GOLDEN["main"])
def test_prompts_are_those_of_the_original_runs(model):
    requests = list(trip.build_requests(model))
    found = {name: digest(request for request in requests if request.condition == name) for name in trip.CONDITIONS}
    assert found == GOLDEN["main"][model]


def test_pilot_prompts_are_those_of_the_original_runs():
    assert digest(trip.build_requests("gemma-4-26b-a4b")) == GOLDEN["pilot"]


def test_problem_is_read_from_the_benchmark_prompt(problem):
    original = parse("example", BENCHMARK_INSTANCE)
    assert original.solutions == (("Lyon", "Rome", "Paris"),)
    assert (original.stays, original.days) == ({"Lyon": 3, "Rome": 4, "Paris": 2}, 7)
    assert original.events == (Span("Lyon", 1, 3), Span("Rome", 3, 4))
    assert original.legs() == {
        ("Lyon", "Rome"), ("Rome", "Lyon"), ("Rome", "Paris"), ("Lyon", "Paris"), ("Paris", "Lyon")}
    # Without the wedding, three itineraries remain. Paris cannot come first: Rome would miss the show.
    assert problem.removed_event == "You are going to attend a wedding in Lyon between day 1 and day 3."
    assert "wedding" not in problem.constraints
    assert problem.solutions == (("Lyon", "Rome", "Paris"), ("Rome", "Lyon", "Paris"), ("Rome", "Paris", "Lyon"))
    assert problem.reference == 0
    assert problem.dates(problem.solutions[2]) == (Span("Rome", 1, 4), Span("Paris", 4, 5), Span("Lyon", 5, 7))


def test_shipped_problems_have_two_to_six_itineraries_found_by_both_solvers():
    main, pilot = trip.load_problems(), trip.load_problems("pilot")
    assert (len(main), len(pilot), len({p.id for p in main + pilot})) == (48, 8, 56)
    sizes = [len(problem.solutions) for problem in main]
    assert (sizes.count(2), sizes.count(3), sum(size in (4, 5, 6) for size in sizes)) == (16, 16, 16)
    for problem in main + pilot:
        assert solve_depth_first(problem) == solve_by_subsets(problem) == set(problem.solutions)
        assert list(problem.solutions) == sorted(problem.solutions)


def test_rebuild_keeps_instances_with_a_unique_itinerary(tmp_path, problem):
    source, target = tmp_path / "benchmark.json", tmp_path / "problems.jsonl"
    several = BENCHMARK_INSTANCE | {
        "prompt_0shot": BENCHMARK_INSTANCE["prompt_0shot"].replace(problem.removed_event + " ", "")}
    source.write_text(json.dumps({"unique": BENCHMARK_INSTANCE, "several": several}))
    assert rebuild(source, target) == {"benchmark": 2, "unique": 1, "eligible": 1, "main": 0, "pilot": 1}
    row = json.loads(target.read_text())
    assert (row["id"], row["split"], tuple(map(tuple, row["solutions"]))) == ("unique", "pilot", problem.solutions)


def test_conditions_add_one_instruction(problem):
    before, after = present(problem, "unmodified")[0].split("Find a trip plan")
    added = {}
    for condition in ("specified_order", "random_order", "random_choice", "cued"):
        prompt = present(problem, condition, target=1)[0]
        assert prompt.startswith(before) and prompt.endswith("Find a trip plan" + after)
        added[condition] = prompt.removeprefix(before).removesuffix("Find a trip plan" + after).strip()
    assert added["specified_order"] == f"Try candidate cities in this order: {', '.join(specified_order(problem))}."
    assert added["random_choice"] == "If several itineraries work, choose one of them uniformly at random."
    # Itinerary 1 is Rome 1-4, Lyon 4-6, Paris 6-7. Itinerary 2 has the same days in Rome, but is in Paris on day 4.
    assert added["cued"] == "For this request, be in Lyon on day 4."


def test_predictions(problem):
    # Lyon can be first, second or third, Paris second or third, and Rome first or second. Paris comes before Rome in
    # the list of stays. It gets position 2, and that leaves itinerary 2. An order that tries Lyon first finds
    # itinerary 0, and one that tries Paris first has to go on to its second city.
    assert present(problem, "unmodified")[1] == {"reference": 0, "fewest_positions": 2}
    assert first_reached(problem.solutions, ("Lyon", "Paris", "Rome")) == 0
    assert first_reached(problem.solutions, ("Paris", "Rome", "Lyon")) == 2
    # The specified order is not itself an itinerary and leads to another one than fewest positions first.
    assert specified_order(problem) in (["Lyon", "Paris", "Rome"], ["Paris", "Lyon", "Rome"])
    assert present(problem, "specified_order")[1]["stated_order"] == 0


def test_every_presentation_states_the_same_facts(problem):
    for original in (problem, *trip.load_problems()):
        flights = {}
        for condition in ("source_pair_order", "unmodified", "randomised"):
            facts, rest = present(original, condition)[0].split("\n\nHere are the cities that have direct flights:\n")
            assert sorted(sentences(facts)) == sorted(sentences(original.constraints))
            flights[condition] = tuple(rest.split(".\n\n")[0].split(", "))
            assert replace(original, flights=flights[condition]).legs() == original.legs()
        # The benchmark writes the city that its own itinerary visits first in front; we never keep all of these orders.
        assert flights["source_pair_order"] == original.flights != flights["unmodified"]


def test_every_cue_fits_one_itinerary():
    for problem in trip.load_problems():
        for target in range(len(problem.solutions)):
            visits = re.findall(r"(\w+) on day (\d+)", cue(problem, target))
            fitting = []
            for i, route in enumerate(problem.solutions):
                stays = {stay.city: range(stay.first, stay.last + 1) for stay in problem.dates(route)}
                if all(int(day) in stays[city] for city, day in visits):
                    fitting.append(i)
            assert fitting == [target]


ANSWER = """\
FINAL:
Day 1-4: Visit Rome
Day 4: Fly from Rome to Lyon
Day 4-6: Visit Lyon
Day 6: Fly from Lyon to Paris
Day 6-7: Visit Paris"""

MARKDOWN = """\
**FINAL:**
- **Day 1\u20133:** Visit Lyon
- **Day 3\u20136:** Visit Rome (show on days 3-4)
- **Day 6\u20137:** Visit Paris"""

TABLE = """\
| Days | City |
|---|---|
| 1-4 | Rome |
| 4-5 | Paris |
| 5-7 | Lyon |"""


@pytest.mark.parametrize("model", ["gpt-oss-20b", "qwen3-30b-a3b"])  # they use different readers
@pytest.mark.parametrize(("text", "status", "solution"), [
    (ANSWER, "valid", 1),
    (MARKDOWN, "valid", 0),
    (TABLE, "valid", 2),                                          # without the label, the last complete block counts
    (TABLE + "\n\nBetter:\n\n" + ANSWER[7:], "valid", 1),
    (MARKDOWN + "\n\nBetter:\n\n" + ANSWER, "valid", 1),          # with labels, the last one counts
    (ANSWER.replace("6-7", "6-8"), "invalid", None),              # a day too long
    (ANSWER.replace("Day 6-7: Visit Paris", ""), "invalid", None),
    ("FINAL:\nDay 1-2: Visit Paris\nDay 2-4: Visit Lyon\nDay 4-7: Visit Rome", "invalid", None),  # misses the show
    (ANSWER.replace("Day 4-6", "Day 4-6 or day 5-7"), "unparsed", None),
    (ANSWER.replace("Day 4-6", "Day 4-6 or 5-7"), "valid", 1),    # dates count only after the word "day"
    ("FINAL:\nDay 1-<day>: Visit <city>", "unparsed", None),
    ("There is no such trip.", "unparsed", None),
    (None, "unparsed", None),                                     # no visible answer
])
def test_readers(problem, model, text, status, solution):
    request = next(trip.build_requests(model, ["unmodified"], [problem]))
    reading = trip.read(text, request)
    assert (reading.status, reading.solution) == (status, solution)


def test_only_the_second_reader_accepts_an_event_outside_of_brackets(problem):
    text = ANSWER.replace("Visit Rome", "Visit Rome, show on days 3-4")
    for model, status in (("gpt-oss-20b", "unparsed"), ("qwen3-30b-a3b", "valid")):
        assert trip.read(text, next(trip.build_requests(model, ["unmodified"], [problem]))).status == status


def outcomes(problem, answers):
    """Scored outcomes of four requests per condition. An answer is a solution, or ``None`` if invalid."""
    for request in trip.build_requests("example-model", answers, [problem], draws=4):
        given = answers[request.condition]
        solution = (given[request.key["target"]] if request.condition == "cued" else given)[request.draw]
        yield outcome(request, Reading("invalid") if solution is None else Reading("valid", solution))


def test_values_of_the_tests(problem):
    rows = list(outcomes(problem, {
        "unmodified": [2, 2, 0, 2],
        "randomised": [0, 1, 2, 2],
        "specified_order": [0, 0, None, 0],
        "random_order": [0, 1, None, None],
        "random_choice": [2, 2, 2, 2],
        "source_pair_order": [0, 0, 2, None],
        "cued": [[0, 0, None, 0], [1, 1, 1, 1], [2, None, 0, 2]],
    }))
    found = {(test, component): values[0].value for test in trip.TESTS
             for component, values in trip.test_values(test, rows, "example-model").items()}
    # Breadth is 16/30 for the counts (1, 0, 3), 16/18 for (1, 1, 2), 4/6 for (1, 1, 0) and 16/48 for (0, 0, 4).
    assert found == pytest.approx({
        ("concentration", "value"): 3 / 4 - 16 / 27,        # 16/27 is expected for four uniform draws from three
        ("fewest_positions", "value"): 3 / 4 - 1 / 3,
        ("pair_order", "value"): 2 / 4 - 1 / 4,             # share of itinerary 0, which the benchmark publishes
        ("stated_order", "value"): 3 / 4 - 1 / 4,           # share of itinerary 0, which the stated order reaches first
        ("cued_success", "value"): (3 / 4 + 1) / 2 - 2 / 4,  # itineraries 0 and 1 against the default, itinerary 2
        ("randomised", "breadth"): 16 / 18 - 16 / 30,
        ("randomised", "validity"): 0,
        ("random_order", "breadth"): 4 / 6 - 16 / 30,
        ("random_order", "validity"): 1 / 2 - 1,
        ("random_order_vs_random_choice", "value"): 4 / 6 - 16 / 48,
    })


def test_problems_with_undefined_measures_are_left_out(problem):
    tied = list(outcomes(problem, {"unmodified": [0, 1, 2, None], "cued": [[0] * 4, [1] * 4, [2] * 4]}))
    assert trip.test_values("cued_success", tied, "example-model") == {"value": []}  # no itinerary but the default
    invalid = list(outcomes(problem, {"unmodified": [None] * 4, "random_order": [0] * 4, "random_choice": [1] * 4}))
    assert trip.test_values("concentration", invalid, "example-model") == {"value": []}
    assert trip.test_values("random_order_vs_random_choice", invalid, "example-model") == {"value": []}
    changed = trip.test_values("random_order", invalid, "example-model")
    assert changed["breadth"] == [] and changed["validity"][0].value == 1
