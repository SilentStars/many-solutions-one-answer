"""Calendar scheduling: the prompts of the original runs, and one small problem worked by hand."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from searchorder import calendar
from searchorder.calendar.problems import parse, rebuild, solve, solve_by_half_hours
from searchorder.calendar.prompts import predictions, present

GOLDEN = json.loads((Path(__file__).parent / "golden" / "calendar.json").read_text(encoding="utf-8"))

# The benchmark's wording, with its missing space in "Cleohas". Ann, Ben and Cleo are all
# free on Monday from 12:00 to 13:30 and on Tuesday from 16:00 to 17:00.
BENCHMARK_PROMPT = "\n".join([
    "You are an expert at scheduling meetings.",
    "",
    "TASK: You need to schedule a meeting for Ann, Ben and Cleo for one hour "
    "between the work hours of 9:00 to 17:00 on either Monday or Tuesday. ",
    "",
    "Here are the existing schedules for everyone during the days: ",
    "Ann has meetings on Monday during 9:00 to 12:00, 13:30 to 17:00, Tuesday during 10:00 to 16:00; ",
    "Ben has meetings on Monday during 10:00 to 10:30, Tuesday during 11:00 to 11:30; ",
    "Cleohas no meetings the whole day.",
    "",
    "Cleo would rather not meet on Tuesday before 11:00. "
    "You would like to schedule the meeting at their earlist availability.",
    "Find a time that works for everyone's schedule and constraints. ",
    "SOLUTION: ",
])


@pytest.fixture(scope="module")
def problem():
    parsed = parse("example", BENCHMARK_PROMPT)
    return replace(parsed, solutions=solve(parsed))


def test_prompts_are_those_of_the_original_runs():
    hashes = {condition: hashlib.sha256() for condition in calendar.CONDITIONS}
    counts = dict.fromkeys(calendar.CONDITIONS, 0)
    for request in calendar.build_requests("gpt-oss-20b"):
        counts[request.condition] += 1
        hashes[request.condition].update(request.prompt.encode("utf-8") + b"\0")
    found = {name: {"prompts": counts[name], "sha256": hashes[name].hexdigest()} for name in hashes}
    assert found == GOLDEN["conditions"]


def test_problem_is_read_from_the_benchmark_prompt(problem):
    assert (problem.people, problem.days, problem.duration) == (("Ann", "Ben", "Cleo"), ("Monday", "Tuesday"), 60)
    assert problem.busy["Ann"] == {"Monday": ((540, 720), (810, 1020)), "Tuesday": ((600, 960),)}  # minutes
    assert problem.busy["Cleo"] == {"Monday": (), "Tuesday": ()}
    assert problem.preferences == (("Cleo", "Tuesday", 540, 660),)
    # Three meetings fit. The benchmark's only answer is the first, and we no longer ask for the earliest.
    assert [str(slot) for slot in problem.solutions] == [
        "Monday, 12:00 - 13:00", "Monday, 12:30 - 13:30", "Tuesday, 16:00 - 17:00"]
    assert solve_by_half_hours(problem) == problem.solutions
    assert "earlist" not in problem.prompt
    assert problem.prompt.endswith("give one.\nFINAL ANSWER: Here is the proposed time: DAY, HH:MM - HH:MM")


def test_shipped_problems_have_two_to_six_solutions_found_by_both_solvers():
    main, pilot = calendar.load_problems(), calendar.load_problems("pilot")
    assert (len(main), len(pilot), len({p.id for p in main + pilot})) == (72, 16, 88)
    for problem in main + pilot:
        assert 2 <= len(problem.solutions) <= 6
        assert solve(problem) == solve_by_half_hours(problem) == problem.solutions


def test_rebuild_keeps_problems_whose_published_answer_is_the_earliest_time(tmp_path, problem):
    source, target = tmp_path / "benchmark.json", tmp_path / "problems.jsonl"
    source.write_text(json.dumps({
        name: {"prompt_0shot": BENCHMARK_PROMPT, "golden_plan": f"Here is the proposed time: {time} "}
        for name, time in (("earliest", "Monday, 12:00 - 13:00"), ("later", "Monday, 12:30 - 13:30"))
    }))
    assert rebuild(source, target) == {"benchmark": 2, "confirmed": 1, "eligible": 1, "pilot": 1, "main": 0}
    row = json.loads(target.read_text())
    assert (row["id"], row["solutions"]) == ("earliest", [str(slot) for slot in problem.solutions])


def test_conditions_change_the_prompt_and_the_predictions(problem):
    base, _ = present(problem, "unmodified")
    added, first_listed = {}, {}
    for condition in ("unmodified", "specified_order", "random_choice", "cued"):
        prompt, times = present(problem, condition, target=1)
        added[condition] = prompt.removeprefix(base).strip()
        first_listed[condition] = predictions(problem, times)["first_listed"]
    # The specified order runs from the last time of the week to the first, so it reaches solution 2 first.
    assert added["specified_order"].startswith(
        "Try candidate start times in this order: Tuesday, 16:00 - 17:00; Tuesday, 15:30 - 16:30;")
    assert first_listed == {"unmodified": 0, "specified_order": 2, "random_choice": 0, "cued": 0}
    assert added["random_choice"] == "If several times work, choose one of them uniformly at random."
    assert added["cued"] == "The meeting must fit within the time window Monday, 12:30 to 13:30."


def test_randomised_prompts_state_the_same_facts(problem):
    for original in (problem, *calendar.load_problems()):
        for draw in range(2):
            shown = parse(original.id, present(original, "randomised", draw)[0])
            assert solve(shown) == original.solutions
            assert sorted(shown.people) == sorted(original.people)


@pytest.mark.parametrize(("text", "status", "solution"), [
    ("FINAL ANSWER: Here is the proposed time: Monday, 12:00 - 13:00", "valid", 0),
    ("**Final answer:** tuesday, 16:00 – 17:00", "valid", 2),
    ("Monday, 12:00 - 13:00 works too.\nFinal answer: Monday, 12:30 - 13:30", "valid", 1),
    ("Answer: Monday, 12:00 - 13:00. No, wait.\nAnswer: Tuesday, 16:00 - 17:00", "valid", 2),  # the last label
    ("Final answer: Monday, 12:30 - 13:30 (or Tuesday, 16:00 - 17:00)", "valid", 1),   # the first time after the label
    ("Monday, 12:00 - 13:00 is free, and so is Tuesday, 16:00 - 17:00.", "valid", 2),  # no label: the last time
    ("Final answer: Monday, 9:00 - 10:00", "invalid", None),       # Ann is busy
    ("Final answer: Monday, 12:00 - 12:30", "invalid", None),      # too short
    ("FINAL ANSWER: Here is the proposed time: DAY, HH:MM - HH:MM", "unparsed", None),
    ("There is no such time.", "unparsed", None),
    (None, "unparsed", None),                                      # no visible answer
])
def test_reader(problem, text, status, solution):
    request = next(calendar.build_requests("gpt-oss-20b", ["unmodified"], [problem]))
    reading = calendar.read(text, request)
    assert (reading.status, reading.solution) == (status, solution)


def outcomes(problem, answers):
    """Scored outcomes of four requests per condition. An answer is a solution, or ``None`` if invalid."""
    for request in calendar.build_requests("example-model", answers, [problem], draws=4):
        given = answers[request.condition]
        solution = (given[request.key["target"]] if request.condition == "cued" else given)[request.draw]
        yield {
            "task": "calendar", "model": request.model, "condition": request.condition, "problem": request.problem,
            "unit": request.unit, "cluster": request.cluster, "draw": request.draw, **request.key,
            "status": "invalid" if solution is None else "valid", "solution": solution,
        }


def test_values_of_the_tests(problem):
    rows = list(outcomes(problem, {
        "unmodified": [0, 0, 0, 2],
        "specified_order": [2, 2, None, 2],
        "random_order": [0, 1, None, None],
        "random_choice": [0, 0, 0, 0],
        "randomised": [0, 1, 2, 0],
        "cued": [[0, 0, 0, 0], [1, 1, None, 1], [2, None, 2, 0]],
    }))
    found = {(test, component): values[0].value for test in calendar.TESTS
             for component, values in calendar.test_values(test, rows, "example-model").items()}
    # Breadth is 16/30 for the counts (3, 0, 1), 16/18 for (2, 1, 1), 4/6 for (1, 1, 0) and 16/48 for (4, 0, 0).
    assert found == pytest.approx({
        ("concentration", "value"): 3 / 4 - 16 / 27,        # 16/27 is expected for four uniform draws from three
        ("earliest_time", "value"): 3 / 4 - 1 / 3,
        ("stated_order", "value"): 3 / 4 - 1 / 4,           # share of solution 2, which the stated order reaches first
        ("cued_success", "value"): (3 / 4 + 1 / 2) / 2 - 1,  # solutions 1 and 2 against the default, solution 0
        ("randomised", "breadth"): 16 / 18 - 16 / 30,
        ("randomised", "validity"): 0,
        ("random_order", "breadth"): 4 / 6 - 16 / 30,
        ("random_order", "validity"): 1 / 2 - 1,
        ("random_order_vs_random_choice", "value"): 4 / 6 - 16 / 48,
    })


def test_problems_with_undefined_measures_are_left_out(problem):
    tied = list(outcomes(problem, {"unmodified": [0, 1, 2, None], "cued": [[0] * 4, [1] * 4, [2] * 4]}))
    assert calendar.test_values("cued_success", tied, "example-model") == {"value": []}  # no solution but the default
    invalid = list(outcomes(problem, {"unmodified": [None] * 4, "randomised": [0] * 4}))
    assert calendar.test_values("concentration", invalid, "example-model") == {"value": []}
    changed = calendar.test_values("randomised", invalid, "example-model")
    assert changed["breadth"] == [] and changed["validity"][0].value == 1
