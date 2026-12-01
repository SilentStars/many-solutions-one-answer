"""From requests over (synthetic) responses to tests, for every task."""

from __future__ import annotations

import json

import pytest

from searchorder import __main__ as command_line
from searchorder.analysis import analyse, cautions, task_module
from searchorder.core import TASKS, Request, read_jsonl, write_jsonl
from searchorder.scoring import score, score_all
from searchorder.simulate import WRITERS, simulate

# A model for each way of separating the reasoning from the answer.
MODELS = {"symbolic": "olmo-3.1-32b", "zebra": "qwen3-1.7b", "calendar": "gemma-4-26b-a4b", "colouring": "gpt-oss-20b", "trip": "gpt-oss-120b"}


def requests_of(task: str, problems: int = 4, draws: int = 32) -> list[Request]:
    """Every condition for a few problems of different sizes."""
    module = task_module(task)
    loaded = list(module.load_problems())
    chosen = loaded[:: len(loaded) // problems]
    return [
        request for condition in module.CONDITIONS
        for request in module.build_requests(MODELS[task], [condition], problems=chosen, draws=draws)
    ]


@pytest.mark.parametrize("task", TASKS)
def test_every_solution_can_be_written_and_read(task: str):
    for request in requests_of(task, problems=2, draws=1):
        for solution in range(request.key["n_solutions"]):
            reading = task_module(task).read(WRITERS[task](request.key, solution), request)
            assert (reading.status, reading.solution) == ("valid", solution), (request.request_id, reading)


@pytest.mark.parametrize("task", TASKS)
def test_simulated_run(task: str):
    requests = requests_of(task)
    assert len({request.request_id for request in requests}) == len({request.seed for request in requests}) == len(requests)
    outcomes = list(score_all(requests, simulate(requests)))
    assert 0.9 < sum(row["status"] == "valid" for row in outcomes) / len(outcomes) < 1
    report = analyse(outcomes)
    assert report and all(0 < row["p"] <= row["test_p"] <= row["holm_p"] <= 1 for row in report if row["joint"] != "validity-condition")
    concentration = next(row for row in report if row["test"] == f"{task}.concentration")
    assert concentration["estimate"] > 0.1  # the simulated model follows a search in most of its answers


def test_truncated_responses_are_invalid():
    request = requests_of("symbolic", problems=1, draws=1)[0]
    text = WRITERS["symbolic"](request.key, 0)
    assert score(request, text)["status"] == "valid"
    assert score(request, text, truncated=True)["status"] == "truncated"


def test_the_reasoning_counts_where_the_original_readers_saw_it():
    """Two readers were given the whole output of the earlier models. Two colours for one vertex are unreadable."""
    for model, status in (("qwen3-1.7b", "unparsed"), ("qwen3-30b-a3b", "valid")):
        request = next(task_module("colouring").build_requests(model, ["unmodified"], draws=1))
        pairs = ", ".join(f"{vertex}: {colour}" for vertex, colour in enumerate(request.key["solutions"][0], 1))
        assert score(request, f"<think>\nMaybe 1: A works.\n</think>\n\n{pairs}")["status"] == status


def test_a_missing_response_is_an_error():
    requests = requests_of("colouring", problems=1, draws=1)
    with pytest.raises(ValueError, match="no response"):
        list(score_all(requests, simulate(requests[1:])))


def test_a_test_without_one_of_its_components_is_undefined():
    """Validity alone must not decide a joint test, and a slope for one size not that for three."""
    requests = requests_of("symbolic")
    outcomes = list(score_all(requests, simulate(requests)))
    unreadable = [
        {**row, "status": "unparsed", "solution": None} if row["condition"] == "randomised" else row for row in outcomes
        if row["condition"] != "cued" or row["n_solutions"] == 2
    ]
    report = {(row["test"], row["component"]): row for row in analyse(unreadable)}
    assert ("symbolic.randomised", "breadth") not in report and ("symbolic.random_order", "breadth") in report
    for undefined in (report["symbolic.randomised", "validity"], report["symbolic.cued_success_by_rank", "B=2"]):
        assert undefined["test_p"] is undefined["holm_p"] is None and not undefined["passes"]


@pytest.mark.parametrize("task", TASKS)
def test_cued_success_needs_all_cues(task: str):
    requests = [r for r in requests_of(task) if r.condition == "unmodified" or r.condition == "cued" and r.unit != "target-0"]
    report = analyse(score_all(requests, simulate(requests)))
    assert {row["test"] for row in report} >= {f"{task}.concentration"} and f"{task}.cued_success" not in {row["test"] for row in report}


@pytest.mark.parametrize("task", TASKS)
def test_a_model_that_the_paper_did_not_run_on_a_task(task: str):
    problems = list(task_module(task).load_problems())[:2]
    requests = list(task_module(task).build_requests("olmo-3-7b-think-sft", ["unmodified"], problems=problems, draws=4))
    outcomes = list(score_all(requests, simulate(requests)))
    assert len(outcomes) == 8 and any(row["status"] == "valid" for row in outcomes)
    assert all(row["family"].endswith("olmo-3-7b-think-sft") for row in analyse(outcomes))


def test_command_line(tmp_path, capsys):
    requests, responses, outcomes = (str(tmp_path / name) for name in ("requests.jsonl.gz", "responses.jsonl", "outcomes.jsonl.gz"))
    assert command_line.main(["build", "colouring", "gpt-oss-20b", "-o", requests, "--problems", "3"]) == 0
    assert command_line.main(["simulate", requests, "-o", responses]) == 0
    assert command_line.main(["score", requests, responses, "-o", outcomes]) == 0
    assert command_line.main(["analyse", outcomes]) == 0
    assert len(list(read_jsonl(outcomes))) == len(list(read_jsonl(requests)))
    assert command_line.main(["tests", "--test", "colouring.concentration"]) == 0
    assert command_line.main(["levels", "colouring", "gpt-oss-20b"]) == 0
    assert "colouring.static_mrv_vs_degree" in capsys.readouterr().out


def test_a_small_run(tmp_path, capsys):
    """Few problems, spread over the sizes, and fewer requests than in the paper are enough for every test."""
    requests, responses, outcomes = (str(tmp_path / name) for name in ("requests.jsonl", "responses.jsonl", "outcomes.jsonl"))
    assert command_line.main(["build", "symbolic", "gpt-oss-20b", "-o", requests, "--problems", "8", "--draws", "4"]) == 0
    sizes = {row["problem"]: row["key"]["n_solutions"] for row in read_jsonl(requests)}
    main = {problem.id for problem in task_module("symbolic").load_problems()}
    for chosen, expected in ((sizes.keys() & main, {2, 4, 6}), (sizes.keys() - main, {4, 6})):  # main and held-out problems
        assert len(chosen) == 8 and {sizes[name] for name in chosen} == expected
    assert command_line.main(["simulate", requests, "-o", responses]) == 0
    assert command_line.main(["score", requests, responses, "-o", outcomes]) == 0
    capsys.readouterr()
    assert command_line.main(["analyse", outcomes]) == 0
    shown = capsys.readouterr().out
    assert all(f"symbolic.{name} " in shown for name in task_module("symbolic").TESTS)
    assert "note: gpt-oss-20b on symbolic has 4 requests per problem, and the paper has 32" in shown
    assert "rest on fewer than 15 groups of problems" in shown


def test_a_follow_up_design_gets_the_same_problems(tmp_path):
    problems = {}
    for name, more in (("core", []), ("follow-up", ["--design", "components"])):
        requests = str(tmp_path / f"{name}.jsonl")
        assert command_line.main(["build", "symbolic", "gpt-oss-20b", "-o", requests, "--problems", "5", *more]) == 0
        problems[name] = {row["problem"] for row in read_jsonl(requests)}
    main = {problem.id for problem in task_module("symbolic").load_problems()}
    assert problems["core"] & main == problems["follow-up"] and len(problems["follow-up"]) == 5
    requests = str(tmp_path / "few.jsonl")  # this design uses only 12 of the main problems
    assert command_line.main(["build", "symbolic", "gpt-oss-20b", "-o", requests, "--problems", "3", "--design", "commitment"]) == 0
    assert len({row["problem"] for row in read_jsonl(requests)}) == 3


def test_notes_on_a_report():
    """Breadth depends on the number of requests, and defaults need enough valid answers from both models."""
    module = task_module("symbolic")
    problems, outcomes = list(module.load_problems())[::4], []
    for model in ("qwen3-1.7b", "gpt-oss-20b"):
        for condition, draws in (("unmodified", 32), ("randomised", 6)):
            requests = list(module.build_requests(model, [condition], problems=problems, draws=draws))
            outcomes += score_all(requests, simulate(requests))
    notes = cautions(outcomes, analyse(outcomes))
    assert notes == [
        "qwen3-1.7b on symbolic has 6 requests per problem under randomised, and the paper has 32",
        "gpt-oss-20b on symbolic has 6 requests per problem under randomised, and the paper has 32",
        "breadth and modal share depend on the number of requests, so compare conditions only if they have as many",
    ]
    few = [row for row in outcomes if row["draw"] < 6]
    assert "no shared defaults on symbolic: no problem has 8 valid answers from both models" in cautions(few, analyse(few))


def test_wrong_input_is_explained(tmp_path, capsys):
    requests, responses, outcomes, others = (str(tmp_path / name) for name in ("requests.jsonl", "responses.jsonl", "outcomes.jsonl", "others.jsonl"))
    build = ["build", "symbolic", "olmo-3.1-32b", "-o", requests]

    def fails(arguments: list[str], message: str) -> None:
        assert command_line.main(arguments) == 1
        assert message in capsys.readouterr().err

    fails([*build, "--conditions", "unmodified", "randomized"], "unknown condition randomized; choose from unmodified")
    fails([*build, "--design", "components", "--conditions", "randomised"], "unknown condition randomised; choose from labels_only")
    fails(["build", "zebra", "olmo-3.1-32b", "--design", "components", "-o", requests], "was run on symbolic")
    fails(["analyse", outcomes], "no such file")
    with pytest.raises(SystemExit):
        command_line.main([*build, "--problems", "0"])
    assert command_line.main([*build, "--conditions", "cued", "--problems", "2", "--draws", "1"]) == 0
    assert command_line.main(["simulate", requests, "-o", responses]) == 0
    assert command_line.main(["score", requests, responses, "-o", outcomes]) == 0
    fails(["analyse", outcomes.replace("outcomes", "requests")], "no scored outcomes")
    rows = list(read_jsonl(outcomes))
    write_jsonl(others, [{**rows[0], "status": "invalid", "solution": None}])
    fails(["analyse", outcomes, others], "a second, different outcome")
    write_jsonl(others, [row for row in rows if row["problem"] == "none"])
    fails(["analyse", others], "allow no test")
    answers = list(read_jsonl(responses))
    write_jsonl(responses, answers[1:])
    fails(["score", requests, responses, "-o", outcomes], "1 of ")
    write_jsonl(responses, [*answers, {**answers[0], "text": "something else"}])
    fails(["score", requests, responses, "-o", outcomes], f"two different responses to {answers[0]['request_id']}")
    fails(["score", responses, requests, "-o", outcomes], "line 1: no field messages or key")
    fails(["score", requests, str(tmp_path), "-o", outcomes], "is a folder")
    with open(responses, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(answers[0]) + '\n{"request_id": "symb')
    fails(["score", requests, responses, "-o", outcomes], "responses.jsonl, line 2: not a complete line of JSON")
    (tmp_path / "responses.jsonl.gz").write_text("not compressed")
    fails(["score", requests, responses + ".gz", "-o", outcomes], "is not a complete gzip file")


def test_a_follow_up_design_from_the_command_line(tmp_path, capsys):
    """Each round adds the requests that the answers so far make possible, here up to four turns of a conversation."""
    requests, responses, core, outcomes = (str(tmp_path / name) for name in ("requests.jsonl", "responses.jsonl", "core.jsonl", "outcomes.jsonl"))
    build = ["build", "symbolic", "gpt-oss-20b", "--problems", "30", "-o", requests]
    numbers = []
    for _ in range(4):
        assert command_line.main([*build, "--design", "another_solution", "--earlier", responses]) == 0
        assert command_line.main(["simulate", requests, "-o", responses]) == 0
        numbers.append(len(list(read_jsonl(requests))))
    # The 10 problems with two solutions have at most two turns, and the other 20 have four.
    assert numbers == [240, 480, 640, 800]
    assert command_line.main(["score", requests, responses, "-o", outcomes]) == 0
    assert command_line.main([*build, "--conditions", "unmodified"]) == 0
    assert command_line.main(["simulate", requests, "-o", responses]) == 0
    assert command_line.main(["score", requests, responses, "-o", core]) == 0
    capsys.readouterr()
    assert command_line.main(["analyse", core, outcomes]) == 0
    shown = capsys.readouterr().out
    assert "symbolic.concentration" in shown and "symbolic.another_solution" in shown
    assert command_line.main(["build", "zebra", "gpt-oss-20b", "--design", "history", "-o", requests]) == 1
