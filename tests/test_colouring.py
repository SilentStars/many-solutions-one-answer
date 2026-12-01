"""Graph colouring: the prompts of the original runs, and one small graph worked by hand."""

from __future__ import annotations

import hashlib
import json
import re
from itertools import product
from pathlib import Path

import pytest

from searchorder import colouring
from searchorder.colouring.problems import derive, parse
from searchorder.colouring.procedures import Graph, colourings, colourings_by_degree, degree_first, static_mrv
from searchorder.colouring.reader import second_reading, stated_colouring

GOLDEN = json.loads((Path(__file__).parent / "golden" / "colouring.json").read_text(encoding="utf-8"))

# A triangle (1, 2, 3) with vertex 4 attached to vertex 2.
GRAPH = Graph(4, "ABC", ((1, 2), (1, 3), (2, 3), (2, 4)))


@pytest.fixture(scope="module")
def problem():
    return derive("example", GRAPH)


def proper(graph, given):
    """Every proper colouring, by trying all of them."""
    return {
        "".join(letters) for letters in product(graph.palette, repeat=graph.size)
        if all(letters[a - 1] != letters[b - 1] for a, b in graph.edges)
        and all(letters[vertex - 1] == colour for vertex, colour in given.items())
    }


def test_prompts_are_those_of_the_original_runs():
    hashes = {condition: hashlib.sha256() for condition in colouring.CONDITIONS}
    counts = dict.fromkeys(colouring.CONDITIONS, 0)
    for request in colouring.build_requests("gpt-oss-20b"):
        counts[request.condition] += 1
        hashes[request.condition].update(request.prompt.encode("utf-8") + b"\0")
    found = {name: {"prompts": counts[name], "sha256": hashes[name].hexdigest()} for name in hashes}
    assert found == GOLDEN["conditions"]


def test_solvers_and_procedures_on_a_small_graph():
    given = {3: "A"}
    assert list(colourings(GRAPH, given)) == ["CBAA", "CBAC", "BCAA", "BCAB"]
    assert proper(GRAPH, given) == colourings_by_degree(GRAPH, given) == set(colourings(GRAPH, given))
    # Vertices 1 and 2 have two colours left and vertex 4 has three. Static MRV starts with
    # vertex 1 (the lower number) and gives it B. Vertex 2 must then be C, and vertex 4 can be A.
    assert static_mrv(GRAPH, given) == "BCAA"
    # Vertex 2 has the most neighbours, so degree-first colours it first and gives it B.
    assert degree_first(GRAPH, given) == "CBAA"


def test_vertices_are_precoloured_until_few_colourings_remain(problem):
    assert problem.precoloured == {3: "C", 4: "C"}
    assert problem.solutions == ("BACC", "ABCC")
    assert problem.predictions == {"static_mrv": 1, "degree_first": 0} and problem.procedures_differ
    assert problem.cues == ((1, "B"), (1, "A"))  # the colour of vertex 1 tells the two solutions apart


def test_graphs_are_read_from_benchmark_files(tmp_path):
    path = tmp_path / "synthesized_data_GCP_0.txt"
    path.write_text(
        "c This is a generated graph with chromatic number 3\np edge 4 4\ne 1 2\ne 1 3\ne 2 3\ne 2 4\n\n"
        "c This is a generated graph with chromatic number 2\np edge 3 2\ne 1 2\ne 2 3\n"
    )
    assert dict(parse(path)) == {
        "synthesized_data_GCP_0:00": GRAPH, "synthesized_data_GCP_0:01": Graph(3, "AB", ((1, 2), (2, 3)))}


def test_shipped_problems_agree_with_both_solvers():
    main, pilot = colouring.load_problems(), colouring.load_problems("pilot")
    assert (len(main), len(pilot), len({p.id for p in main + pilot})) == (48, 8, 56)
    assert sum(p.procedures_differ for p in main) == 46
    for problem in main + pilot:
        assert 2 <= len(problem.solutions) <= 6
        assert problem.solutions == tuple(colourings(problem.graph, problem.precoloured))
        assert set(problem.solutions) == colourings_by_degree(problem.graph, problem.precoloured)
        for i, (vertex, letter) in enumerate(problem.cues):  # each cue fits one solution only
            assert [j for j, solution in enumerate(problem.solutions) if solution[vertex - 1] == letter] == [i]


def test_solutions_are_renamed_like_the_randomised_prompt():
    for request in colouring.build_requests("gpt-oss-20b", ["unmodified", "randomised"], draws=2):
        size, palette = re.search(r"There are (\d+) vertices and \d+ colors named (.+)\.", request.prompt).groups()
        edges = re.findall(r"Vertex (\d+) is connected to vertex (\d+)\.", request.prompt)
        given = re.findall(r"Vertex (\d+) must be color ([A-Z])\.", request.prompt)
        shown = Graph(int(size), palette.replace(", ", ""), tuple((int(a), int(b)) for a, b in edges))
        found = colourings(shown, {int(vertex): letter for vertex, letter in given})
        assert set(found) == set(request.key["solutions"])


@pytest.mark.parametrize(("text", "status", "solution"), [
    ('<final_answer>{1: "B", 2: "A", 3: "C", 4: "C"}</final_answer>', "valid", 0),
    ('<final_answer>\n{"1": "a", "2": "b", "3": "c", "4": "c"}\n</final_answer>', "valid", 1),
    ("<final_answer>1: B, 2: A, 3: C, 4: C</final_answer> or <final_answer>1: A, 2: B, 3: C, 4: C</final_answer>",
     "valid", 1),                                                              # the last answer counts
    ("Vertex 1 -> A\nVertex 2 -> B\nVertex 3 -> C\nVertex 4 -> C", "valid", 1),  # without tags
    ('<final_answer>{1: "B", 2: "B", 3: "C", 4: "C"}</final_answer>', "invalid", None),   # vertices 1 and 2 are joined
    ('<final_answer>{1: "B", 2: "A", 3: "C"}</final_answer>', "unparsed", None),          # vertex 4 is missing
    ("<final_answer>1: A, 1: B, 2: A, 3: C, 4: C</final_answer>", "unparsed", None),      # vertex 1 has two colours
    ("The graph cannot be colored.", "unparsed", None),
    (None, "unparsed", None),                                                             # no visible answer
])
def test_reader(problem, text, status, solution):
    request = next(colouring.build_requests("gpt-oss-20b", ["unmodified"], [problem]))
    reading = colouring.read(text, request)
    assert (reading.status, reading.solution) == (status, solution)


def test_answers_to_randomised_prompts_are_looked_up_as_shown(problem):
    request = next(colouring.build_requests("gpt-oss-20b", ["randomised"], [problem]))
    # This draw shows vertices 1, 2, 3, 4 as 4, 3, 1, 2 and colours A, B, C as B, C, A. The first
    # solution, "BACC", thus reads: vertex 4 is C, vertex 3 is B, vertices 1 and 2 are A.
    assert "Vertex 1 must be color A.\nVertex 2 must be color A." in request.prompt
    assert request.key["solutions"] == ["AABC", "AACB"]
    assert colouring.read("<final_answer>1: A, 2: A, 3: B, 4: C</final_answer>", request).solution == 0


def test_second_reader_also_reads_sentences():
    text = "Vertex 1 is color B. Vertex 2 is color A."
    assert stated_colouring(text, 2) is None
    assert second_reading(text, 2) == ("B", "A")
    assert second_reading("1: B, 2: A", 2) == stated_colouring("1: B, 2: A", 2) == ("B", "A")


def outcomes(problem, answers):
    """Scored outcomes of four requests per condition. An answer is a solution, or ``None`` if invalid."""
    for request in colouring.build_requests("example-model", answers, [problem], draws=4):
        given = answers[request.condition]
        solution = (given[request.key["target"]] if request.condition == "cued" else given)[request.draw]
        yield {
            "task": "colouring", "model": request.model, "condition": request.condition, "problem": request.problem,
            "unit": request.unit, "cluster": request.cluster, "draw": request.draw, **request.key,
            "status": "invalid" if solution is None else "valid", "solution": solution,
        }


def test_values_of_the_tests(problem):
    rows = list(outcomes(problem, {
        "unmodified": [1, 1, 1, 0],
        "randomised": [0, 1, None, 1],
        "cued": [[0, None, 0, 0], [1, 1, 1, 1]],
    }))
    found = {(test, component): values[0].value for test in colouring.TESTS
             for component, values in colouring.test_values(test, rows, "example-model").items()}
    # Breadth is 16/20 for the counts (1, 3) and 9/10 for (1, 2).
    assert found == pytest.approx({
        ("concentration", "value"): 3 / 4 - 11 / 16,         # 11/16 is expected for four uniform draws from two
        ("static_mrv_vs_degree", "value"): 3 / 4 - 1 / 4,    # static MRV reaches solution 1, degree-first solution 0
        ("cued_success", "value"): 3 / 4 - 1,                # solution 0 against the default, solution 1
        ("randomised", "breadth"): 9 / 10 - 16 / 20,
        ("randomised", "validity"): 3 / 4 - 1,
    })


def test_graphs_on_which_the_procedures_agree_do_not_compare_them():
    agree = [p for p in colouring.load_problems() if not p.procedures_differ]
    assert len(agree) == 2
    rows = list(outcomes(agree[0], {"unmodified": [0, 0, 0, 1]}))
    assert colouring.test_values("static_mrv_vs_degree", rows, "example-model") == {"value": []}
