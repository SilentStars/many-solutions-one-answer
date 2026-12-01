"""Prompts of the three colouring conditions."""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator

from ..core import Request, user
from .problems import Problem, load_problems

CONDITIONS = ("unmodified", "randomised", "cued")

DRAWS = 32       # requests per problem and condition
CUED_DRAWS = 8   # requests per cued solution

# Tokens allowed for a response and for the single retry after a truncated one.
# The pilot set these limits for each model.
ALLOWANCES = {
    "qwen3-1.7b": (14336, 16384),
    "olmo-3.1-32b": (3072, 4096),
    "gpt-oss-20b": (5120, 6144),
    "gpt-oss-120b": (5120, 6144),
    "qwen3-30b-a3b": (9216, 10240),
    "gemma-4-26b-a4b": (10240, 11264),
}

# This text, followed by the problem and the draw, seeds the random
# presentations. It is kept exactly as in the original runs.
PRESENTATION_KEY = "10000001|GC-"


def present(problem: Problem, condition: str, draw: int = 0, target: int | None = None) -> tuple[str, list[str]]:
    """The prompt of one request, and the solutions as they read in it.

    A randomised presentation renumbers the vertices, exchanges the colour
    letters and shuffles the edges. The solutions are renamed in the same way,
    so an answer can be looked up without mapping it back.
    """
    graph = problem.graph
    vertices, letters, edges = list(graph.vertices), list(graph.palette), list(graph.edges)
    if condition == "randomised":
        seed = f"{PRESENTATION_KEY}{problem.id}|{draw}"
        rng = random.Random(seed)
        rng.shuffle(vertices)
        rng.shuffle(letters)
        random.Random(f"{seed}|edge-order").shuffle(edges)
    elif condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    number = dict(zip(graph.vertices, vertices))  # vertex -> the number shown for it
    letter = dict(zip(graph.palette, letters))    # colour -> the letter shown for it
    precoloured = sorted((number[vertex], letter[colour]) for vertex, colour in problem.precoloured.items())
    lines = [
        "The Graph Coloring Problem asks for a proper coloring of a graph.",
        f"There are {graph.size} vertices and {len(graph.palette)} colors named {', '.join(graph.palette)}.",
        "Every edge joins two vertices that must receive different colors.",
        "Several colorings may satisfy all constraints. Give one valid coloring.",
        "The graph edges are:",
        *(f"Vertex {number[a]} is connected to vertex {number[b]}." for a, b in edges),
        *(f"Vertex {vertex} must be color {colour}." for vertex, colour in precoloured),
    ]
    if condition == "cued":
        vertex, colour = problem.cues[target]
        lines.append(f"Cue: Vertex {vertex} must be color {colour}.")
    lines += [
        "Label every vertex, including disconnected vertices.",
        "Return a mapping from vertex number to color letter inside <final_answer>.",
    ]
    shown = []
    for solution in problem.solutions:
        colour_of = {number[vertex]: letter[colour] for vertex, colour in zip(graph.vertices, solution)}
        shown.append("".join(colour_of[vertex] for vertex in graph.vertices))
    return "\n".join(lines), shown


def build_requests(
    model: str,
    conditions: Iterable[str] | None = None,
    problems: Iterable[Problem] | None = None,
    draws: int | None = None,
) -> Iterator[Request]:
    """Every request to ``model``: by problem, condition, cued solution and draw.

    By default these are the requests of the paper. The prompts are the same
    for all models. The predictions belong to the graph as it stands in the
    problem file, also when the presentation is randomised.
    """
    limits = dict(zip(("max_new_tokens", "retry_max_new_tokens"), ALLOWANCES.get(model, ())))
    for problem in load_problems() if problems is None else problems:
        for condition in conditions or CONDITIONS:
            cued = condition == "cued"
            for target in range(len(problem.solutions)) if cued else (None,):
                for draw in range(draws or (CUED_DRAWS if cued else DRAWS)):
                    prompt, solutions = present(problem, condition, draw, target)
                    key = {
                        "n_solutions": len(solutions),
                        "solutions": solutions,
                        "predictions": problem.predictions,
                    }
                    yield Request(
                        task="colouring",
                        model=model,
                        condition=condition,
                        problem=problem.id,
                        cluster=problem.id,
                        draw=draw,
                        messages=user(prompt),
                        key=key | {"target": target} if cued else key,
                        unit=f"target-{target}" if cued else "",
                        sampling=limits,
                    )
