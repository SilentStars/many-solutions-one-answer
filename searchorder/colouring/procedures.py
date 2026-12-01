"""Searches for proper colourings of a graph.

One search order lists every colouring, and a second solver checks the list.
Two further orders are the search procedures that the paper compares: each stops
at the first colouring it completes. A colouring is written with one letter per
vertex, so "ABAC" gives colour A to vertex 1 and colour C to vertex 4.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any


@dataclass(frozen=True)
class Graph:
    size: int                           # the vertices are numbered from 1 to size
    palette: str                        # the colours, for example "ABC"
    edges: tuple[tuple[int, int], ...]

    @property
    def vertices(self) -> range:
        return range(1, self.size + 1)

    @cached_property
    def neighbours(self) -> dict[int, set[int]]:
        neighbours: dict[int, set[int]] = {vertex: set() for vertex in self.vertices}
        for a, b in self.edges:
            neighbours[a].add(b)
            neighbours[b].add(a)
        return neighbours


def available(graph: Graph, colour: Mapping[int, str], vertex: int) -> list[str]:
    """The colours that no neighbour of the vertex has."""
    taken = {colour.get(neighbour) for neighbour in graph.neighbours[vertex]}
    return [letter for letter in graph.palette if letter not in taken]


def search(graph: Graph, given: Mapping[int, str], priority: Callable[[int, Mapping[int, str]], Any]) -> Iterator[str]:
    """Depth-first search for the proper colourings that keep the given colours.

    The next vertex is the uncoloured one with the lowest ``priority(vertex,
    colour)``, where ``colour`` holds the colours assigned so far. Colours are
    tried in alphabetical order, and the search goes back when none is left.
    """
    colour = dict(given)

    def visit() -> Iterator[str]:
        uncoloured = [vertex for vertex in graph.vertices if vertex not in colour]
        if not uncoloured:
            yield "".join(colour[vertex] for vertex in graph.vertices)
            return
        vertex = min(uncoloured, key=lambda v: priority(v, colour))
        for letter in available(graph, colour, vertex):
            colour[vertex] = letter
            yield from visit()
            del colour[vertex]

    return visit()


def colourings(graph: Graph, given: Mapping[int, str]) -> Iterator[str]:
    """Every proper colouring that keeps the given colours, in the order of the solution lists."""
    return search(graph, given, lambda v, colour: (len(available(graph, colour, v)), -len(graph.neighbours[v]), v))


def colourings_by_degree(graph: Graph, given: Mapping[int, str]) -> set[str]:
    """The same colourings from a second solver, used as a check.

    It takes the vertices in one fixed order and extends all partial colourings
    at once instead of following one at a time.
    """
    partial = [dict(given)]
    for vertex in sorted(graph.vertices, key=lambda v: -len(graph.neighbours[v])):
        partial = [
            colour | {vertex: letter}
            for colour in partial
            for letter in colour.get(vertex, graph.palette)
            if letter in available(graph, colour, vertex)
        ]
    return {"".join(colour[vertex] for vertex in graph.vertices) for colour in partial}


def static_mrv(graph: Graph, given: Mapping[int, str]) -> str:
    """Fewest available colours first.

    Vertices are ordered once, by the number of colours that their pre-coloured
    neighbours leave them. Ties go to the lower vertex number.
    """
    return next(search(graph, given, lambda v, _: (len(available(graph, given, v)), v)))


def degree_first(graph: Graph, given: Mapping[int, str]) -> str:
    """Vertices with the most neighbours first; ties go to the lower vertex number."""
    return next(search(graph, given, lambda v, _: (-len(graph.neighbours[v]), v)))
