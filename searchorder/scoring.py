"""Turn raw responses into scored outcomes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from . import followups
from .analysis import task_module
from .core import Reading, Request
from .models import visible_answer

# Parts of the scoring key that the analyses use. The rest is only needed to read a response.
KEPT = ("n_solutions", "target", "predictions", "structural_class")


def outcome(request: Request, reading: Reading) -> dict[str, Any]:
    """One scored outcome: which solution, if any, a response gives."""
    return {
        "request_id": request.request_id,
        "task": request.task,
        "model": request.model,
        "condition": request.condition,
        "problem": request.problem,
        "unit": request.unit,
        "cluster": request.cluster,
        "draw": request.draw,
        "status": reading.status,
        "solution": reading.solution,
        **{name: request.key[name] for name in KEPT if name in request.key},
    }


def score(request: Request, text: str, truncated: bool = False) -> dict[str, Any]:
    """Score one raw response.

    A response cut off by the token limit is invalid, whatever it says. The exception is an answer without reasoning,
    which has no second attempt.
    """
    if truncated and not request.answers_at_once:
        return outcome(request, Reading("truncated"))
    if request.condition in followups.CONDITIONS:
        return outcome(request, followups.read_output(text, request))
    task = task_module(request.task)
    # A reader gets the visible answer, or for some models the whole output with its reasoning, as in the study.
    whole = request.model in getattr(task, "READS_WHOLE_OUTPUT", ())
    return outcome(request, task.read(text if whole else visible_answer(text), request))


def score_all(requests: Iterable[Request], responses: Iterable[Mapping[str, Any]]) -> Iterator[dict[str, Any]]:
    """Score the responses written by ``generation.generate``. A request without a response is an error."""
    by_id = {row["request_id"]: row for row in responses}
    for request in requests:
        if request.request_id not in by_id:
            raise ValueError(f"no response for {request.request_id}")
        row = by_id[request.request_id]
        yield score(request, row["text"], bool(row["truncated"]))
