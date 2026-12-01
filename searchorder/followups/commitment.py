"""After how much of its reasoning has a model settled on its answer?

We take 24 valid responses of a model to the unmodified Symbolic prompt, one for each of 12 problems with four and 12
with six solutions. We cut the reasoning of each response after 10%, 20%, ..., 90% of its tokens and let the model
continue 16 times from every cut. The commitment at a cut is the share of these continuations that end with the
solution of the complete response.

The reasoning is the thinking of Qwen3-1.7B and the analysis channel of gpt-oss-20b. OLMo does not mark its
reasoning, so we take its response up to the line with the final answer.

The first requests are those of the core condition ``unmodified``, so existing responses to them can be used. The
other requests, under the condition ``continued``, can be built once all of these responses exist, because the choice
of the 24 responses depends on them. Building them needs the tokenizer of the model.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from ..core import Request
from ..generation import load_tokenizer
from ..models import model as settings
from ..symbolic.problems import Problem, load_problems
from .reader import read_output
from .variants import core_requests

PROBLEMS = {4: 12, 6: 12}         # by number of solutions
CUTS = tuple(range(10, 100, 10))  # in percent of the tokens
CONTINUATIONS = 16
ORDER_KEY = "v050-M5|{problem}"   # hashed to order the problems, with their names of that time

# The reasoning in a complete output, for each way in which a model marks it.
REASONING = {
    "think": r"<think>(.*?)</think>",
    "harmony": r"<\|channel\|>analysis<\|message\|>(.*?)<\|(?:end|return)\|>",
    "none": r"\A(.*?)^\s*(?:\*\*)?FINAL(?:\*\*)?\s*:",
}


def reasoning(output: str, model: str) -> tuple[int, int] | None:
    """Where the reasoning of a complete output starts and ends, or ``None`` if the marks are missing."""
    match = re.search(REASONING[settings(model)["reasoning"]], output, re.I | re.M | re.S)
    return match.span(1) if match else None


def beginnings(output: str, model: str) -> dict[int, str]:
    """The text of the output up to each cut. The original runs cut the saved tokens; we tokenise the text again."""
    tokenizer = load_tokenizer(model)
    tokens = tokenizer(output, add_special_tokens=False)["input_ids"]

    def length(number: int) -> int:
        """The length of the text of the first tokens."""
        return len(tokenizer.decode(tokens[:number], skip_special_tokens=False))

    # How many tokens lie entirely before the start and before the end of the reasoning.
    start, end = (bisect_right(range(len(tokens) + 1), place, key=length) - 1 for place in reasoning(output, model))
    return {cut: output[: length(start + (end - start) * cut // 100)] for cut in CUTS}


def commitment(
    task: str, model: str, problems: Iterable[Problem] | None, draws: int | None, earlier: Mapping[str, str | None]
) -> Iterator[Request]:
    """As in ``conversations.history``, the scoring key names the solution of the complete response "earlier_answer"."""
    problems = [problem for problem in problems or load_problems() if problem.n_solutions in PROBLEMS]
    problems.sort(key=lambda p: hashlib.sha256(ORDER_KEY.format(problem=p.hashed_name).encode()).hexdigest())
    chosen = Counter()
    for problem in problems:
        requests = list(core_requests(task, model, "unmodified", [problem]))
        yield from requests
        if chosen[problem.n_solutions] == PROBLEMS[problem.n_solutions]:
            continue
        for request in requests:
            output = earlier.get(request.request_id)  # None also if it was cut off by the token limit
            if output is None or not reasoning(output, model):
                continue
            request = replace(request, condition="continued")
            solution = read_output(output, request).solution
            if solution is not None:
                chosen[problem.n_solutions] += 1
                key = {**request.key, "predictions": {"earlier_answer": solution}}
                for cut, text in beginnings(output, model).items():
                    for draw in range(draws or CONTINUATIONS):
                        yield replace(request, unit=f"cut-{cut}", draw=draw, prefill=text, key=key)
                break


def by_cut(outcomes: Iterable[Mapping[str, Any]]) -> dict[tuple[str, int, int], list[float]]:
    """The commitment in each problem, by model, number of solutions and cut in percent."""
    agree: dict[tuple, list[bool]] = defaultdict(list)
    for row in outcomes:
        if row["condition"] == "continued":
            cut, same = int(row["unit"].removeprefix("cut-")), row["solution"] == row["predictions"]["earlier_answer"]
            agree[row["model"], row["n_solutions"], cut, row["problem"]].append(same)
    found: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    for (model, solutions, cut, _), answers in sorted(agree.items()):
        found[model, solutions, cut].append(float(np.mean(answers)))
    return dict(found)
