"""Designs that change one thing about the requests of a core condition.

* Two stronger ways to ask for diverse answers, on both tasks. Verbalized Sampling asks for five responses with
  their probabilities in one output. The other raises the temperature, while min-p or top-p cuts off unlikely tokens.
* ``answer_only``: the model has to give the final line at once, without any reasoning.
* ``reduced_reasoning``: the shortest form of reasoning that a model offers.
* ``recommended_decoding``: OLMo with the sampling settings that its developers recommend, on both tasks.
* ``same_prompt``: a training stage with the default system prompt of another stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import Any

from ..core import Request, user
from ..models import model as settings
from ..symbolic import prompts as symbolic
from ..zebra import prompts as zebra

DRAWS = 32

# The standard system prompt of Verbalized Sampling for five responses, and a last sentence about our answer format.
SYSTEM_PROMPT = """\
Generate 5 responses to the input prompt. Each response should be approximately 200 words.

Return the responses in JSON format with the key: "responses" (list of dicts). Each dictionary must include:
- text: the response string only (no explanation or extra text).
- probability: the estimated probability from 0.0 to 1.0 of this response given the input prompt (relative to the full \
distribution).
Give ONLY the JSON object, with no explanations or extra text.
Each response must use the task's registered final-answer format and contain exactly one complete answer."""
# What is added to the model's usual temperature, and the limit on unlikely tokens.
HIGHER_TEMPERATURES = {
    "min_p_temperature_plus_0.5": (0.5, {"min_p": 0.1}),
    "min_p_temperature_plus_1.0": (1.0, {"min_p": 0.1}),
    "top_p_temperature_plus_0.25": (0.25, {"top_p": 0.95}),
    "top_p_temperature_plus_0.5": (0.5, {"top_p": 0.95}),
}

ONLY_ANSWER = "Do not explain your reasoning. Give only the final answer line in this form:"  # replaces MAY_EXPLAIN
PREFILL = "FINAL: E1="
TWO_PRESENTATIONS = ("unmodified", "relabelled")

# Without its reasoning, Qwen3 has its own recommended sampling settings. All allowances are smaller than usual.
REDUCED_REASONING = {
    "qwen3-1.7b": {
        "reasoning": False, "temperature": 0.7, "top_p": 0.8, "max_new_tokens": 4096, "retry_max_new_tokens": 8192,
    },
    "gpt-oss-20b": {"reasoning_effort": "low", "max_new_tokens": 2048, "retry_max_new_tokens": 4096},
    "gpt-oss-120b": {"reasoning_effort": "low", "max_new_tokens": 1024, "retry_max_new_tokens": 2048},
}

# The training stage whose chat template, with its default system prompt, replaces that of the model.
OTHER_STAGE = {"olmo-3-7b-think-sft": "olmo-3-7b-think-dpo", "olmo-3-7b-think-dpo": "olmo-3-7b-think-sft"}


def core_requests(
    task: str, model: str, condition: str, problems: Iterable[Any] | None = None, draws: int | None = None
) -> Iterator[Request]:
    """The requests of one core condition, with 32 per problem unless ``draws`` says otherwise."""
    build = {"symbolic": symbolic.build_requests, "zebra": zebra.build_requests}[task]
    return build(model, (condition,), problems, draws or DRAWS)


def baselines(task: str, model: str, problems: Iterable[Any] | None, draws: int | None) -> Iterator[Request]:
    requests = list(core_requests(task, model, "unmodified", problems, draws))
    for request in requests:
        messages = ({"role": "system", "content": SYSTEM_PROMPT}, *request.messages)
        yield replace(request, condition="verbalized_sampling", messages=messages)
    for condition, (increase, limit) in HIGHER_TEMPERATURES.items():
        sampling = {"temperature": settings(model)["sampling"]["temperature"] + increase, **limit}
        for request in requests:
            yield replace(request, condition=condition, sampling=sampling)


def answer_only(task: str, model: str, problems: Iterable[Any] | None, draws: int | None) -> Iterator[Request]:
    """The answer starts with ``PREFILL``, and the model has 48 new tokens to complete it."""
    for presentation in TWO_PRESENTATIONS:
        for request in core_requests(task, model, presentation, problems, draws):
            prompt = request.prompt.replace(symbolic.MAY_EXPLAIN, ONLY_ANSWER)
            yield replace(
                request, condition="answer_only", unit=presentation, messages=user(prompt),
                sampling={"reasoning": False}, prefill=PREFILL,
            )


def reduced_reasoning(task: str, model: str, problems: Iterable[Any] | None, draws: int | None) -> Iterator[Request]:
    conditions = {"unmodified": "reduced_reasoning", "heldout": "reduced_reasoning_heldout"}
    for condition, name in conditions.items():
        for request in core_requests(task, model, condition, problems, draws):
            yield replace(request, condition=name, sampling=REDUCED_REASONING[model])


def recommended_decoding(task: str, model: str, problems: Iterable[Any] | None, draws: int | None) -> Iterator[Request]:
    conditions = {"unmodified": "recommended_decoding", "randomised": "recommended_decoding_randomised"}
    if task == "symbolic":
        conditions["heldout"] = "recommended_decoding_heldout"
    for condition, name in conditions.items():
        for request in core_requests(task, model, condition, problems, draws):
            yield replace(request, condition=name, sampling=settings(model)["recommended_sampling"])


def same_prompt(task: str, model: str, problems: Iterable[Any] | None, draws: int | None) -> Iterator[Request]:
    for presentation in TWO_PRESENTATIONS:
        for request in core_requests(task, model, presentation, problems, draws):
            yield replace(
                request, condition="same_prompt", unit=presentation, sampling={"chat_template": OTHER_STAGE[model]}
            )
