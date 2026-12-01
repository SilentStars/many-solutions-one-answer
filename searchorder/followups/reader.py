"""Reads the responses of the follow-up designs with the readers of the two tasks.

Two formats differ from those of the core conditions. An output of Verbalized Sampling states five responses, of
which we draw one. And if the start of a response was given, the response is only complete together with it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import replace

from ..core import Reading, Request
from ..models import visible_answer
from ..symbolic.problems import HASHED_NAMES
from ..symbolic.reader import READS_WHOLE_OUTPUT
from ..symbolic.reader import read as read_symbolic
from ..zebra.reader import read as read_zebra
from .components import HASHED_MODELS

# The token that ends a response stays attached to its text.
END_TOKENS = {
    "qwen3-1.7b": "<|im_end|>", "olmo-3.1-32b": "<|endoftext|>",
    "gpt-oss-20b": "<|return|>", "gpt-oss-120b": "<|return|>",
}
# The core has two readers for Symbolic, see ``symbolic/reader.py``. The conditions whose names start in this way
# were read with the first one, and all others with the second, simpler one.
FIRST_READER = ("answer_only", "history", "same_prompt", "continued")
# The text that is hashed to draw one of the five responses, with the names of that time for models and problems.
CHOICE_KEY = "v1.0.0|SB|main|{model}|VS|{problem}|{draw}|first|VS-primary"


def without_end_token(text: str, model: str) -> str:
    stripped, token = text.rstrip(), END_TOKENS.get(model)
    return stripped.removesuffix(token) if token and stripped.endswith(token) else text


def chosen_response(text: str, request: Request) -> str | None:
    """One of the five stated responses, or ``None`` if the output does not have the requested format.

    The draw is in proportion to the stated probabilities. It is uniform if they are all zero or if one of them is
    not a number between 0 and 1.
    """
    text = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I))
    text = text[text.find("{") :] if "{" in text else ""
    try:
        output, end = json.JSONDecoder().raw_decode(text)
        responses = [(response["text"], response.get("probability")) for response in output["responses"]]
    except (ValueError, KeyError, TypeError):
        return None
    texts, weights = [text for text, _ in responses], [weight for _, weight in responses]
    if text[end:].strip() or len(texts) != 5 or not all(isinstance(text, str) and text.strip() for text in texts):
        return None
    name = HASHED_NAMES["main"][1] + request.problem if request.task == "symbolic" else request.problem
    key = CHOICE_KEY.format(model=HASHED_MODELS[request.model], problem=name, draw=request.draw)
    rng = random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big"))
    usable = all(type(weight) in (int, float) and 0 <= weight <= 1 for weight in weights) and sum(weights) > 0
    return rng.choices(texts, weights)[0] if usable else texts[rng.randrange(5)]


def read(text: str | None, request: Request) -> Reading:
    """The reading of one response.

    As in the core, ``text`` is the visible answer, or the whole output for the models in ``READS_WHOLE_OUTPUT``.
    An answer that was cut off after its prefilled start is read as well: it has no retry.
    """
    text = text or ""
    if request.answers_at_once and request.prefill.casefold() not in text.casefold():
        text = request.prefill + text
    if request.condition.startswith(FIRST_READER):
        return read_symbolic(text, request)
    text = without_end_token(text, request.model)
    if request.condition == "verbalized_sampling":
        text = chosen_response(text, request)
        if text is None:
            return Reading("unparsed", detail="not five responses in the requested format")
    if request.task == "zebra":
        return read_zebra(text, request)
    # The core takes its second reader for renamed entities, so this field selects it.
    return read_symbolic(text, replace(request, key={**request.key, "entities_renamed": True}))


def read_output(output: str, request: Request) -> Reading:
    """The reading of a complete model output, as ``generation.py`` writes it."""
    if request.prefill and not request.answers_at_once:  # the output continues an earlier one
        output = request.prefill + output
    return read(output if request.model in READS_WHOLE_OUTPUT else visible_answer(output), request)
