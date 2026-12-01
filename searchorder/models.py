"""Model settings, chat rendering and extraction of the visible answer."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"


@lru_cache(maxsize=None)
def load_models() -> dict[str, dict[str, Any]]:
    """All model settings, keyed by the short model id."""
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def model(name: str) -> dict[str, Any]:
    try:
        return load_models()[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; choose from {', '.join(load_models())}") from None


def render_chat(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    name: str,
    *,
    options: Mapping[str, Any] | None = None,
    prefill: str | None = None,
    date: str | None = None,
) -> str:
    """Render a conversation with the model's own chat template.

    No system message is added; templates that supply a default one keep it.
    ``options`` can switch reasoning off (``{"reasoning": False}``) or set
    ``reasoning_effort``. The gpt-oss template writes the current date into its
    system message, and ``date`` fixes it so that every request of an experiment
    has the same one.
    """
    config = model(name)
    options = dict(options or {})
    reasoning = options.pop("reasoning", True)
    controls = {**config["template"], **options}
    if config["reasoning"] in ("think", "gemma") and "enable_thinking" in controls and not reasoning:
        controls["enable_thinking"] = False
    text = tokenizer.apply_chat_template(
        [dict(m) for m in messages], tokenize=False, add_generation_prompt=True, **controls
    )
    if date is not None and config["reasoning"] == "harmony":
        text, replaced = re.subn(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {date}", text)
        if replaced != 1:
            raise ValueError("expected exactly one date in the chat template")
    if config["reasoning"] == "harmony" and not reasoning:
        opening = "<|start|>assistant"
        if not text.endswith(opening):
            raise ValueError("unexpected end of the gpt-oss prompt")
        text += "<|channel|>final<|message|>"
    return text + (prefill or "")


_HARMONY_FINAL = re.compile(r"<\|channel\|?>final", re.I)
_THOUGHT = re.compile(r"<\|channel\|?>thought", re.I)
_BOUNDARY = re.compile(r"<\|channel\|?>|<channel\|>", re.I)
_CLOSED = re.compile(r"</think>|<\|(?:think_end|/think)\|>|<channel\|>|<\|end\|>", re.I)
_OPEN = re.compile(r"<think(?:\s[^>]*)?>|<\|think\|>|<\|channel\|>analysis", re.I)
_END = re.compile(r"<\|(?:return|end)\|>", re.I)


def visible_answer(raw: str) -> str | None:
    """The part of a raw model output that follows the reasoning.

    ``raw`` is decoded with special tokens kept. Returns ``None`` if the output
    ends inside its reasoning section. An output without reasoning markers is
    returned unchanged.
    """

    def until_end(start: int) -> str:
        end = _END.search(raw, start)
        return raw[start : end.start()] if end else raw[start:]

    final = list(_HARMONY_FINAL.finditer(raw))
    if final:
        message = re.compile(r"<\|message\|>", re.I).search(raw, final[-1].end())
        return until_end(message.end() if message else final[-1].end())
    thought = list(_THOUGHT.finditer(raw))
    if thought:
        boundary = list(_BOUNDARY.finditer(raw, thought[-1].end()))
        return until_end(boundary[-1].end()) if boundary else None
    closed = list(_CLOSED.finditer(raw))
    if closed:
        return raw[closed[-1].end() :]
    return None if _OPEN.search(raw) else raw
