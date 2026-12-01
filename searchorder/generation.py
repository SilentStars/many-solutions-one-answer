"""Sample responses with vLLM (needs a GPU; the only module that does).

The settings are those of the paper: vLLM 0.19.1, one pinned model revision and the
model's own chat template. A response that stops at its new-token allowance without an
end-of-text token is requested once more with the same seed and the larger retry
allowance, and the second response is the one that counts.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from .core import InputError, Request, read_jsonl
from .models import model, render_chat

# The gpt-oss chat template prints the current date in its system message. It was fixed within
# each experiment, to a day between 2 and 23 November 2026, so that all its requests saw the same prompt.
TEMPLATE_DATE = "2026-11-12"
ANSWER_ONLY_TOKENS = 48


def allowances(request: Request, prompt_tokens: int) -> tuple[int, int | None]:
    """New-token allowance of the first attempt and of the retry (``None``: no retry)."""
    if request.answers_at_once:
        return ANSWER_ONLY_TOKENS, None
    config = model(request.model)
    left = config["context"] - prompt_tokens
    first = min(int(request.sampling.get("max_new_tokens", config["max_new_tokens"])), left)
    retry = request.sampling.get("retry_max_new_tokens", config["retry_max_new_tokens"])
    retry = left if retry == "context" else min(int(retry), left)
    return first, retry if retry > first else None


def decoding(request: Request) -> dict[str, Any]:
    """Sampling parameters of a request: the model's defaults and the condition's overrides."""
    settings = {**model(request.model)["sampling"], **request.sampling}
    return {
        "temperature": float(settings["temperature"]),
        "top_p": float(settings.get("top_p", 1.0)),
        "top_k": int(settings.get("top_k", -1)),
        "min_p": float(settings.get("min_p", 0.0)),
    }


@lru_cache(maxsize=None)
def load_tokenizer(name: str) -> Any:
    """The tokenizer of a model, in the pinned revision. It also holds the chat template."""
    from transformers import AutoTokenizer

    config = model(name)
    return AutoTokenizer.from_pretrained(
        config["repository"], revision=config["revision"], use_fast=True, trust_remote_code=False
    )


class Sampler:
    """One model loaded in vLLM."""

    def __init__(self, name: str, requests: Sequence[Request], *, date: str = TEMPLATE_DATE, **engine_options: Any) -> None:
        import vllm
        from transformers import GenerationConfig

        config = model(name)
        self.tokenizer = load_tokenizer(name)
        end = GenerationConfig.from_pretrained(config["repository"], revision=config["revision"]).eos_token_id
        end = list(end) if isinstance(end, (list, tuple)) else [end]
        self.end_of_text = [t for t in dict.fromkeys([*end, self.tokenizer.eos_token_id]) if t is not None]
        self.prompts = {r.request_id: self._tokenise(r, date) for r in requests}
        needed = 0
        for r in requests:
            length = len(self.prompts[r.request_id])
            first, retry = allowances(r, length)
            needed = max(needed, length + (retry or first))
        if config["reasoning"] == "gemma":
            engine_options.setdefault("limit_mm_per_prompt", {"image": 0})
        self.engine = vllm.LLM(
            model=config["repository"], revision=config["revision"], tokenizer_revision=config["revision"],
            trust_remote_code=False, max_model_len=needed, generation_config="vllm", tensor_parallel_size=1,
            **engine_options,
        )

    def _tokenise(self, request: Request, date: str) -> list[int]:
        options = {k: v for k, v in request.sampling.items() if k in ("reasoning", "reasoning_effort")}
        if "chat_template" in request.sampling:
            options["chat_template"] = load_tokenizer(request.sampling["chat_template"]).chat_template
        text = render_chat(self.tokenizer, request.messages, request.model, options=options, date=date)
        parts = [text + request.prefill] if request.answers_at_once else [text, request.prefill or ""]
        return [token for part in parts for token in self.tokenizer(part, add_special_tokens=False)["input_ids"]]

    def _attempt(self, requests: Sequence[Request], limits: Sequence[int]) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        parameters = [
            SamplingParams(
                max_tokens=limit, seed=r.seed, stop_token_ids=self.end_of_text, skip_special_tokens=False, **decoding(r)
            )
            for r, limit in zip(requests, limits, strict=True)
        ]
        prompts = [{"prompt_token_ids": self.prompts[r.request_id]} for r in requests]
        rows = []
        for r, output in zip(requests, self.engine.generate(prompts, parameters, use_tqdm=False), strict=True):
            tokens = list(output.outputs[0].token_ids)
            rows.append({
                "request_id": r.request_id,
                "text": self.tokenizer.decode(tokens, skip_special_tokens=False),
                "new_tokens": len(tokens),
                "truncated": output.outputs[0].finish_reason == "length" and not set(tokens) & set(self.end_of_text),
            })
        return rows

    def sample(self, requests: Sequence[Request]) -> list[dict[str, Any]]:
        """One response per request, after at most one retry."""
        limits = [allowances(r, len(self.prompts[r.request_id])) for r in requests]
        rows = [{**row, "attempts": 1} for row in self._attempt(requests, [first for first, _ in limits])]
        again = [i for i, row in enumerate(rows) if row["truncated"] and limits[i][1] is not None]
        if again:
            for i, row in zip(again, self._attempt([requests[i] for i in again], [limits[i][1] for i in again])):
                rows[i] = {**row, "attempts": 2}
        return rows


def batches(items: Sequence[Request], size: int) -> Iterator[Sequence[Request]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def drop_incomplete_line(path: Path) -> None:
    """Remove the last line if it is a response without an end. A run that is stopped while it writes leaves one."""
    beginning = b'{"request_id": "'
    with path.open("rb+") as stream:
        start = 0
        for line in stream:
            if not line.endswith(b"\n") and line[: len(beginning)] == beginning[: len(line)]:
                stream.truncate(start)
                return
            start += len(line)


def generate(requests: Sequence[Request], output: str | Path, *, batch_size: int = 1024, date: str = TEMPLATE_DATE,
             **engine_options: Any) -> int:
    """Append responses to ``output`` and skip requests that it already holds."""
    names = {r.model for r in requests}
    if len(names) != 1:
        raise ValueError(f"one run serves one model, got {sorted(names)}")
    output = Path(output)
    if output.suffix == ".gz":
        raise InputError(f"{output}: responses are written as plain text, so name a .jsonl file")
    done = set()
    if output.exists():
        drop_incomplete_line(output)
        done = {row["request_id"] for row in read_jsonl(output, "request_id", "text")}
    pending = [r for r in requests if r.request_id not in done]
    if not pending:
        return 0
    sampler = Sampler(names.pop(), pending, date=date, **engine_options)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream:
        for batch in batches(pending, batch_size):
            for row in sampler.sample(batch):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    return len(pending)
