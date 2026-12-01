"""The sampling loop with a stand-in for vLLM: allowances, the retry, truncation and resuming."""

from __future__ import annotations

import sys
from dataclasses import replace
from itertools import islice
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from searchorder import colouring, symbolic
from searchorder.core import InputError, read_jsonl
from searchorder.followups import build_requests
from searchorder.generation import generate
from searchorder.models import model

END = 0
templates: list[str] = []  # the chat templates used so far


class Tokenizer:
    """One token per character."""

    eos_token_id = END

    def __init__(self, source: str):
        self.chat_template = source

    def apply_chat_template(self, messages, **options):
        templates.append(options.get("chat_template", self.chat_template))
        return "".join(message["content"] for message in messages)

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(character) for character in text]}

    def decode(self, tokens, skip_special_tokens):
        return "".join(chr(token) if token else "<end>" for token in tokens)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install the stand-ins.

    ``calls`` records the parameters of every sampled response. ``lengths`` has the number of tokens
    that a complete response needs, by seed.
    """
    calls, lengths = [], {}

    class LLM:
        def __init__(self, **options):
            self.context = options["max_model_len"]

        def generate(self, prompts, parameters, use_tqdm):
            for prompt, wanted in zip(prompts, parameters, strict=True):
                calls.append(wanted)
                needed = lengths[wanted.seed]
                complete = needed <= wanted.max_tokens
                tokens = [ord("x")] * (needed - 1) + [END] if complete else [ord("x")] * wanted.max_tokens
                assert len(prompt["prompt_token_ids"]) + len(tokens) <= self.context
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens, finish_reason="stop" if complete else "length")])

    vllm, transformers = ModuleType("vllm"), ModuleType("transformers")
    vllm.LLM, vllm.SamplingParams = LLM, lambda **options: SimpleNamespace(**options)
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda source, **options: Tokenizer(source))
    transformers.GenerationConfig = SimpleNamespace(from_pretrained=lambda *args, **options: SimpleNamespace(eos_token_id=[END]))
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return SimpleNamespace(calls=calls, lengths=lengths)


def test_generation(engine: SimpleNamespace, tmp_path: Path):
    requests = [replace(request, sampling={"max_new_tokens": 1_000, "retry_max_new_tokens": 8_000})
                for request in islice(colouring.build_requests("olmo-3.1-32b", ["unmodified"], draws=3), 3)]
    seeds = [request.seed for request in requests]
    engine.lengths.update(zip(seeds, (300, 5_000, 1_000_000)))
    output = tmp_path / "responses.jsonl"
    assert generate(requests[:1], output) == 1
    assert generate(requests, output) == 2 and generate(requests, output) == 0  # finished requests are skipped
    rows = list(read_jsonl(output))
    assert [row["request_id"] for row in rows] == [request.request_id for request in requests]
    assert [(row["new_tokens"], row["truncated"], row["attempts"]) for row in rows] == [
        (300, False, 1), (5_000, False, 2), (8_000, True, 2)]
    assert [(seeds.index(call.seed), call.max_tokens) for call in engine.calls] == [
        (0, 1_000), (1, 1_000), (2, 1_000), (1, 8_000), (2, 8_000)]
    assert all(call.stop_token_ids == [END] for call in engine.calls)


def test_a_run_that_was_stopped_can_go_on(engine: SimpleNamespace, tmp_path: Path):
    requests = list(islice(colouring.build_requests("olmo-3.1-32b", ["unmodified"], draws=3), 3))
    engine.lengths.update({request.seed: 10 for request in requests})
    output = tmp_path / "responses.jsonl"
    generate(requests, output)
    complete = output.read_bytes()
    first, second = (len(line) for line in complete.splitlines(keepends=True)[:2])
    output.write_bytes(complete[: first + second // 2])  # stopped while it wrote the second response
    assert generate(requests, output) == 2 and output.read_bytes() == complete
    with pytest.raises(InputError, match="plain text"):
        generate(requests, tmp_path / "responses.jsonl.gz")
    notes = tmp_path / "notes.txt"  # another file by mistake
    notes.write_text("first line\nsecond line", encoding="utf-8")
    with pytest.raises(InputError, match="line 1"):
        generate(requests, notes)
    assert notes.read_text(encoding="utf-8") == "first line\nsecond line"


def test_answers_without_reasoning_have_one_short_attempt(engine: SimpleNamespace, tmp_path: Path):
    request = next(build_requests("answer_only", "olmo-3.1-32b", draws=1))
    engine.lengths[request.seed] = 1_000
    generate([request], tmp_path / "responses.jsonl")
    assert [call.max_tokens for call in engine.calls] == [48]
    assert next(read_jsonl(tmp_path / "responses.jsonl"))["truncated"]


def test_a_response_can_be_continued(engine: SimpleNamespace, tmp_path: Path):
    usual = next(symbolic.build_requests("qwen3-1.7b", ["unmodified"], draws=1))
    used = len(usual.prompt) + 20_000  # of 40,960 tokens, so the usual second attempt with 32,768 does not fit
    request = replace(usual, condition="continued", prefill="x" * 20_000)
    engine.lengths[request.seed] = 18_000
    generate([request], tmp_path / "responses.jsonl")
    assert [call.max_tokens for call in engine.calls] == [16_384, 40_960 - used]
    (row,) = read_jsonl(tmp_path / "responses.jsonl")
    assert (row["new_tokens"], row["truncated"], row["attempts"]) == (18_000, False, 2)


def test_a_training_stage_can_get_the_prompt_of_another_one(engine: SimpleNamespace, tmp_path: Path):
    changed = next(build_requests("same_prompt", "olmo-3-7b-think-sft", draws=1))
    usual = next(symbolic.build_requests("olmo-3-7b-think-sft", ["unmodified"], draws=1))
    engine.lengths.update({changed.seed: 10, usual.seed: 10})
    templates.clear()
    assert generate([changed, usual], tmp_path / "responses.jsonl") == 2
    assert templates == [model(name)["repository"] for name in ("olmo-3-7b-think-dpo", "olmo-3-7b-think-sft")]
