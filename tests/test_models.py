"""Model settings, chat rendering and the extraction of the visible answer."""

from __future__ import annotations

import pytest

from searchorder.core import Request, user
from searchorder.generation import allowances, decoding
from searchorder.models import load_models, model, render_chat, visible_answer


def request(name: str, **changes) -> Request:
    fields = dict(task="symbolic", model=name, condition="unmodified", problem="b2-00", cluster="b2-00", draw=0,
                  messages=user("Hello"), key={"n_solutions": 2})
    return Request(**{**fields, **changes})


def test_models_are_pinned():
    for name, settings in load_models().items():
        assert len(settings["revision"]) == 40, name
        assert settings["group"] in ("main", "scale", "new", "stages")
    with pytest.raises(KeyError):
        model("unknown")


@pytest.mark.parametrize(("raw", "visible"), [
    ("FINAL: E1=V1", "FINAL: E1=V1"),                                                          # no reasoning section
    ("<think>first V2</think>FINAL: E1=V1<|im_end|>", "FINAL: E1=V1<|im_end|>"),               # Qwen, OLMo Think
    ("<think>never closed", None),
    ("<|channel|>analysis<|message|>hm<|end|><|start|>assistant<|channel|>final<|message|>Yes<|return|>", "Yes"),  # gpt-oss
    ("<|channel|>analysis<|message|>never closed", None),
    ("<|channel>thought\nhm<channel|>Yes", "Yes"),                                             # Gemma
])
def test_visible_answer(raw: str, visible: str | None):
    assert visible_answer(raw) == visible


class Template:
    """Stands in for a tokenizer and shows which arguments reach the chat template."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **controls):
        date = "Current date: 2030-01-01\n" if "reasoning_effort" in controls else ""
        return f"{date}{controls}{messages[-1]['content']}<|start|>assistant"


def test_render_chat():
    text = render_chat(Template(), user("Hi"), "qwen3-1.7b")
    assert text.startswith("{'enable_thinking': True}Hi")
    assert "'enable_thinking': False" in render_chat(Template(), user("Hi"), "qwen3-1.7b", options={"reasoning": False})
    text = render_chat(Template(), user("Hi"), "gpt-oss-20b", date="2026-11-12", options={"reasoning_effort": "low"}, prefill="FINAL:")
    assert text == "Current date: 2026-11-12\n{'reasoning_effort': 'low'}Hi<|start|>assistantFINAL:"
    text = render_chat(Template(), user("Hi"), "gpt-oss-20b", date="2026-11-12", options={"reasoning": False})
    assert text.endswith("<|channel|>final<|message|>")  # reasoning is skipped


def test_decoding_and_allowances():
    assert decoding(request("qwen3-1.7b")) == {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    assert decoding(request("olmo-3.1-32b")) == {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}
    assert decoding(request("olmo-3.1-32b", sampling={"temperature": 1.5}))["temperature"] == 1.5
    assert allowances(request("qwen3-1.7b"), prompt_tokens=300) == (16384, 32768)
    assert allowances(request("qwen3-1.7b"), prompt_tokens=9000) == (16384, 40960 - 9000)  # never beyond the context
    assert allowances(request("olmo-3-7b-think-sft"), prompt_tokens=300) == (32768, 65536 - 300)
    assert allowances(request("qwen3-1.7b"), prompt_tokens=30000) == (40960 - 30000, None)
    at_once = request("gpt-oss-20b", prefill="FINAL: E1=", sampling={"reasoning": False})
    assert allowances(at_once, prompt_tokens=300) == (48, None)


def test_requests_survive_a_file():
    original = request("gemma-4-26b-a4b", unit="target-1", sampling={"temperature": 0.7})
    row = original.to_json()
    assert row["request_id"] == "symbolic/gemma-4-26b-a4b/unmodified/b2-00:target-1/0"
    assert Request.from_json(row) == original and Request.from_json(row).seed == row["seed"]
