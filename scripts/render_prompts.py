"""Write one example prompt for every task and condition to ``prompts/``.

    python scripts/render_prompts.py

All examples of a task show the same problem, so the files can be compared line by
line. ``python -m searchorder build`` writes all prompts of a model.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from searchorder import followups  # noqa: E402
from searchorder.analysis import task_module  # noqa: E402
from searchorder.core import TASKS, Request  # noqa: E402
from searchorder.models import load_models  # noqa: E402
from searchorder.simulate import simulate  # noqa: E402

# The problem in the examples of a task, if it is not the first one.
PREFERRED = {"symbolic": "b4-00"}


def examples(conditions: Iterable[str], build: Callable[[str, str], Iterable[Request]], task: str) -> dict[str, Request]:
    """The first request of every condition, for the example problem if it has the condition."""
    found: dict[str, Request] = {}
    for model in load_models():
        for condition in conditions:
            if condition in found:
                continue
            first = None
            for request in build(model, condition):
                first = first or request
                if request.problem == PREFERRED.get(task, request.problem):
                    first = request
                    break
            if first is not None:
                found[condition] = first
    return found


def core_requests(task: str, model: str, condition: str) -> Iterable[Request]:
    return task_module(task).build_requests(model, [condition], draws=1)


def followup_requests(name: str, model: str, condition: str) -> list[Request]:
    """The requests of a follow-up design on Symbolic, in conversations with the longest history first."""
    design = followups.DESIGNS[name]
    if model not in design.models:
        return []
    earlier: dict[str, str] = {}
    while True:
        requests = list(followups.build_requests(name, model, "symbolic", draws=1, earlier=earlier))
        new = [request for request in requests if request.request_id not in earlier]
        if not design.continues or not new:
            break
        # The simulated model continues the conversations, so that the examples contain no output of a real one.
        earlier |= {row["request_id"]: row["text"] for row in simulate(new)}
    requests = [request for request in requests if request.condition == condition]
    return sorted(requests, key=lambda request: -len(request.messages))


def shown(request: Request) -> str:
    """The prompt, or all messages with their roles if there is more than one."""
    if len(request.messages) == 1 and request.prefill is None:
        return request.prompt
    parts = [f"[{message['role']}]\n{message['content']}" for message in request.messages]
    if request.prefill is not None:
        parts.append(f"[assistant, continued by the model]\n{request.prefill}")
    return "\n\n".join(parts)


def write(path: Path, request: Request) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(shown(request) + "\n", encoding="utf-8")


def main() -> None:
    folder = ROOT / "prompts"
    index = [
        "# Example prompts", "",
        "One prompt for every task and condition, exactly as sent (each model adds only its own chat template).",
        "Written by `python scripts/render_prompts.py`.", "",
        "| Task | Condition | Problem | Solutions |", "|---|---|---|---:|",
    ]
    files: dict[str, str] = {}
    for task in TASKS:
        for condition, request in examples(task_module(task).CONDITIONS, partial(core_requests, task), task).items():
            name = f"{task}/{condition}.txt"
            write(folder / name, request)
            files.setdefault(shown(request), name)
            problem = request.problem + (f", {request.unit}" if request.unit else "")
            index.append(f"| {task} | [{condition}]({name}) | {problem} | {request.key['n_solutions']} |")
    index += [
        "", "In `enumerate_then_choose`, the instruction replaces the question of the other prompts. The form of the final",
        "answer still asks for it, but only the assignment is read.",
        "", "## Follow-up experiments of the appendix", "",
        "The examples are from Symbolic. Some conditions change only the settings and share the prompt of a core",
        "condition. If a request has several messages, the file names their roles. The earlier answers in these",
        "conversations come from the simulated model of `searchorder/simulate.py`. The design `commitment` has no example:",
        "its requests are the unmodified prompt and the beginning of the model's own response, which the model continues.", "",
        "| Design | Condition | Problem | Changed settings (example of one model) |", "|---|---|---|---|",
    ]
    for name, design in followups.DESIGNS.items():
        if name == "commitment":  # building it needs the tokenizer of the model
            continue
        for condition, request in examples(design.conditions, partial(followup_requests, name), "symbolic").items():
            text = shown(request)
            if text not in files:
                files[text] = f"followups/{condition}.txt"
                write(folder / files[text], request)
            problem = request.problem + (f", {request.unit}" if request.unit else "")
            settings = ", ".join(f"`{key}` {value}" for key, value in request.sampling.items())
            index.append(f"| {name} | [{condition}]({files[text]}) | {problem} | {settings and f'{request.model}: {settings}'} |")
    (folder / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
